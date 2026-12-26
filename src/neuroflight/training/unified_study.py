"""Isolated offline preparation and paired evaluation for the unified PPO migration."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from math import degrees, isfinite
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from neuroflight.envs.unified_course import evaluation_missions
from .artifacts import write_json
from .checkpoints import config_sha256
from .managed import _model
from .managed_config import resolve_frozen_configuration, training_seeds
from .precision_review import load_review_model, panel_environment
from .unified_initial import pack, weights


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def fixed(p, data):
    # A stop interval in the simulator is a tuple. Compare the persisted JSON form.
    data = json.loads(json.dumps(data, allow_nan=False))
    if not p.exists():
        write_json(p, data)
    require(read(p) == data, f"已有记录不一致，不能覆盖 {p.name}")


def rank(pair):
    """Prioritize both panels, weakest course, weakest heading, coverage and stability."""
    panels = [pair[k]["stages"] for k in ("screening", "holdout")]
    rows = [p[k] for p in panels for k in "ABC"]
    def mean(k):
        return fmean(r[k] for r in rows) if all(r[k] is not None for r in rows) else float("inf")
    return (int(pair["qualified_both"]), min(r["successes"] for r in rows),
            min(g["success_rate"] or 0 for r in rows for g in r["heading_modes"].values()),
            sum(r["successes"] for r in rows), sum(r["completed"] for r in rows),
            min(r["hover_passes"] for r in rows), -mean("rmse_m"), -mean("p95_m"),
            -mean("peak_m"), -mean("height_rmse_m"), -mean("yaw_rmse_rad"),
            -mean("yaw_peak_rad"), mean("hold_s_all"))


def select_source(r, tc, names, gaps, registered):
    """No simulation, no fallback to a partially evaluated candidate."""
    q = r.REVIEW
    state = read(r.STATE)
    require(state.get("phase") == "verified_panels" and state["checkpoint"] == r.STOP
            and state["source_run"] == r.RUN.name and state["standard"] == len(names) == 140
            and state["gaps"] == len(gaps) == 27, "等待终局复核或核查状态与时间缺口")
    final, index, report = [read(q/k) for k in ("half-hour.json","终局候选入围.json","终局候选复验.json")]
    candidates = report["candidates"]
    require(report["run"] == index["run"] == r.RUN.name and report["stop"] == index["stop"] == r.STOP
            and digest(q/"half-hour.json") == report["official_sha256"]
            and digest(q/"终局候选入围.json") == report["index_sha256"]
            and not final["errors"] and final["gaps_unix"] == gaps
            and names == index["standard_panel"] == [Path(v["checkpoint"]).name for v in final["reviews"]]
            and sorted(candidates) == index["holdout_list"]
            and set(r.FIRST) <= {v["screening"]["step"] for v in candidates.values()},
            "终局排名、候选或来源不完整")
    for name, summary in index["screening"].items():
        require(name in registered and tc.audited(name, tc.SCREENING_SEED, allow_simulation=False) == summary,
                f"候选筛选核验不符 {name}")
    require(set(names) <= index["screening"].keys(), "标准面板缺失")
    expected = set(index["user_candidates"])
    for key in ("standard_leaders", "standard_by_metric", "including_extras_by_metric"):
        expected.update(index[key].values())
    require(expected == set(candidates), "入围和留出名单不一致")
    for name, pair in candidates.items():
        s = index["screening"][name]
        h = tc.audited(name, tc.HOLDOUT_SEED, allow_simulation=False)
        require(s == pair["screening"] and h == pair["holdout"] and
                s["model_sha256"] == h["model_sha256"] and s["manifest_sha256"] == h["manifest_sha256"]
                and pair["qualified_both"] == (s["qualified"] and h["qualified"]),
                f"候选独立复验不符 {name}")
    return max(sorted(candidates), key=lambda n: rank(candidates[n])), candidates, final


def archive(r, tc, target):
    names, gaps, registered = r.selected()
    name, candidates, final = select_source(r, tc, names, gaps, registered)
    pair = candidates[name]
    src = pair["screening"]
    folder = target/"teacher"
    cp = folder/"checkpoints"/name
    cp.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for path in [r.RUN/k for k in ("configuration.json","vehicle.yaml","scene.yaml","fork.json",
                                   "creation-metadata.json")] + [r.RUN/"checkpoints"/name/k
                                                               for k in ("model.zip","manifest.json")]:
        dest = folder/path.relative_to(r.RUN)
        if not dest.exists():
            with dest.open("xb") as handle:
                handle.write(path.read_bytes())
        require(not dest.is_symlink() and digest(dest) == digest(path), "归档文件哈希不一致")
        hashes[str(dest.relative_to(folder))] = digest(dest)
    require(digest(cp/"model.zip") == src["model_sha256"] and digest(cp/"manifest.json") == src["manifest_sha256"]
            and config_sha256(read(folder/"configuration.json")) == src["config_sha256"], "归档来源不一致")
    origin = dict(source_run=r.RUN.name, checkpoint_id=name, source_model_sha256=src["model_sha256"],
                  review_sha256=digest(r.REVIEW/"终局候选复验.json"))
    fixed(target/"source.json", dict(origin=origin, hashes=hashes, step=src["step"],
          grade="qualified" if pair["qualified_both"] else "relative-best", comparison=pair,
          config_sha256=src["config_sha256"], curriculum=read(cp/"manifest.json")["curriculum_state"],
          selection={n:list(rank(p)) for n,p in candidates.items()}))
    lines = ["# 终局复验与教师归档", "",f"来源 {r.RUN.name}，停止点 {r.STOP}。标准选点 {len(names)} 个，"
             f"缺口 {len(gaps)} 个。全部入围者均核对了两组独立种子。","",
             f"迁移教师 {name}，实际步数 {src['step']:,}。"
             + ("通过两组综合判据。" if pair["qualified_both"] else "无模型通过全部标准，仅作相对最优仿真起点。"),
             "排序依次考虑两组达标、最弱阶段与航向、成功总数、跑满、悬停、位置、P95、峰值、高度、航向误差与保持时长。",
             "原速度固定，不能据此推断高速表现。", "", "|标准榜单|检查点|筛选成功数|留出成功数|两组均通过|",
             "|---|---|---|---|---|"]
    for key in ("A","B","C","ABC"):
        entry = final[key]
        counts = ["/".join(str(entry[p]["stages"][s]["successes"]) for s in key)
                  for p in ("screening","holdout")]
        lines.append(f"|{key}|{entry['screening']['checkpoint']}|{counts[0]}|{counts[1]}|{entry['qualified']}|")
    lines += ["",f"模型 SHA-256 `{src['model_sha256']}`",f"清单 SHA-256 `{src['manifest_sha256']}`",
              f"配置 SHA-256 `{src['config_sha256']}`", "", "[各候选、种子与校验记录](source.json)"]
    file = target/"终局归档.md"
    if not file.exists():
        file.write_text("\n".join(lines)+"\n")
    return origin


def student(config):
    with closing(panel_environment(resolve_frozen_configuration(config), config["goal_task_v2"], "A")) as env:
        return _model(config, env, training_seeds(config["seed"], 1)["policy_seed"]).policy


def direct(policy, teacher):
    """Only the old trainable mean path. The removed bias cancels in centered means."""
    src = dict(teacher.named_parameters())
    require(hasattr(teacher, "hold_actor") and not hasattr(policy, "hold_actor")
            and type(teacher.features_extractor) is type(policy.features_extractor)
            and torch.equal(policy.trim, teacher.trim), "教师与学生特征定义不兼容")
    with torch.no_grad():
        for k,w in weights(policy).items():
            t = src[k]
            require(w.shape == t.shape and w.dtype == t.dtype and t.requires_grad and torch.isfinite(t).all(),
                    f"策略层不兼容 {k}")
            w.copy_(t)


def mean_action(policy, x):
    return policy.get_distribution(x).mode()


def record_demo(env, policy, seed, mission, limit, *, audit=False):
    observation, info = env.reset(seed=seed, evaluation_yaw_deg=limit, mission=mission)
    route = env.tracking.route
    observations, actions, means, commands = [], [], [], []
    with torch.inference_mode():
        for _ in range(env.max_episode_steps):
            raw = mean_action(policy, torch.as_tensor(observation[None])).numpy()[0]
            action = np.clip(raw, -1., 1.)
            observations.append(observation)
            actions.append(action)
            means.append(raw)
            observation, _, done, timeout, result = env.step(action)
            commands.append(result["thrust_commands_n"])
            if done or timeout:
                break
    metrics = result["episode_metrics"]
    sample = info["episode_sample"]
    meta = dict(seed=seed, task=sample.get("task_kind","legacy"), mode=route.mode,
                initial_yaw_deg=degrees(sample["target_yaw_delta_rad"]), steps=len(actions),
                initial=sample, accepted=bool(timeout and metrics["task_success"] and metrics["hover_success"]),
                reason=result["end_reason"], gates=metrics.get("tracking_gate_results"),
                passed_space_gates=metrics.get("passed_space_gates"), events=metrics.get("segment_metrics",{}))
    if audit:
        meta["endpoint"] = {key:metrics[key] for key in (
            "position_success","linear_speed_success","tilt_success","yaw_success",
            "angular_speed_success","tail_stable_s","hover_success","task_success")}
    if not meta["accepted"]:
        return meta, None
    # Whole successful episodes only. Sample the short manoeuvres and thin long cruise/hold.
    n = len(actions)
    idx = np.arange(n)
    stride = np.where(idx < 150, 1, np.where(idx < route.end, 7, 4))
    if getattr(route,"stop",None):
        begin,end = route.stop
        stride[(idx >= begin-50) & (idx < end+100)] = 1
    stride[(idx >= route.end-100) & (idx < route.end+50)] = 1
    take = idx[idx % stride == 0]
    action = np.asarray(actions)[take]
    thrust = np.asarray(commands)[take]
    expected = env._hover_thrust + action*np.where(
        action < 0, env._hover_thrust, env._max_thrust-env._hover_thrust)
    np.testing.assert_allclose(thrust, expected, atol=1e-7, rtol=0)
    return meta, dict(obs=np.asarray(observations)[take], raw=np.asarray(means)[take],
                      action=action, thrust_n=thrust, step=take, seed=np.full(len(take),seed))


def demonstrations(root, teacher, old, new, progress):
    resolved = resolve_frozen_configuration(new)
    rows, files = [], {"fit":[], "dev":[]}
    for i,stage in enumerate("ABC"):
        for legacy in (False, True):
            task = (old if legacy else new)["goal_task_v2"]
            with closing(panel_environment(resolved, task, stage)) as env:
                for fold, offset, size in (("fit",0,60),("dev",10000,20)):
                    seeds = list(range(8100000+offset+1000*i+500*legacy,
                                       8100000+offset+1000*i+500*legacy+(size//4 if legacy else size)))
                    missions = [None]*len(seeds) if legacy else evaluation_missions(task["unified"],stage,seeds)
                    for seed,mission in zip(seeds,missions,strict=True):
                        meta,frames = record_demo(env,teacher,seed,mission,task["precision"]["yaw_levels_deg"][stage][-1])
                        rows.append(dict(meta,fold=fold,stage=stage))
                        if frames is not None:
                            files[fold].append(frames)
                    progress("demonstrations",stage=stage,episodes=len(rows),accepted=sum(x["accepted"] for x in rows))
    required = {"left","right","up","down","restart"}
    covered = {k for r in rows if r["accepted"] and r["fold"]=="fit" for k in r["events"]}
    if not required <= covered:
        # A bounded, separate low-gear demonstration set. Never substitute it for evaluation.
        task = new["goal_task_v2"]
        with closing(panel_environment(resolved, task, "A")) as env:
            for i in range(36):
                mission = ("track", ("fixed","tangent","independent")[i%3], 0)
                meta, frames = record_demo(env, teacher, 8130000+i, mission,
                                           task["precision"]["yaw_levels_deg"]["A"][-1])
                rows.append(dict(meta, fold="fit", stage="A", supplemental=True))
                if frames is not None:
                    files["fit"].append(frames)
            progress("supplemental_demonstrations", episodes=len(rows))
    return publish_demonstrations(root, rows, files, "demonstrations.json")


def publish_demonstrations(root, rows, files, manifest):
    required = {"left","right","up","down","restart"}
    accepted = [x for x in rows if x["accepted"] and x["fold"]=="fit"]
    counts = Counter(x["task"] for x in accepted)
    events = Counter(e for x in accepted for e,v in x["events"].items() if v["samples"])
    angles = [x["initial_yaw_deg"] for x in accepted]
    fixed(root/manifest,dict(episodes=rows,counts=dict(counts),events=dict(events),
          steps=sum(x["steps"] for x in rows),large_heading={str(s):sum(s*a>=150 for a in angles) for s in (-1,1)}))
    require(counts["hover"] and counts["legacy"] and counts["transfer"] and counts["yaw"]
            and {"fixed","tangent","independent"} <= {x["mode"] for x in accepted}
            and required <= events.keys() and files["dev"],
            "成功示范的任务、转向、升降或停车重启覆盖不足，需补充示范")
    require(len({x["seed"] for x in rows}) == len(rows), "演示种子有重复")
    for fold in ("fit", "dev"):
        expected = sorted(r["seed"] for r in rows if r["accepted"] and r["fold"]==fold)
        actual = sorted(int(p["seed"][0]) for p in files[fold])
        require(actual == expected and all((p["seed"] == p["seed"][0]).all() for p in files[fold]),
                "示范帧与合格航线或分组不匹配")
    data = {}
    for fold, parts in files.items():
        arrays = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        require(np.array_equal(arrays["raw"].clip(-1,1), arrays["action"]), "示范裁剪不一致")
        path = root/f"{fold}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream,**arrays)
        data[fold] = arrays
    return data


def coverage_missions():
    """A bounded offline-only supplement. Never use ranking, probe or evaluation seeds."""
    groups = (("A","transfer",12,4), ("A","track",18,6), ("A","hover",6,2),
              ("A","yaw",6,2), ("B","track",6,3), ("C","yaw",12,4))
    for fold, start in (("fit",8150000), ("dev",8160000)):
        for j, (stage, kind, train, dev) in enumerate(groups):
            for i in range(train if fold=="fit" else dev):
                mode = ("fixed","tangent","independent")[i%3] if kind=="track" else "fixed"
                yield dict(fold=fold,seed=start+100*j+i,stage=stage,mission=(kind,mode,0))


def coverage_demonstrations(root, teacher, old, new, progress):
    """Recover only successful flights from the prior ledger, plus new long-hold flights."""
    from copy import deepcopy
    previous = root/"demonstrations.json"
    rows = read(previous)["episodes"]
    files = {"fit":[], "dev":[]}
    long = deepcopy(new)
    long["goal_task_v2"]["unified"]["endpoint_s"] = 15.
    resolved = resolve_frozen_configuration(long)
    task = long["goal_task_v2"]
    missions = list(coverage_missions())
    fixed(root/"coverage-plan.json",dict(missions=missions, previous_sha256=digest(previous),
          demo_task=task, original_task_sha256=config_sha256(new["goal_task_v2"]),
          demo_task_sha256=config_sha256(task)))
    additions = []
    for stage in "ABC":
        with closing(panel_environment(resolved,task,stage)) as env:
            for case in missions:
                if case["stage"]!=stage:
                    continue
                meta, frames = record_demo(env,teacher,case["seed"],case["mission"],
                    task["precision"]["yaw_levels_deg"][stage][-1],audit=True)
                additions.append(dict(meta,fold=case["fold"],stage=stage,source="coverage-plan.json"))
                if frames is not None:
                    files[case["fold"]].append(frames)
                if len(additions)%10==0 or len(additions)==len(missions):
                    progress("coverage_supplement",episodes=len(additions),total=len(missions),
                             accepted=sum(r["accepted"] for r in additions))
    fixed(root/"coverage-supplement.json",dict(episodes=additions))
    resolved = resolve_frozen_configuration(new)
    replayed = steps = 0
    for stage in "ABC":
        for legacy in (False,True):
            task = (old if legacy else new)["goal_task_v2"]
            with closing(panel_environment(resolved,task,stage)) as env:
                for row in rows:
                    if not row["accepted"] or row["stage"]!=stage or (row["task"]=="legacy")!=legacy:
                        continue
                    case = None if legacy else (row["task"],row["mode"],row["initial"]["speed_level"])
                    meta, frames = record_demo(env,teacher,row["seed"],case,
                                               task["precision"]["yaw_levels_deg"][stage][-1])
                    # Replaying accepted episodes skips rejected ones. Only the ordinal changes.
                    meta["initial"]["episode_index"] = row["initial"]["episode_index"]
                    require(frames is not None and json.loads(json.dumps(meta,allow_nan=False)) ==
                            {k:row[k] for k in meta}, f"原始成功示范无法复现 {row['seed']}")
                    files[row["fold"]].append(frames)
                    replayed += 1
                    steps += meta["steps"]
                    if replayed%10==0:
                        progress("reconstructing_labels",episodes=replayed,steps=steps)
    progress("verifying_demonstrations",replayed=replayed,replayed_steps=steps,
             supplemental_steps=sum(r["steps"] for r in additions))
    return publish_demonstrations(root,rows+additions,files,"demonstrations-repaired.json")


def action_loss(mean, actions):
    return (mean.clamp(-1,1)-actions).square().mean(1)


def distill(policy, data, root, protocol):
    """Student starts at the compatible branch. Refit only its mean on offline labels."""
    rng = np.random.default_rng(protocol["seed"])
    x,y = [torch.from_numpy(data["fit"][k]) for k in ("obs","action")]
    dx,dy = [torch.from_numpy(data["dev"][k]) for k in ("obs","action")]
    optimizer = torch.optim.Adam(weights(policy).values(), lr=protocol["distill_lr"])
    history, best, payload = [], float("inf"), None
    import time
    start = time.monotonic()
    # Equal total weight per accepted flight, regardless of the number of retained frames.
    seeds = data["fit"]["seed"]
    _,inverse,n = np.unique(seeds,return_inverse=True,return_counts=True)
    probabilities = 1./n[inverse]
    probabilities /= probabilities.sum()
    for epoch in range(1+protocol["distill_epochs"]):
        train_loss = 0.
        if epoch:
            for batch in np.array_split(rng.choice(len(x),len(x),p=probabilities),max(1,len(x)//256)):
                pred = mean_action(policy,x[batch])
                loss = action_loss(pred,y[batch]).mean()
                require(torch.isfinite(loss).item(),"蒸馏损失非有限")
                train_loss += float(loss.detach())*len(batch)/len(x)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            errors = action_loss(mean_action(policy,dx),dy).numpy()
            score = fmean(float(errors[data["dev"]["seed"]==s].mean()) for s in np.unique(data["dev"]["seed"]))
            history.append(dict(epoch=epoch,dev_action_mse=score,train_mse=train_loss if epoch else None))
            if epoch and score < best:
                best, payload = score, pack(policy)
    fixed(root/"distillation.json",dict(history=history,dev_best_mse=best,objective="clipped teacher actions",
          data={s:digest(root/f"{s}.npz") for s in data}, sampling="equal flight, dense starts/stops",
          seconds=time.monotonic()-start, distill_lr=protocol["distill_lr"],epochs=protocol["distill_epochs"]))
    require(payload is not None and isfinite(best) and best < history[0]["dev_action_mse"],
            "学生未改善留出动作误差，需复查示范和拟合")
    return payload


def compare_legacy(before, after, criteria):
    """Keep the original binary gates. These are additional transfer protection checks."""
    checks = {}
    for stage in "ABC":
        prior, now = (p["stages"][stage]["rows"] for p in (before, after))
        require(len(prior) == len(now) == 100 and len({r["seed"] for r in prior}) == 100
                and all(all(a[k] == b[k] for k in ("seed","route_seed","yaw_mode","initial_position_m",
                        "initial_rpy_rad","initial_linear_velocity_world_m_s","initial_angular_velocity_body_rad_s"))
                        for a,b in zip(prior,now,strict=True)), "旧基准初态或路线不匹配")
        a = {r["seed"] for r in prior if r["task_success"]}
        b = {r["seed"] for r in now if r["task_success"]}
        changes = np.array([int(y["task_success"])-int(x["task_success"]) for x,y in zip(prior,now)])
        rng = np.random.default_rng(42)
        ci = np.quantile(rng.choice(changes,(4000,100)).mean(1),[.025,.975]).tolist()
        test = dict(joint=len(b)+100*criteria["max_joint_drop"] >= len(a),
                    completed=sum(x["completed_horizon"] for x in now) >= sum(x["completed_horizon"] for x in prior),
                    hover=sum(x["hover_success"] for x in now)+100*criteria["max_hover_drop"]
                          >= sum(x["hover_success"] for x in prior))
        for mode in ("fixed","tangent","independent"):
            rates = [fmean(x["task_success"] for x in group if x["yaw_mode"] == mode) for group in (prior,now)]
            test[mode] = rates[0]-rates[1] <= criteria["max_mode_drop"]+1e-10
        for key, delta in (("tracking_rmse_m",criteria["max_tracking_rmse_increase_m"]),
                           ("tracking_yaw_rmse_rad",np.deg2rad(criteria["max_yaw_rmse_increase_deg"]))):
            pairs = [(x[key],y[key]) for x,y in zip(prior,now)
                     if x["tracking_gate_results"] is not None and y["tracking_gate_results"] is not None]
            test[key] = bool(pairs and fmean(y-x for x,y in pairs) <= delta)
        checks[stage] = dict(passed=all(test.values()),checks=test,teacher=len(a),student=len(b),
                             new_failures=sorted(a-b),recovered=sorted(b-a),paired_ci95=ci)
    return checks


def confirm_mixed(panel, criteria):
    checks = {}
    for label,s in panel["stages"].items():
        groups=s["task_groups"]
        require(s["episodes"] == len(s["rows"]) == 100 and
                all(g["episodes"] >= 5 for g in groups.values()),"混合验收样本不足")
        checks[label] = (groups["hover"]["success_rate"] >= criteria["mixed_hover_floor"]
                         and s["completed"]>=95)
    require(set(checks)==set("ABC"), "混合验收阶段不全")
    return checks


def verify_response(path, config, first_id, last_id):
    resolved=resolve_frozen_configuration(config)
    models=[]
    for cp in (first_id,last_id):
        model,ck,invalid=load_review_model(path,config,resolved,42,cp)
        require(not invalid and ck["checkpoint_id"] == cp,"子检查点回读失败")
        models.append(model)
    before, after = models
    require(before.num_timesteps==before._n_updates==0 and not before.policy.optimizer.state
            and after.num_timesteps==config["steps"] and after._n_updates>0
            and after.policy.optimizer.state, "优化器或采样计数异常")
    require(sha256(pack(before.policy)).hexdigest()==config["unified_transfer"]["actor_sha256"],
            "第零步 Actor 与登记权重不符")
    cfg_task=config["goal_task_v2"]
    with closing(panel_environment(resolved,cfg_task,"A")) as env:
        obs,_=env.reset(seed=8500001,mission=("hover","fixed",0),
                        evaluation_yaw_deg=cfg_task["precision"]["yaw_levels_deg"]["A"][-1])
    x=torch.tensor(obs[None])
    require(x[0,:3].norm()>0 and not x[0,19:].count_nonzero(), "静止首步探针无效")
    for m in models:
        p=m.policy
        require(not hasattr(p,"hold_actor") and not hasattr(p,"hold_head"),"发现旧网络分支")
        mean=mean_action(p,x)
        grads=[float(torch.autograd.grad(mean[0,j],p.mlp_extractor.policy_net[0].weight,retain_graph=True)[0].norm())
               for j in range(4)]
        require(all(0<g and isfinite(g) for g in grads),"首步动作均值梯度无效")
        sampled,_,logp=p(x)
        torch.testing.assert_close(logp,p.evaluate_actions(x,sampled)[1])
        torch.testing.assert_close(mean.clamp(-1,1),p.export_actor()(x))
    response=(mean_action(before.policy,x).clamp(-1,1)-mean_action(after.policy,x).clamp(-1,1)).abs().max().item()
    def changed(net):
        return any(not torch.equal(a,b) for a,b in zip(net(before.policy).parameters(),net(after.policy).parameters()))
    require(isfinite(response) and response>0 and changed(lambda p:p.mlp_extractor.policy_net)
            and changed(lambda p:p.mlp_extractor.value_net), "Actor 或 Critic 未实际更新")
    return dict(steps=after.num_timesteps,updates=after._n_updates,max_action_change=response,grad_norms=grads,
                initial_actor_sha256=sha256(pack(before.policy)).hexdigest(),
                final_actor_sha256=sha256(pack(after.policy)).hexdigest())


def startup_probe(env, case, limit, policy, initial_policy):
    """Replay the first five scored seconds, including failures before the first score."""
    obs, info = env.reset(seed=case["seed"], evaluation_yaw_deg=limit)
    sample = info["episode_sample"]
    require(sample["route_seed"] == case["route_seed"] and sample["yaw_mode"] == case["mode"],
            "起步回归航线不匹配")
    for key, expected in case["initial"].items():
        np.testing.assert_allclose(sample[key], expected, rtol=0, atol=1e-10)
    route = env.tracking.route
    rules = env.tracking.cfg
    hz = round(1/env.control_dt_s)
    settle = route.settle
    points, scored = [], []
    breach = exit_reason = None
    for step in range(1, settle+5*hz+1):
        x = torch.from_numpy(obs[None])
        point = None
        if step in (1, settle, settle+1):
            require(not x[0,19:].count_nonzero(), "起步时静止参考发生变化")
            mean = mean_action(policy, x)
            layer = policy.mlp_extractor.policy_net[0].weight
            gradients = [torch.autograd.grad(mean[0,j],layer,retain_graph=True)[0].norm().item() for j in range(4)]
            require(all(isfinite(v) and v>0 for v in gradients), "起步回归均值梯度无效")
            with torch.no_grad():
                before = mean_action(initial_policy,x).clamp(-1,1)
                delta = (mean.clamp(-1,1)-before).abs().max().item()
            point = dict(step=step,gradient_norms=gradients,max_action_change=delta)
        with torch.inference_mode():
            action = mean_action(policy,x).clamp(-1,1)[0].numpy()
        obs, _, done, timeout, data = env.step(action)
        pos, yaw = float(data["position_error_m"]), abs(degrees(data["yaw_error_rad"]))
        if step > settle:
            scored.append((pos,yaw))
            if breach is None and (pos > rules["peak_m"] or yaw > rules["yaw_peak_deg"]):
                breach = step
        if point is not None or step == breach or done or timeout:
            points.append(dict(point or {"step":step},position_m=pos,abs_yaw_deg=yaw,
                               action=action.tolist(),thrust_n=data["thrust_commands_n"]))
        if done or timeout:
            exit_reason = data["end_reason"]
            break
    windows = {}
    for seconds in (1,5):
        frames = np.array(scored[:seconds*hz])
        windows[str(seconds)] = dict(samples=len(frames),complete=len(frames)==seconds*hz,
              rmse_m=float(np.sqrt(np.mean(frames[:,0]**2))) if len(frames) else None,
              peak_m=float(frames[:,0].max()) if len(frames) else None,
              peak_yaw_deg=float(frames[:,1].max()) if len(frames) else None)
    return dict(points=points,windows=windows,first_peak_breach_step=breach,
                prefix_steps=step,prefix_end_reason=exit_reason)


def startup_regression(path, config, first_id, last_id, cases, teacher, post):
    resolved = resolve_frozen_configuration(config)
    baseline = teacher["evaluation_task"]
    require(cases["config_sha256"] == teacher["config_sha256"] and
            config_sha256(baseline)==cases["evaluation_task_sha256"]==post["evaluation_task_sha256"]
            and baseline["trajectory"]["settle_steps"]+1==cases["first_scored"]==101,
            "回归样本的评估基准不匹配")
    initial = load_review_model(path,config,resolved,42,first_id)[0].policy
    learner = load_review_model(path,config,resolved,42,last_id)[0].policy
    results = []
    with torch.enable_grad():
        for stage,n in (("B",3),("C",21)):
            probes = cases["stages"][stage]["cases"]
            require(len({x["seed"] for x in probes})==len(probes)==n, "起步样本缺失")
            old, new = [{x["seed"]:x for x in p["stages"][stage]["rows"]} for p in (teacher,post)]
            with closing(panel_environment(resolved,baseline,stage)) as env:
                limit = baseline["precision"]["yaw_levels_deg"][stage][-1]
                for case in probes:
                    seed = case["seed"]
                    prefix = startup_probe(env,case,limit,learner,initial)
                    require(new[seed]["route_seed"]==case["route_seed"] and
                            prefix["prefix_steps"]==min(new[seed]["length"],100+round(5/env.control_dt_s)),
                            "起步轨迹与完整评估不一致")
                    results.append(dict(stage=stage,seed=seed,mode=case["mode"],category=case["category"],
                                        large_yaw=abs(case["initial_yaw_delta_deg"])>=150,
                                        teacher_success=old[seed]["task_success"],
                                        student_success=new[seed]["task_success"],
                                        final_reason=new[seed]["end_reason"],**prefix))
    require(sum(x["large_yaw"] for x in results)==9, "大航向差样本不完整")
    return dict(rows=results, recovered=sum(x["student_success"] and not x["teacher_success"] for x in results),
                held_out_of_training=True, student_sha256=post["model_sha256"],teacher_sha256=teacher["model_sha256"])
