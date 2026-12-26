"""Read-only development diagnostics. No checkpoint selection, learning, or policy updates."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.envs.motion import MODES
from neuroflight.envs.unified_course import MixedCourse, STAGES, TRACKS, summary
from neuroflight.envs.unified_route import UnifiedRoute
from neuroflight.envs.unified_task import set_mission
from neuroflight.training.checkpoints import config_sha256
from neuroflight.training.managed import _model
from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration


def sampling(task, stage, seed, windows):
    settings = task["unified"]
    mixed = MixedCourse(settings)
    rng = np.random.default_rng(seed)
    course = task["curriculum"]
    size = course["window_episodes"]
    groups = settings["mix_percent"][stage]
    active = [k for k in groups if groups[k]]
    counts = Counter()
    total = Counter()
    minimum = {}
    for _ in range(windows):
        modes=[]
        for _ in range(size):
            name,mode=mixed.draw(stage,rng)
            mixed.finish(name,mode,size)
            total[name]+=1
            modes.append(mode)
        # Conditional test: unrelated independent Bernoulli outcomes, never model scores.
        for scenario in ("perfect","synthetic_95","miss_hard_task"):
            if scenario=="perfect":
                flags = [True]*size
            elif scenario=="synthetic_95":
                flags = (rng.random(size)<.95).tolist()
            else:
                hard = "race" if "race" in active else "track"
                flags = [t!=hard or j%3!=0 for j,t in enumerate(mixed.tasks)]
            metrics=summary(settings,stage,flags,mixed.tasks,modes)
            overall=fmean(flags)>course["success_threshold"]
            passed=all(g["passed"] for k in ("task_groups","heading_modes") for g in metrics[k].values())
            counts[scenario+"_overall"]+=int(overall)
            counts[scenario+"_joint"]+=int(overall and passed)
            if scenario=="perfect":
                for group in ("task_groups","heading_modes"):
                    for name,row in metrics[group].items():
                        minimum[name]=min(minimum.get(name,size),row["episodes"])
    return dict(windows=windows,window_size=size,min_samples=minimum,task_counts=dict(total),
                synthetic_window_counts=dict(counts))


def geometry(task, stage, seed, n, dt):
    results = {}
    settings=task["unified"]
    for kind in TRACKS:
        if not settings["mix_percent"][stage][kind]:
            continue
        for level in range(len(settings["speeds_m_s"][stage])):
            metrics = []
            for i in range(n):
                k = seed+i
                sample = dict(course_stage=stage,target_position_m=[0.,0.,1.],target_yaw_rad=0.,
                              sample_seeds=dict(target_position=k,initial_pose=2*k,target_yaw=3*k))
                set_mission(sample,settings,kind,MODES[i%3],level,dt)
                route=UnifiedRoute(sample,task["trajectory"],dt)
                assert np.max(np.abs(route.xy)) < 2.5 and np.ptp(route.height)>0
                assert len(route.markers())==11 and np.all(np.diff(route.markers())>0)
                assert np.diff(route.heading).min()<0<np.diff(route.heading).max()
                metrics.append((route.distance[-1], route.duration*dt, route.stop is not None,
                                np.hypot(abs(route.velocity),route.vz).max()))
            lengths, times, stops, peaks=zip(*metrics)
            results[f"{kind}-{level}"]=dict(routes=n, stop_routes=sum(stops),
                reference_mean_m_s=sum(lengths)/sum(times),reference_peak_m_s=max(peaks),
                min_time_s=min(times),max_time_s=max(times))
    return results


def baseline(review):
    # Optional historical coverage check. No model, replay, or holdout is loaded.
    data=json.loads(review.read_bytes())
    if (not review.name.startswith("581001-") or data["policy"]!="deterministic"
            or data["simulation"]!="PyBullet DIRECT" or data["seeds"]!=list(range(581001,581101))):
        raise ValueError("请仅传入原筛选面板。")
    result={}
    for stage in STAGES:
        rows=data["stages"][stage]["rows"]
        if [r["seed"] for r in rows]!=data["seeds"]:
            raise ValueError("历史面板不完整。")
        result[stage] = {name:dict(n=len(g),successes=sum(x["task_success"] for x in g))
                         for name in MODES if (g:=[x for x in rows if x["yaw_mode"]==name])}
    return dict(panel_sha256=sha256(review.read_bytes()).hexdigest(),run=data["run_id"],
                step=data["step"],by_mode=result)


def check_starts(path, panel, config, policy):
    """Replay the published initial conditions, never loading a teacher or its actions."""
    from neuroflight.envs.trajectory import evaluation_task
    from neuroflight.training.precision_review import panel_environment

    cases = json.loads(path.read_bytes())
    prior = json.loads(panel.read_bytes())
    resolved = resolve_frozen_configuration(config)
    reference = evaluation_task(config["goal_task_v2"], resolved, {"baseline_task": prior["evaluation_task"]})
    if (cases["run"] != prior["run_id"] or cases["config_sha256"] != prior["config_sha256"]
            or config_sha256(reference) != cases["evaluation_task_sha256"]
            or reference["trajectory"]["settle_steps"]+1 != cases["first_scored"]):
        raise ValueError("起步样本与冻结基准不一致。")
    rows = []
    for stage, group in cases["stages"].items():
        with closing(panel_environment(resolved, reference, stage)) as env:
            limit = reference["precision"]["yaw_levels_deg"][stage][-1]
            for case in group["cases"]:
                obs, info = env.reset(seed=case["seed"], evaluation_yaw_deg=limit)
                sample = info["episode_sample"]
                assert sample["yaw_mode"] == case["mode"] and sample["route_seed"] == case["route_seed"]
                for name, value in case["initial"].items():
                    np.testing.assert_allclose(sample[name], value, atol=1.e-10, rtol=0)
                x = torch.from_numpy(obs).unsqueeze(0)
                assert x[0, 19:].count_nonzero() == 0
                mu = policy.get_distribution(x).mode()
                first = policy.mlp_extractor.policy_net[0].weight
                norms = [torch.autograd.grad(mu[0,j], first, retain_graph=True)[0].norm().item() for j in range(4)]
                assert min(norms) > 0 and np.isfinite(norms).all()
                rows.append(dict(stage=stage, seed=case["seed"], kind=case["category"],
                                 yaw_deg=case["initial_yaw_delta_deg"], gradient_norms=norms))
    return dict(sample_sha256=sha256(path.read_bytes()).hexdigest(), first_scored=cases["first_scored"],
                evaluation_task_sha256=cases["evaluation_task_sha256"], rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings",type=Path,default=Path(__file__).resolve().parents[1]/"configs/unified-actor.json")
    parser.add_argument("--windows",type=int,default=1000)
    parser.add_argument("--routes",type=int,default=50)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--historical-screen",type=Path)
    parser.add_argument("--start-cases", type=Path, help="历史起步回归清单，仅检验初始状态和梯度")
    args=parser.parse_args()
    if args.start_cases and not args.historical_screen:
        parser.error("起步回归需指定原筛选面板。")
    if min(args.routes,args.windows)<1:
        parser.error("检查数量必须为正整数。")
    torch.set_num_threads(1)
    settings=json.loads(args.settings.read_bytes())
    config=freeze_config(steps=256000000,algo="ppo",seed=args.seed,
                         goal_task_v2=new_v2_task(settings,algo="ppo"))
    task=config["goal_task_v2"]
    report=dict(seed=args.seed,config_sha256=config_sha256(config),new_training=False,
                policy=config["policy"],contract=config["contract"],device=config["device"],stages={})
    if args.historical_screen:
        report["historical_screen"]=baseline(args.historical_screen)
    with closing(PositionYawEnv(configuration=resolve_frozen_configuration(config),task=task)) as env:
        policy=_model(config,env,args.seed).policy
        state=torch.tensor(env.reset(seed=args.seed)[0]).unsqueeze(0)
        assert state[0,19:].count_nonzero()==0 and state[0,:3].norm()>0
        mu=policy.get_distribution(state).mode()
        gradients=[torch.autograd.grad(mu[0,j],policy.mlp_extractor.policy_net[0].weight,retain_graph=True)[0].norm().item()
                   for j in range(4)]
        assert np.isfinite(gradients).all() and min(gradients)>0
        actor=policy.export_actor()
        torch.testing.assert_close(actor(state),mu.clamp(-1.,1.))
        report["zero_reference_first_layer_gradient_norms"]=gradients
        report["deterministic_actor_parameters"]=sum(p.numel() for p in actor.parameters())
        if args.start_cases:
            report["starts"] = check_starts(args.start_cases, args.historical_screen, config, policy)
        for stage in STAGES:
            report["stages"][stage]=dict(
                sampling=sampling(task,stage,args.seed,args.windows),
                geometry=geometry(task,stage,args.seed,args.routes,env.control_dt_s))
    print(json.dumps(report,allow_nan=False,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
