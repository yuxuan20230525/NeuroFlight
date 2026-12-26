"""One transition, dispatched by the existing hourly monitor after verified panels."""
import argparse
from contextlib import closing
from datetime import datetime
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"
os.environ["NEUROFLIGHT_REWARD_LOGGING"] = "review"
os.environ.pop("DISPLAY",None)
os.environ.pop("WAYLAND_DISPLAY",None)

from neuroflight.training.artifacts import write_json
from neuroflight.training.checkpoints import config_sha256, verify_fork_checkpoint
from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration
from neuroflight.training.manager import _launch, experiment_registry
from neuroflight.training.precision_review import load_review_model, review_course
from neuroflight.training.registry import process_identity
from neuroflight.training.slots import training_slot, TrainingBusy
from neuroflight.training.unified_initial import VERSION, pack
from neuroflight.training.unified_study import (
    archive, compare_legacy, confirm_mixed, demonstrations, digest, direct, distill, fixed,
    read, require, startup_regression, student, verify_response, coverage_demonstrations,
)

PROJECT=Path(__file__).resolve().parents[1]
DATA=Path("/mnt/neuroflight-data")
PLAN=read(PROJECT/"configs/unified-handoff.json")
SOURCE="20261216T140347Z-ppo-6e758a28ba"
Q=DATA/"experiments"/SOURCE/"precision-review"
ROOT=Q/"unified-handoff-v1"
STATE=ROOT/"status.json"
ORIGINAL=ROOT
REPAIR=Q/"unified-handoff-v2"
UPDATE=Q/"unified-handoff-v3"
RESPONSE=Q/"unified-handoff-v4"
STATUS_FILE=Q/"terminal-state.json"
HASHES={"terminal_review.py":"08b88432d0cb1541e904e61b50adce7613539bddedc10240254c3ad4c592fea8",
        "起步控制回归样本-20261220.json":"6da142c0a3506982f96a6522a9f786905c5abc244af91174ca5928f8096095cd",
        "terminal_candidates.py":"59b93542e9a65a37c3ef78e8dfa452e24d1b1483ed3be4f469947b75b0c6541c"}


def progress(phase, **kw):
    stamp=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    data=dict(time=stamp,phase=phase,pid=os.getpid(),identity=process_identity(os.getpid()),**kw)
    write_json(STATE,data)
    print(json.dumps(data,ensure_ascii=False),flush=True)


def modules():
    require(DATA.is_mount() and ROOT.resolve()==ROOT and not STATE.is_symlink(), "数据盘未挂载或路径异常")
    require(PLAN["source_run"]==SOURCE and PLAN["stop_checkpoint"]=="00000006-000249417472"
            and PLAN["formal_steps"]==256000000 and PLAN["seed"]==42,"交接计划不符")
    for filename,value in HASHES.items():
        require(digest(Q/filename)==value,"复核程序与登记哈希不一致")
    sys.path.insert(0,str(Q))
    import terminal_review as r
    import terminal_candidates as tc
    require(r.REVIEW == Q and tc.REVIEW == Q,"复核路径错误")
    r.source()
    return r,tc


def configuration(old, steps, *, update=None):
    overrides={}
    if update is not None:
        require(update["version"]=="ppo-update-v3" and
                old["hyperparameters"]["learning_rate"]==update["prior_learning_rate"]
                and 0<update["learning_rate"]<update["prior_learning_rate"],"更新幅度对照设置错误")
        overrides["learning_rate"]=update["learning_rate"]
    draft=read(PROJECT/"configs/unified-actor.json")
    c=freeze_config(algo="ppo",steps=steps,seed=PLAN["seed"],cpu_threads=PLAN["cpu_threads"],
                    checkpoint_interval=PLAN["checkpoint_interval"],vehicle=old["vehicle"],scene=old["scene"],
                    configuration_revisions=old["configuration_revisions"],
                    goal_task_v2=new_v2_task(draft,algo="ppo"))
    if overrides:
        c=dict(c,algorithm_overrides=overrides,hyperparameters=dict(c["hyperparameters"],**overrides))
    task=c["goal_task_v2"]
    require(c["policy"]=="UnifiedPolicy" and c["net_arch"]==old["net_arch"]==[64,32]
            and c["hyperparameters"]==dict(old["hyperparameters"],**overrides) and c["device"]=="cpu" and c["env_count"]==1
            and all(c["contract"][k]==old["contract"][k] for k in
                    ("action_contract_version","observation_contract_version","observation_dimensions"))
            and task["curriculum"]["initial_stage"]=="A" and task["curriculum"]["max_stage"]=="C"
            and task["success"] == old["goal_task_v2"]["success"]
            and task["precision"]["policy_frame"] == old["goal_task_v2"]["precision"]["policy_frame"]
            and task["position_task"]["normalization"] == old["goal_task_v2"]["position_task"]["normalization"]
            and "guidance" not in task["trajectory"] and "hold_anchor" not in task["trajectory"]["motion"],
            "新旧观测、动力学或正式 PPO 配置不匹配")
    resolve_frozen_configuration(c)
    from neuroflight.envs.trajectory import evaluation_task
    evaluation_task(task,resolve_frozen_configuration(c),{"baseline_task":old["goal_task_v2"]})
    return c


def formal_status(db, folders):
    """Separate the launch receipt from live registry state, even after a stop or reboot."""
    receipts = [read(d/"formal-B.json") for d in folders if (d/"formal-B.json").is_file()]
    rows = []
    for rid, body, status, step, pid, identity in db.execute(
            "SELECT id,config,status,step,pid,process_identity FROM runs WHERE config LIKE '%unified_transfer%'"):
        cfg = json.loads(body)
        info = cfg.get("unified_transfer") or {}
        if info.get("source_run")==SOURCE and info.get("phase")=="formal":
            rows.append((rid,cfg,status,step,pid,identity))
    if not receipts and not rows:
        return None
    require(len(receipts)<=1 and len(rows)<=1, "存在重复正式登记，禁止继续派发。")
    if not rows:
        return dict(run=receipts[0]["run"],status="registry_missing",worker_alive=None)
    rid,cfg,status,step,pid,identity=rows[0]
    if receipts:
        item=receipts[0]
        require(item["run"]==rid and item["config_sha256"]==config_sha256(cfg)
                and item["origin"]==cfg["unified_transfer"], "正式实验登记与配置不符。")
    alive=bool(pid and identity and process_identity(pid)==identity)
    return dict(run=rid,status=status,step=step,target_steps=cfg["steps"],
                worker_alive=alive,receipt_verified=bool(receipts))


def readiness(r,tc):
    names,gaps,_=r.selected()
    published=sum((Q/f"{tc.SCREENING_SEED}-{n}.json").is_file() for n in names)
    status=read(STATUS_FILE)
    ready=(status["phase"]=="verified_panels" and published==len(names)==140 and len(gaps)==27 and
           all((Q/p).is_file() for p in ("half-hour.json","终局候选入围.json","终局候选复验.json")))
    flags=dict(source=SOURCE,terminal=status["phase"],published=published,total=len(names),gaps=len(gaps),
               review_complete=ready,protocol_sha256=config_sha256(PLAN),free_gib=round(shutil.disk_usage(DATA).free/2**30,2))
    with closing(r.db()) as db:
        flags["formal"]=formal_status(db,(ORIGINAL,REPAIR,UPDATE,RESPONSE))
        flags["active_runs"]=[v[0] for v in db.execute(
            "select id from runs where status in ('starting','running','stopping','pausing')")]
    for name,steps in (("pilot",PLAN["pilot_steps"]),("formal",PLAN["formal_steps"])):
        flags[name+"_base_sha256"]=config_sha256(configuration(tc.CFG,steps))
    if STATE.exists():
        event=read(STATE)
        flags["handoff"]=event
        flags["coordinator_alive"]=process_identity(event["pid"])==event["identity"] and event["identity"] is not None
    return flags


def training_idle(registry):
    with registry.connect() as db:
        require(not db.execute("SELECT 1 FROM runs WHERE status IN ('starting','running','stopping','pausing')").fetchone(),
                "训练槽正被占用，禁止抢占")


def launched(registry, cfg, origin, phase, arm, raw, *, predecessor=None):
    tag = phase+"-"+arm
    key = ROOT/(tag+".json")
    cfg=dict(cfg,unified_transfer=dict(origin,version=VERSION,arm=arm,phase=phase,
                                       actor_sha256=sha256(raw).hexdigest(),protocol_sha256=config_sha256(PLAN)))
    resolve_frozen_configuration(cfg)
    with training_slot() as slot:
        training_idle(registry)
        require(not key.exists(), "已登记同一实验，不重复提交")
        with registry.connect() as db:
            for rid,body in db.execute("SELECT id,config FROM runs WHERE config LIKE '%unified_transfer%'"):
                transfer=json.loads(body).get("unified_transfer",{})
                if transfer.get("source_run")!=SOURCE:
                    continue
                if phase=="pilot":
                    require(transfer.get("phase")!="formal","已有正式训练，禁止重开短训")
                if (transfer.get("phase"),transfer.get("arm"))==(phase,arm):
                    require(allowed_previous(rid,transfer,cfg["unified_transfer"],predecessor),
                            f"注册表已有此交接实验 {rid}，不重复提交")
        name={"A":"直接迁移","B":"离线蒸馏","C":"随机初始化"}[arm]
        label="正式" if phase=="formal" else "短训"
        if "response" in PLAN:
            label+=" · 纠偏与转向 v4"
        elif "update" in PLAN:
            label+=" · 更新幅度对照 v3"
        elif "stability" in PLAN:
            label+=" · 稳定性修复 v2"
        run=_launch(registry,cfg,slot,metadata={"display_name":f"统一 Actor PPO · {label} · {arm} {name} · 无补偿"},
                    initial_actor=raw)
        fixed(key,dict(run=run,phase=phase,arm=arm,origin=cfg["unified_transfer"],
                       config_sha256=config_sha256(cfg),steps=cfg["steps"]))
    progress(tag,run=run)
    return run,cfg


def wait_for(registry,run,goal,*,formal=False):
    # Wait only for our explicitly registered child. Never auto-resume an interrupted run.
    last=-1
    since=time.monotonic()
    while True:
        with registry.connect() as db:
            row=db.execute("SELECT status,step,error,pid,process_identity FROM runs WHERE id=?",(run,)).fetchone()
            cp=db.execute("SELECT max(step) FROM checkpoints WHERE run_id=?",(run,)).fetchone()[0]
        require(row and row[0] in ("starting","running","completed"),f"训练已退出或被人工操作 {run} {tuple(row or ())}")
        if row[1]>last:
            since=time.monotonic()
            last=row[1]
        require(time.monotonic()-since<180, f"新实验未推进 {run}")
        if formal and row[0]=="running" and row[1]>=goal and (cp or 0)>=goal:
            require(row[3] and process_identity(row[3])==row[4], "正式进程已退出")
            return
        if row[0]=="completed":
            require(not formal and row[1]==goal==cp, "完成步数或检查点异常")
            while row[3] and process_identity(row[3])==row[4]:
                time.sleep(.2)
            # The registry commit precedes the worker's last descriptor close.
            for _ in range(100):
                try:
                    with training_slot():
                        return
                except TrainingBusy:
                    time.sleep(.2)
            raise RuntimeError("试验结束后未释放训练槽")
        time.sleep(1)


def checkpoint(step):
    return f"00000001-{step:012d}"


def evaluate(path,cfg,step,first,count,baseline=None):
    cp=checkpoint(step)
    task="historic" if baseline else "mixed"
    dest=ROOT/f"{path.name}-{step}-{task}-{first}.json"
    progress("evaluation",run=path.name,checkpoint=cp,panel=task,seed_start=first,count=count)
    key=verify_fork_checkpoint(path,cfg,cp)
    seeds=list(range(first,first+count))
    if not dest.exists():
        p=review_course(path,cfg,seeds=seeds,checkpoint_id=cp,
                        trajectory={"baseline_task":baseline} if baseline else None)
        write_json(dest,p)
    p=read(dest)
    require(p["config_sha256"]==config_sha256(cfg) and p["policy"]=="deterministic"
            and p["model_sha256"]==key["model_sha256"] and p["seeds"]==seeds
            and p["evaluation_task"]==(baseline or cfg["goal_task_v2"])
            and not p["skipped"] and set(p["stages"])==set("ABC")
            and all([x["seed"] for x in s["rows"]]==seeds for s in p["stages"].values()),
            "学生评估与登记方案不一致")
    return p


def is_revised_pilot(rid,previous,phase,arm,candidate,predecessor):
    return (phase=="pilot" and arm=="B" and predecessor is not None
            and rid==predecessor["run"] and previous==predecessor["origin"]
            and previous["protocol_sha256"]!=candidate["protocol_sha256"]
            and previous["actor_sha256"]!=candidate["actor_sha256"]
            and all(previous[key]==candidate[key] for key in
                    ("source_run","checkpoint_id","source_model_sha256","review_sha256")))


def allowed_previous(rid, previous, candidate, predecessor):
    phase,arm=candidate["phase"],candidate["arm"]
    if "update" not in PLAN:
        return is_revised_pilot(rid,previous,phase,arm,candidate,predecessor)
    if "response" in PLAN and (arm!="B" or previous["actor_sha256"]==candidate["actor_sha256"]):
        return False
    # Only previously completed, verified pilots of this teacher.
    return (phase=="pilot" and previous["phase"]==phase and previous["arm"]==arm
            and predecessor is not None and predecessor.get(rid)==previous
            and previous["protocol_sha256"]!=candidate["protocol_sha256"]
            and all(previous[k]==candidate[k] for k in
                    ("source_run","checkpoint_id","source_model_sha256","review_sha256")))


def pilots(registry, old, base, origin, *, controls=None, verified=None):
    results={} if controls is None else {k:controls[k] for k in "AC"}
    predecessor=read(ORIGINAL/"pilot-B.json") if controls is not None and verified is None else verified
    trained={}
    initial_hashes=read(ROOT/"initial-actors.json")
    for arm in ("BAC" if controls is None else "B"):
        raw=(ROOT/f"{arm}.npz").read_bytes()
        require(sha256(raw).hexdigest()==initial_hashes[arm],"短训初始权重已变更")
        run,cfg=launched(registry,base,origin,"pilot",arm,raw,predecessor=predecessor)
        path=registry.run_path(run)
        wait_for(registry,run,cfg["steps"])
        evidence=verify_response(path,cfg,checkpoint(0),checkpoint(cfg["steps"]))
        fixed(ROOT/f"{arm}-response.json",evidence)
        trained[arm]=(run,cfg,path)
        if verified is not None:
            folder=UPDATE if "response" in PLAN else (REPAIR if arm=="B" else ORIGINAL)
            previous=read(folder/f"pilot-{arm}.json")
            fixed(ROOT/f"{arm}-updates.json",dict(before=update_statistics(registry,previous["run"]),
                                                  after=update_statistics(registry,run)))
    for arm,(run,cfg,path) in trained.items():
        scores=[]
        checkpoints=(0,cfg["steps"]//2,cfg["steps"])
        for step in (reversed(checkpoints) if verified is not None else checkpoints):
            points={}
            for name,task in (("mixed",None),("historic",old["goal_task_v2"])):
                p=evaluate(path,cfg,step,*PLAN["trial_seeds"],baseline=task)
                if controls is not None or verified is not None:
                    reference=controls if controls is not None else read(ORIGINAL/"comparison.json")
                    compare_inputs(p,reference["A"]["run"],step,name,PLAN["trial_seeds"][0])
                stages=p["stages"].values()
                points[name]={k:sum(s[k] for s in stages)/sum(s["episodes"] for s in stages)
                              for k in ("successes","completed","hover_passes")}
                points[name]["per_stage"]={label:s["successes"] for label,s in p["stages"].items()}
                points[name]["per_mode"]={mode:sum(s["heading_modes"][mode]["successes"] for s in stages)
                                            for mode in ("fixed","tangent","independent")}
            scores.append(dict(step=step,**points))
        results[arm]=dict(run=run,scores=sorted(scores,key=lambda point:point["step"]))
        fixed(ROOT/f"{arm}-trial.json",results[arm])
    fixed(ROOT/"comparison.json",results)
    key="successes"
    for task in ("mixed","historic"):
        score=results["B"]["scores"][-1][task][key]
        best=max(v["scores"][-1][task][key] for v in results.values())
        require(score+PLAN["protection"]["max_pilot_gap"]>=best,
                f"方案 B 的 {task} 成功率明显落后，需复查，未切换其他方案")
    return results["B"]["run"]


def qualify(registry,run,origin,old):
    folder=registry.run_path(run)
    cfg=registry.run_config(run)
    step=cfg["steps"]
    rules=PLAN["protection"]
    evidence={}
    for first in (581001,583001):
        name="screening" if first==581001 else "holdout"
        expected=read(ROOT/"source.json")["comparison"][name]
        reference=Q/f"{first}-{origin['checkpoint_id']}.json"
        require(digest(reference)==expected["file_sha256"],"教师基准结果已变更")
        ref=read(reference)
        post=evaluate(folder,cfg,step,first,100,baseline=old["goal_task_v2"])
        evidence[str(first)]=compare_legacy(ref,post,rules)
        if first==581001:
            name="起步控制回归样本-20261220.json"
            require(digest(Q/name)==HASHES[name],"专项起步样本已变更")
            starts=startup_regression(folder,cfg,checkpoint(0),checkpoint(step),read(Q/name),ref,post)
            fixed(ROOT/"startup-regression.json",dict(sample_sha256=HASHES[name],**starts))
    mixed=evaluate(folder,cfg,step,*PLAN["mixed_seeds"])
    evidence["mixed"]=confirm_mixed(mixed,rules)
    evidence["passed"]=all(evidence["mixed"].values()) and all(
        row["passed"] for panel in ("581001","583001") for row in evidence[panel].values())
    fixed(ROOT/"protection.json",evidence)
    require(evidence["passed"],"能力保护未通过，保留全部失败证据，需修正复测")
    model,_,_=load_review_model(folder,cfg,resolve_frozen_configuration(cfg),42,checkpoint(step))
    payload=pack(model.policy)
    require(sha256(payload).hexdigest()==read(ROOT/"B-response.json")["final_actor_sha256"],"B 末端权重变更")
    return payload


def claim_coverage(registry):
    """Only the original pre-fit coverage block is recoverable here, under both locks."""
    expected = {
        "status.json":"21f41e0f44a1da281f4b5e52fc3cf7108caee5b7a4446548bb94111396b26b90",
        "demonstrations.json":"8981af44e9449cf53f4ed00293794f520394beef7f09cbf4ccef25927cc65c73",
        "source.json":"5c952ae571c9aa1337e1227445a7c61287969428490eeabd197f0686ab05c361",
        "protocol.json":"c6c90236b28e52d6062f5efb017a60cb447cde3a959e7bad5402e2ede6381ca1",
    }
    state=read(STATE)
    require(state["phase"]=="blocked" and state["prior"]["phase"]=="supplemental_demonstrations"
            and process_identity(state["pid"])!=state["identity"], "只允许修复已退出的示范覆盖阻断")
    require(all(not (ROOT/name).is_symlink() and digest(ROOT/name)==h for name,h in expected.items())
            and read(ROOT/"protocol.json")==PLAN, "原始阻断、示范、教师或交接方案已改变")
    require(not any(p for pattern in ("coverage-*","*.npz","pilot-*","formal-*","distillation.json",
                                      "initial-actors.json","comparison.json","protection.json")
                    for p in ROOT.glob(pattern)), "已进入后续交接阶段，禁止重复修复")
    with registry.connect() as db:
        for rid,body in db.execute("SELECT id,config FROM runs WHERE config LIKE '%unified_transfer%'"):
            require(json.loads(body).get("unified_transfer",{}).get("source_run")!=SOURCE,
                    f"已有交接实验 {rid}，不重复提交")
    fixed(ROOT/"coverage-claim.json",dict(blocked=state,inputs=expected,
          pilot_base="e4a45a0100da54f58d5763e32f07ee07046f40924f653b373ba4d715ce8b801a",
          formal_base="9e31fbdfd100edefd34e84254223c3736ba040fd19cdec0b861fc15fa0754ea7"))


def run(r,tc,*,coverage=False):
    import torch
    torch.set_num_threads(PLAN["cpu_threads"])
    torch.set_num_interop_threads(1)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:PLAN["cpu_threads"]])
    registry=experiment_registry(DATA)
    with training_slot():
        training_idle(registry)
        require(not r.other_reviewers(),"原终局复核仍在运行")
        if coverage:
            claim_coverage(registry)
        progress("verifying_source",coverage_repair=coverage)
        origin=archive(r,tc,ROOT)
        fixed(ROOT/"protocol.json",PLAN)
        progress("archived",origin=origin)
        old=read(ROOT/"teacher"/"configuration.json")
        base=configuration(old,PLAN["pilot_steps"])
        if coverage:
            claim=read(ROOT/"coverage-claim.json")
            require(config_sha256(base)==claim["pilot_base"]
                    and config_sha256(configuration(old,PLAN["formal_steps"]))==claim["formal_base"],
                    "短训或正式配置发生变化")
        regression("coverage-regression" if coverage else "regression")
        progress("preparing_demonstrations")
        teacher,saved,invalid=load_review_model(ROOT/"teacher",old,resolve_frozen_configuration(old),
                                              42,origin["checkpoint_id"])
        require(not invalid and saved["checkpoint_id"]==origin["checkpoint_id"],"禁止回退教师")
        collect=coverage_demonstrations if coverage else demonstrations
        data=collect(ROOT,teacher.policy,old,base,progress)
        unified=student(base)
        fresh=pack(unified)
        direct(unified,teacher.policy)
        initial=pack(unified)
        del teacher
        progress("distilling")
        trained=distill(unified,data,ROOT,PLAN)
        actors={"B":trained,"A":initial,"C":fresh}
        fixed(ROOT/"initial-actors.json",{k:sha256(v).hexdigest() for k,v in actors.items()})
        for arm,payload in actors.items():
            with (ROOT/f"{arm}.npz").open("xb") as out:
                out.write(payload)
        del unified,data
    run_id=pilots(registry,old,base,origin)
    finish(r,registry,run_id,origin,old,base)


def finish(r,registry,run_id,origin,old,base):
    payload=qualify(registry,run_id,origin,old)
    r.source()
    require(digest(Q/"终局候选复验.json")==origin["review_sha256"],"独立复验记录变更")
    require(shutil.disk_usage(DATA).free>=PLAN["minimum_free_gib"]*2**30,"正式训练数据盘余量不足")
    pilot=verify_fork_checkpoint(registry.run_path(run_id),registry.run_config(run_id),checkpoint(base["steps"]))
    provenance=dict(origin,pilot_run=run_id,pilot_checkpoint_id=pilot["checkpoint_id"],
                    pilot_model_sha256=pilot["model_sha256"])
    fixed(ROOT/"formal-origin.json",dict(provenance,actor_sha256=sha256(payload).hexdigest()))
    run_id,cfg=launched(registry,configuration(old,PLAN["formal_steps"],update=PLAN.get("update")),provenance,"formal","B",payload)
    path=registry.run_path(run_id)
    wait_for(registry,run_id,cfg["checkpoint_interval"],formal=True)
    zero=verify_fork_checkpoint(path,cfg,checkpoint(0))
    first=verify_fork_checkpoint(path,cfg,checkpoint(cfg["checkpoint_interval"]))
    model,_,_=load_review_model(path,cfg,resolve_frozen_configuration(cfg),42,checkpoint(0))
    require(pack(model.policy)==payload and not model.policy.optimizer.state
            and zero["curriculum_state"]["course_stage"]=="A" and not zero["curriculum_state"]["course_results"]
            and zero["curriculum_state"]["mixed"]["speed_level"]==0 and first["updates"]>0,
            "正式实验权重、起点或更新计数不符")
    progress("formal_running",run=run_id,pilot=read(ROOT/"pilot-B.json")["run"],
             verified_step=first["step"],actor_sha256=sha256(payload).hexdigest(),
             model_sha256=zero["model_sha256"],config_sha256=config_sha256(cfg))


def regression(prefix):
    progress("regression")
    with (ROOT/f"{prefix}.log").open("xb") as log:
        subprocess.run([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",
                        "--basetemp",str(ROOT/f"{prefix}-temp"),"tests/test_unified_actor.py",
                        "tests/test_unified_handoff.py","tests/test_motion.py","tests/test_trajectory.py",
                        "tests/test_position_yaw_training.py","-k","not sac"],cwd=PROJECT,
                       env={**os.environ,"NEUROFLIGHT_MIGRATION_REGRESSION":"1"},
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def compare_inputs(panel,baseline_id,step,kind,first):
    previous=UPDATE if "response" in PLAN else ORIGINAL
    before=read(previous/f"{baseline_id}-{step}-{kind}-{first}.json")
    require(before["evaluation_task"]==panel["evaluation_task"] and before["seeds"]==panel["seeds"],
            "对照任务或种子不匹配")
    keys=("seed","task_kind","speed_level","route_seed","route_spec","route_angle_rad","yaw_mode",
          "initial_position_m","initial_rpy_rad","initial_linear_velocity_world_m_s",
          "initial_angular_velocity_body_rad_s","target_position_m","target_yaw_rad","stop_interval")
    for stage in "ABC":
        pair=(x["stages"][stage]["rows"] for x in (before,panel))
        require(all(all(a.get(k)==b.get(k) for k in keys) for a,b in zip(*pair,strict=True)),
                "对照航线、任务或初态不匹配")


def verify_predecessor(registry,base,spec):
    for filename,key in (("status.json","blocked_status"),("comparison.json","prior_comparison"),
                         ("distillation.json","prior_distillation"),("demonstrations-repaired.json","prior_ledger")):
        require(digest(ORIGINAL/filename)==spec[key], "首轮失败证据或示范数据变更")
    prior=read(ORIGINAL/"status.json")
    require(prior["phase"]=="blocked" and process_identity(prior["pid"])!=prior["identity"]
            and not (ORIGINAL/"formal-B.json").exists(),"原交接仍在运行或已登记正式训练")
    previous=read(ORIGINAL/"protocol.json")
    require(previous=={k:v for k,v in PLAN.items() if k!="stability"}
            and read(ORIGINAL/"distillation.json")["data"]==spec["data"],"原对照协议或示范数据不一致")
    controls=read(ORIGINAL/"comparison.json")
    with registry.connect() as db:
        related={rid:state for rid,state,body in db.execute(
            "SELECT id,status,config FROM runs WHERE config LIKE '%unified_transfer%'")
            if json.loads(body).get("unified_transfer",{}).get("source_run")==SOURCE}
    require(related=={x["run"]:"completed" for x in controls.values()} and len(related)==3,
            "交接注册表异常、任务状态已改变或已有修复任务")
    for arm in "ABC":
        pilot=read(ORIGINAL/f"pilot-{arm}.json")
        rid=pilot["run"]
        cfg=registry.run_config(rid)
        require(cfg==dict(base,unified_transfer=pilot["origin"]) and pilot["config_sha256"]==config_sha256(cfg)
                and pilot["origin"]["protocol_sha256"]==config_sha256(previous)
                and pilot["origin"]["arm"]==arm and pilot["origin"]["phase"]=="pilot"
                and controls[arm]["run"]==rid and read(ORIGINAL/f"{arm}-trial.json")==controls[arm],
                "旧短训对照、身份或配置失配")
        for i,step in enumerate((0,base["steps"]//2,base["steps"])):
            cp=verify_fork_checkpoint(registry.run_path(rid),cfg,checkpoint(step))
            first,count=PLAN["trial_seeds"]
            for kind in ("mixed","historic"):
                panel=read(ORIGINAL/f"{rid}-{step}-{kind}-{first}.json")
                require(panel["model_sha256"]==cp["model_sha256"] and panel["config_sha256"]==config_sha256(cfg)
                        and panel["seeds"]==list(range(first,first+count)) and panel["policy"]=="deterministic"
                        and sum(v["successes"] for v in panel["stages"].values())/(3*count)
                            ==controls[arm]["scores"][i][kind]["successes"], "原短训检查点或对照数据不符")
    return controls


def run_repair(r,tc):
    from neuroflight.training.unified_distillation import check_closed_loop,distill_stable
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:PLAN["cpu_threads"]])
    registry=experiment_registry(DATA)
    require(not r.other_reviewers(),"终局复核未释放")
    with training_slot():
        training_idle(registry)
        old=read(ORIGINAL/"teacher"/"configuration.json")
        base=configuration(old,PLAN["pilot_steps"])
        controls=verify_predecessor(registry,base,PLAN["stability"])
        origin=archive(r,tc,ORIGINAL)
        progress("verifying_repair",origin=origin)
        fixed(ROOT/"protocol.json",PLAN)
        fixed(ROOT/"source.json",read(ORIGINAL/"source.json"))
        fixed(ROOT/"lineage.json",dict(original=str(ORIGINAL),controls={k:v["run"] for k,v in controls.items()},
              code={name:digest(PROJECT/name) for name in ("scripts/unified-handoff.py",
                  "src/neuroflight/training/unified_distillation.py","src/neuroflight/training/unified_study.py")}))
        regression("regression")
        teacher,saved,invalid=load_review_model(ORIGINAL/"teacher",old,resolve_frozen_configuration(old),
                                               42,origin["checkpoint_id"])
        require(not invalid and saved["checkpoint_id"]==origin["checkpoint_id"],"禁止回退教师")
        progress("distilling",teacher_step=saved["step"])
        unified=student(base)
        trained=distill_stable(unified,teacher.policy,base,ORIGINAL,ROOT,PLAN)
        del teacher
        require(sha256(trained).hexdigest()!=read(ORIGINAL/"initial-actors.json")["B"],"禁止重复使用失稳模型")
        fixed(ROOT/"initial-actors.json",{"B":sha256(trained).hexdigest()})
        with (ROOT/"B.npz").open("xb") as out:
            out.write(trained)
        progress("checking_closed_loop")
        check_closed_loop(unified,base,old,ROOT,PLAN)
        del unified
    run_id=pilots(registry,old,base,origin,controls=controls)
    finish(r,registry,run_id,origin,old,base)


def repair(r,tc,flags):
    global ROOT,STATE,PLAN
    if not flags["review_complete"] or flags["active_runs"] or flags.get("coordinator_alive",True):
        return
    require(flags["free_gib"]>=PLAN["minimum_free_gib"] and REPAIR.resolve()==REPAIR,"数据空间或路径异常")
    with (ORIGINAL/"handoff.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (REPAIR/"status.json").exists():
            return
        spec=read(PROJECT/"configs/unified-distillation-v2.json")
        require(digest(ORIGINAL/"status.json")==spec["blocked_status"],"仅允许修复已核验的蒸馏阻断")
        ROOT,STATE,PLAN=REPAIR,REPAIR/"status.json",dict(PLAN,stability=spec)
        ROOT.mkdir(exist_ok=True)
        try:
            run_repair(r,tc)
        except Exception as e:
            traceback.print_exc()
            if STATE.exists():
                progress("blocked",reason=str(e),prior=read(STATE))
            raise


def update_statistics(registry,run):
    from math import isfinite
    from statistics import median
    with registry.connect() as db:
        rows=[json.loads(row[0])["metrics"] for row in db.execute(
            "SELECT payload FROM metrics WHERE run_id=? AND step>0 ORDER BY step",(run,))]
    out=dict(run=run,rounds=len(rows))
    require(len(rows)==PLAN["pilot_steps"]//registry.run_config(run)["hyperparameters"]["n_steps"],
            "短训指标轮数不完整")
    for key in ("approx_kl","clip_fraction","learning_rate"):
        values=[r["train/"+key] for r in rows]
        require(all(isfinite(v) for v in values),"短训指标非有限")
        out[key]=dict(median=median(values),maximum=max(values))
    return out


def verify_update_inputs(registry,old,base):
    spec=PLAN["update"]
    source=read(ORIGINAL/"protocol.json")
    require(source=={k:v for k,v in PLAN.items() if k not in ("stability","update")}
            and read(REPAIR/"protocol.json")==dict(source,stability=PLAN["stability"]),
            "对照预算、保护门槛或既有协议变化")
    previous={}
    original=configuration(old,PLAN["pilot_steps"])
    require(base==dict(original,hyperparameters=dict(original["hyperparameters"],learning_rate=spec["learning_rate"]),
                       algorithm_overrides={"learning_rate":spec["learning_rate"]}),"仅允许改变学习率")
    for folder,version,arms in ((ORIGINAL,"v1","ABC"),(REPAIR,"v2","B")):
        prior=read(folder/"status.json")
        require(prior["phase"]=="blocked" and process_identity(prior["pid"])!=prior["identity"]
                and not (folder/"formal-B.json").exists(),"交接仍在运行或已有正式任务")
        for filename,expected in spec[version].items():
            f=folder/filename
            require(f.parent==folder and f.resolve()==f and digest(f)==expected,"既有交接证据异常 "+filename)
        for arm in arms:
            record=read(folder/f"pilot-{arm}.json")
            run=record["run"]
            cfg=registry.run_config(run)
            meta=record["origin"]
            require(cfg==dict(original,unified_transfer=meta) and config_sha256(cfg)==record["config_sha256"]
                    and meta["phase"]=="pilot" and meta["arm"]==arm
                    and meta["protocol_sha256"]==config_sha256(read(folder/"protocol.json"))
                    and meta["actor_sha256"]==digest(folder/f"{arm}.npz"),"短训来源或配置变化")
            for step in (0,original["steps"]):
                verify_fork_checkpoint(registry.run_path(run),cfg,checkpoint(step))
            previous[run]=meta
    with registry.connect() as db:
        related={rid:status for rid,status,body in db.execute(
            "SELECT id,status,config FROM runs WHERE config LIKE '%unified_transfer%'")
            if json.loads(body).get("unified_transfer",{}).get("source_run")==SOURCE}
    require(len(previous)==4 and related==dict.fromkeys(previous,"completed"),"已有交接实验或状态异常")
    require(read(REPAIR/"closed-loop.json")["passed"] and
            read(REPAIR/"closed-loop.json")["actor_sha256"]==read(REPAIR/"distillation.json")["actor_sha256"]
            ==spec["v2"]["B.npz"],"蒸馏闭环证据无效")
    return previous


def run_update(r,tc):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:PLAN["cpu_threads"]])
    registry=experiment_registry(DATA)
    require(not r.other_reviewers(),"终局复核未释放")
    with training_slot():
        training_idle(registry)
        old=read(ORIGINAL/"teacher"/"configuration.json")
        base=configuration(old,PLAN["pilot_steps"],update=PLAN["update"])
        previous=verify_update_inputs(registry,old,base)
        origin=archive(r,tc,ORIGINAL)
        progress("verifying_update",origin=origin)
        fixed(ROOT/"protocol.json",PLAN)
        fixed(ROOT/"source.json",read(ORIGINAL/"source.json"))
        fixed(ROOT/"lineage.json",dict(original=str(ORIGINAL),distilled=str(REPAIR),previous=previous,
              code={name:digest(PROJECT/name) for name in ("scripts/unified-handoff.py",
                  "src/neuroflight/training/unified_distillation.py","src/neuroflight/training/unified_study.py")}))
        regression("regression")
        actors={}
        for arm in "ABC":
            folder=REPAIR if arm=="B" else ORIGINAL
            raw=(folder/f"{arm}.npz").read_bytes()
            expected=read(folder/f"pilot-{arm}.json")["origin"]["actor_sha256"]
            require(sha256(raw).hexdigest()==expected,"第零步权重不一致")
            with (ROOT/f"{arm}.npz").open("xb") as out:
                out.write(raw)
            actors[arm]=expected
        fixed(ROOT/"initial-actors.json",actors)
    run_id=pilots(registry,old,base,origin,verified=previous)
    finish(r,registry,run_id,origin,old,base)


def update_trial(r,tc,flags):
    global ROOT,STATE,PLAN
    if (not flags["review_complete"] or flags["active_runs"] or flags.get("coordinator_alive",True)
            or flags.get("repair_alive",True) or flags.get("update") is not None):
        return
    require(flags["free_gib"]>=PLAN["minimum_free_gib"] and UPDATE.resolve()==UPDATE,"数据空间或路径异常")
    with (ORIGINAL/"handoff.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if UPDATE.exists():
            return
        spec=read(PROJECT/"configs/unified-update-v3.json")
        require(digest(REPAIR/"status.json")==spec["v2"]["status.json"],"无法复核既有阻断")
        PLAN=dict(PLAN,stability=read(PROJECT/"configs/unified-distillation-v2.json"),update=spec)
        ROOT,STATE=UPDATE,UPDATE/"status.json"
        ROOT.mkdir()
        progress("preflight_update")
        try:
            run_update(r,tc)
        except Exception as exc:
            traceback.print_exc()
            progress("blocked",reason=str(exc),prior=read(STATE))
            raise


def verify_response_inputs(registry,base):
    spec=PLAN["response"]
    for folder,files in ((UPDATE,spec["evidence"]),(Q/"unified-dev/transfer/response-v4",spec["development"])):
        for name,expected in files.items():
            file=folder/name
            require(file.parent==folder and file.resolve()==file and digest(file)==expected,"复验记录已变更 "+name)
    protocol=read(UPDATE/"protocol.json")
    state=read(UPDATE/"status.json")
    require(protocol=={k:v for k,v in PLAN.items() if k!="response"}
            and spec["version"]=="response-v4" and state["phase"]=="blocked"
            and process_identity(state["pid"])!=state["identity"]
            and read(UPDATE/"protection.json")["passed"] is False
            and not any((d/"formal-B.json").exists() for d in (ORIGINAL,REPAIR,UPDATE)),
            "不是预定的能力保护阻断，或已登记正式实验")
    controls=read(UPDATE/"comparison.json")
    prior=read(UPDATE/"lineage.json")["previous"]
    require(len(prior)==4,"来源记录缺失")
    first,count=PLAN["trial_seeds"]
    for arm in "ABC":
        pilot=read(UPDATE/f"pilot-{arm}.json")
        run=pilot["run"]
        cfg=registry.run_config(run)
        origin=pilot["origin"]
        require(cfg==dict(base,unified_transfer=origin) and config_sha256(cfg)==pilot["config_sha256"]
                and origin["protocol_sha256"]==config_sha256(protocol) and origin["phase"]=="pilot"
                and origin["arm"]==arm and origin["actor_sha256"]==digest(UPDATE/f"{arm}.npz")
                and run==controls[arm]["run"] and read(UPDATE/f"{arm}-trial.json")==controls[arm],
                "对照训练配置、权重或来源不一致")
        for i,step in enumerate((0,base["steps"]//2,base["steps"])):
            cp=verify_fork_checkpoint(registry.run_path(run),cfg,checkpoint(step))
            score=controls[arm]["scores"][i]
            for panel in ("mixed","historic"):
                data=read(UPDATE/f"{run}-{step}-{panel}-{first}.json")
                require(cp["model_sha256"]==data["model_sha256"] and data["policy"]=="deterministic"
                        and data["config_sha256"]==pilot["config_sha256"] and score["step"]==step
                        and data["seeds"]==list(range(first,first+count)) and not data["skipped"]
                        and sum(g["successes"] for g in data["stages"].values())/(3*count)
                            ==score[panel]["successes"], "缺失可比较的同预算评估")
        prior[run]=origin
    with registry.connect() as db:
        related={rid:(status,json.loads(body)["unified_transfer"]) for rid,status,body in db.execute(
            "SELECT id,status,config FROM runs WHERE config LIKE '%unified_transfer%'")
            if json.loads(body).get("unified_transfer",{}).get("source_run")==SOURCE}
    require(len(prior)==7 and related=={rid:("completed",info) for rid,info in prior.items()},
            "有未核验的任务或已有正式实验，不重复提交")
    return prior,controls


def run_response(r,tc):
    from neuroflight.training.unified_response import distill_response
    from neuroflight.training.unified_distillation import check_closed_loop
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:PLAN["cpu_threads"]])
    registry=experiment_registry(DATA)
    require(not r.other_reviewers(),"其他复核正在运行")
    with training_slot():
        training_idle(registry)
        old=read(ORIGINAL/"teacher"/"configuration.json")
        base=configuration(old,PLAN["pilot_steps"],update=PLAN["update"])
        prior,controls=verify_response_inputs(registry,base)
        origin=archive(r,tc,ORIGINAL)
        fixed(ROOT/"protocol.json",PLAN)
        fixed(ROOT/"source.json",read(ORIGINAL/"source.json"))
        fixed(ROOT/"lineage.json",dict(original=str(ORIGINAL),controls=str(UPDATE),previous=prior,
              code={n:digest(PROJECT/n) for n in ("scripts/unified-handoff.py",
                  "src/neuroflight/training/unified_response.py","src/neuroflight/training/unified_distillation.py",
                  "src/neuroflight/training/unified_study.py")}))
        regression("regression")
        progress("distilling_response",teacher=origin["checkpoint_id"])
        policy=student(base)
        payload=distill_response(policy,base,ORIGINAL,ROOT,PLAN)
        fixed(ROOT/"initial-actors.json",{"B":sha256(payload).hexdigest()})
        with (ROOT/"B.npz").open("xb") as out:
            out.write(payload)
        progress("checking_closed_loop")
        check_closed_loop(policy,base,old,ROOT,PLAN)
        del policy
    run_id=pilots(registry,old,base,origin,controls=controls,verified=prior)
    finish(r,registry,run_id,origin,old,base)


def response_trial(r,tc,flags):
    global ROOT,STATE,PLAN
    if (not flags["review_complete"] or flags["active_runs"] or flags.get("response") is not None
            or any(flags.get(k,True) for k in ("coordinator_alive","repair_alive","update_alive"))):
        return
    require(flags["free_gib"]>=PLAN["minimum_free_gib"] and RESPONSE.resolve()==RESPONSE,"路径或空间异常")
    with (ORIGINAL/"handoff.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RESPONSE.exists():
            return
        spec=read(PROJECT/"configs/unified-response-v4.json")
        require(digest(UPDATE/"status.json")==spec["evidence"]["status.json"],"未找到已核验的阻断")
        PLAN=dict(PLAN,stability=read(PROJECT/"configs/unified-distillation-v2.json"),
                  update=read(PROJECT/"configs/unified-update-v3.json"),response=spec)
        ROOT,STATE=RESPONSE,RESPONSE/"status.json"
        ROOT.mkdir()
        progress("preflight_response")
        try:
            run_response(r,tc)
        except Exception as exc:
            traceback.print_exc()
            progress("blocked",reason=str(exc),prior=read(STATE))
            raise


def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--dispatch",action="store_true",help="仅在终局验证完成后派发一次")
    group.add_argument("--execute",action="store_true",help=argparse.SUPPRESS)
    group.add_argument("--resume-coverage",action="store_true",help="仅接续已核验的示范覆盖阻断")
    group.add_argument("--repair-distillation",action="store_true",help="只修复原蒸馏失稳，复用已登记的 A、C 组")
    group.add_argument("--update-trial",action="store_true",help="一次性复核同一初始策略下 PPO 更新幅度的影响")
    group.add_argument("--response-trial",action="store_true",help="仅针对已核验的 v3 能力保护失败，复用同预算对照")
    args=parser.parse_args()
    r,tc=modules()
    flags=readiness(r,tc)
    if (REPAIR/"status.json").is_file():
        event=read(REPAIR/"status.json")
        flags["repair"]=event
        flags["repair_alive"]=event["identity"] is not None and process_identity(event["pid"])==event["identity"]
    if (UPDATE/"status.json").is_file():
        event=read(UPDATE/"status.json")
        flags["update"]=event
        flags["update_alive"]=event["identity"] is not None and process_identity(event["pid"])==event["identity"]
    if (RESPONSE/"status.json").is_file():
        event=read(RESPONSE/"status.json")
        flags["response"]=event
        flags["response_alive"]=event["identity"] is not None and process_identity(event["pid"])==event["identity"]
    if flags.get("formal"):
        # The coordinator exits after the first checkpoint. Its receipt is historical.
        for key in ("handoff","repair","update","response"):
            event=flags.get(key)
            if event and event.get("run")==flags["formal"]["run"] and event["phase"]=="formal_running":
                flags[key]=dict(event,phase="handoff_complete",launch_phase=event["phase"])
        print(json.dumps(flags,ensure_ascii=False),flush=True)
        return
    print(json.dumps(flags,ensure_ascii=False),flush=True)
    if args.response_trial:
        return response_trial(r,tc,flags)
    if args.update_trial:
        return update_trial(r,tc,flags)
    if args.repair_distillation:
        return repair(r,tc,flags)
    if not flags["review_complete"]:
        return
    if args.resume_coverage:
        if not STATE.exists() or flags["coordinator_alive"] or flags["handoff"]["phase"]!="blocked":
            return
    elif not (args.dispatch or args.execute) or STATE.exists():
        return
    if flags["active_runs"] or r.other_reviewers():
        print("等待训练槽或串行复验释放")
        return
    require(shutil.disk_usage(DATA).free>=PLAN["minimum_free_gib"]*2**30,"可用空间不足")
    if args.dispatch:
        try:
            with training_slot():
                pass
        except TrainingBusy:
            print("等待独立训练释放单任务锁")
            return
        ROOT.mkdir(exist_ok=True)
        with (ROOT/"worker.log").open("ab") as log:
            p=subprocess.Popen([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--execute"],cwd=PROJECT,
                               stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        print("交接进程",p.pid)
        return
    require(not ROOT.is_symlink(), "交接路径异常")
    with (ROOT/"handoff.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if STATE.exists()!=args.resume_coverage:
            return
        try:
            run(r,tc,coverage=args.resume_coverage)
        except Exception as e:
            traceback.print_exc()
            prior=read(STATE) if STATE.exists() else {}
            if prior.get("pid")==os.getpid() or not prior:
                progress("blocked",reason=str(e),prior=prior)
            raise


if __name__=="__main__":
    main()
