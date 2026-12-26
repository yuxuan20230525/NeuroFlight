"""No optimization in preflight. The cross-process regression runs only after selection."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neuroflight.training import manager
from neuroflight.training.artifacts import write_json
from neuroflight.training.checkpoints import publish_checkpoint
from neuroflight.training.managed import _model
from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration
from neuroflight.training.precision_review import load_review_model, panel_environment
from neuroflight.training.registry import Registry
from neuroflight.training.unified_initial import FILE, VERSION, pack, restore_actor
from neuroflight.training.unified_study import (
    student, compare_legacy, rank, select_source, verify_response, record_demo,
)

PROJECT = Path(__file__).resolve().parents[1]
PLAN = json.loads((PROJECT/"configs/unified-handoff.json").read_text())


def settings():
    c=freeze_config(algo="ppo",steps=1024,seed=42,checkpoint_interval=256,
                    goal_task_v2=new_v2_task({"unified":{}},algo="ppo"))
    payload=pack(student(c))
    c["unified_transfer"] = dict(version=VERSION,arm="B",phase="pilot",source_run=PLAN["source_run"],
        checkpoint_id=PLAN["stop_checkpoint"],source_model_sha256="1"*64,review_sha256="2"*64,
        protocol_sha256="3"*64,actor_sha256=sha256(payload).hexdigest())
    return c,payload


def test_initialization_keeps_critic_noise_and_optimizer(tmp_path):
    c,raw=settings()
    resolved=resolve_frozen_configuration(c)
    with closing(panel_environment(resolved,c["goal_task_v2"],"A")) as env:
        learner=_model(c,env,83)
        p=learner.policy
        assert pack(p)!=raw
        critic=[x.clone() for x in p.mlp_extractor.value_net.parameters()]
        std=p.log_std.clone()
        restore_actor(p,raw,c["unified_transfer"]["actor_sha256"])
        assert pack(p)==raw and not p.optimizer.state and torch.equal(p.log_std,std)
        assert all(torch.equal(x,y) for x,y in zip(critic,p.mlp_extractor.value_net.parameters()))
    from neuroflight.envs.goal_v2 import PositionYawEnv
    with closing(PositionYawEnv(configuration=resolved,task=c["goal_task_v2"])) as env:
        learner=_model(c,env,83)
        restore_actor(learner.policy,raw,c["unified_transfer"]["actor_sha256"])
        env.seed_sampler(42)
        cp=publish_checkpoint(tmp_path,c,learner,1,0)
    other,_,_=load_review_model(tmp_path,c,resolved,92,cp["checkpoint_id"])
    assert pack(other.policy)==raw
    assert (tmp_path/cp["path"]/"manifest.json").exists()


@pytest.mark.parametrize("bad",["dtype","shape","extra","nan","digest"])
def test_bad_actor_never_partially_applied(bad):
    c,raw=settings()
    p=student(c)
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        changes=dict(f)
    k="action_net.weight"
    if bad=="dtype": changes[k]=changes[k].astype(np.float64)
    if bad=="shape": changes[k]=changes[k][:2]
    if bad=="extra": changes["hold_actor"]=changes[k]
    if bad=="nan": changes[k][0,1]=np.nan
    changes["mlp_extractor.policy_net.0.weight"]*=2.
    buf=BytesIO()
    np.savez(buf,**changes)
    corrupt=buf.getvalue()
    with pytest.raises(ValueError):
        restore_actor(p,corrupt,"0"*64 if bad=="digest" else sha256(corrupt).hexdigest())
    assert pack(p)==raw


def test_registry_records_one_initialization(tmp_path,monkeypatch):
    c,raw=settings()
    registry=Registry(tmp_path)
    called=[]
    monkeypatch.setattr(manager,"_spawn", lambda *args:called.append(args[1]))
    with pytest.raises(ValueError):
        manager._launch(registry,c,0)
    with pytest.raises(ValueError):
        manager._launch(registry,c,0,initial_actor=raw+b"x")
    rid=manager._launch(registry,c,0,initial_actor=raw)
    assert called==[rid] and (registry.run_path(rid)/FILE).read_bytes()==raw
    assert registry.configuration_snapshot(rid)["configuration"]==c
    c["unified_transfer"].update(phase="formal",arm="A")
    with pytest.raises(ValueError):
        resolve_frozen_configuration(c)


def test_wait_for_actual_terminal_evidence(tmp_path):
    state=tmp_path/"state.json"
    write_json(state,dict(phase="standard_final"))
    r=SimpleNamespace(STATE=state,REVIEW=tmp_path)
    with pytest.raises(ValueError,match="终局"):
        select_source(r,None,[],[],set())


def test_unauthorized_start_and_repeated_wake_are_inert(tmp_path,monkeypatch):
    script=runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))
    main=script["main"]
    monkeypatch.setattr(sys,"argv",["handoff","--dispatch"])
    def fail(*args,**kwargs):
        raise AssertionError("unexpected launch")
    monkeypatch.setattr(subprocess,"Popen",fail)
    sandbox=tmp_path/"state"
    main.__globals__.update(modules=lambda:(None,None),STATE=sandbox,
                            readiness=lambda *_:{"review_complete":False})
    main()
    sandbox.touch()
    main.__globals__["readiness"]=lambda *_:{"review_complete":True}
    main()


def test_failed_flight_never_enters_demo():
    c,_=settings()
    learner=student(c)
    with closing(panel_environment(resolve_frozen_configuration(c),c["goal_task_v2"],"A")) as env:
        seed=8100999
        meta,frames=record_demo(env,learner,seed,("track","tangent",0),30)
        assert meta["seed"]==seed and not meta["accepted"] and frames is None
        json.dumps(meta,allow_nan=False)


def test_objective_does_not_reward_a_single_weak_stage():
    def candidate(c):
        row=dict(heading_modes={"fixed":{"success_rate":.8}},completed=100,hover_passes=100,
                 rmse_m=.02,p95_m=.03,peak_m=.08,height_rmse_m=.01,yaw_rmse_rad=.02,yaw_peak_rad=.04,hold_s_all=6.)
        stages={label:dict(row,successes=n) for label,n in zip("ABC",c)}
        return dict(qualified_both=False,screening=dict(stages=stages),holdout=dict(stages=stages))
    assert rank(candidate([95,95,79]))>rank(candidate([100,100,70]))


def test_paired_gate_fails_with_missing_or_degraded_flights():
    def panel(n):
        rows=[dict(seed=i,route_seed=i,yaw_mode=("fixed","tangent","independent")[i%3],
                   initial_position_m=[0,0,1],initial_rpy_rad=[0]*3,initial_linear_velocity_world_m_s=[0]*3,
                   initial_angular_velocity_body_rad_s=[0]*3,task_success=i<n,completed_horizon=True,
                   hover_success=True,tracking_gate_results={},tracking_rmse_m=.04,tracking_yaw_rmse_rad=.01)
              for i in range(100)]
        return {"stages":{k:dict(rows=rows) for k in "ABC"}}
    rules=PLAN["protection"]
    assert compare_legacy(panel(79),panel(79),rules)["C"]["passed"]
    assert not compare_legacy(panel(79),panel(65),rules)["C"]["passed"]
    bad=panel(79)
    bad["stages"]["A"]["rows"].pop()
    with pytest.raises(ValueError):
        compare_legacy(panel(79),bad,rules)


@pytest.mark.skipif(os.getenv("NEUROFLIGHT_MIGRATION_REGRESSION")!="1", reason="等待终局验收")
def test_cross_process_pilot_restore(tmp_path):
    # The coordinator owns the global training lock throughout this private test.
    c,raw=settings()
    (tmp_path/FILE).write_bytes(raw)
    write_json(tmp_path/"configuration.json",c)
    worker="""
import json,sys
from pathlib import Path
from neuroflight.training.managed import train_managed
folder=Path(sys.argv[1])
attempt=int(sys.argv[2])
cfg=json.loads((folder/'configuration.json').read_text())
events=[]
train_managed(folder,cfg,attempt_id=attempt,resume=attempt>1,emit=events.append,
    stop_requested=lambda:any(e['type']=='progress' and e['step']>=attempt*512 for e in events),
    reward_logging='review')
if attempt>1:
    saved=json.loads((folder/'checkpoints/00000001-000000000512/manifest.json').read_text())
    assert events[0]['type']=='restored' and events[0]['curriculum_state']==saved['curriculum_state']
"""
    for attempt in (1,2):
        subprocess.run([sys.executable,"-B","-c",worker,str(tmp_path),str(attempt)],check=True)
        if attempt==1:
            (tmp_path/FILE).rename(tmp_path/"unavailable.npz")
    assert verify_response(tmp_path,c,"00000001-000000000000","00000002-000000001024")["updates"]==8


def test_fold_record_compares_json_without_replacing_previous_data(tmp_path):
    from neuroflight.training.unified_study import fixed
    f = tmp_path/"demonstrations.json"
    fixed(f, {"stop_interval": (10,60)})
    fixed(f, {"stop_interval": [10,60]})
    with pytest.raises(ValueError):
        fixed(f, {"stop_interval": (10,61)})
    assert json.loads(f.read_bytes())["stop_interval"]==[10,60]


def test_legacy_startup_probe_matches_seed_and_keeps_early_failures():
    from neuroflight.training.unified_study import startup_probe
    c,_ = settings()
    policy = student(c)
    legacy = json.loads((PROJECT/"configs/trajectory-aligned.json").read_text())
    task = freeze_config(algo="ppo",seed=42,steps=2048,
                         goal_task_v2=new_v2_task(legacy,algo="ppo"))["goal_task_v2"]
    with closing(panel_environment(resolve_frozen_configuration(c),task,"C")) as env:
        limit = task["precision"]["yaw_levels_deg"]["C"][-1]
        seed = 581040
        _,info = env.reset(seed=seed,evaluation_yaw_deg=limit)
        sample = info["episode_sample"]
        case = dict(seed=seed,route_seed=sample["route_seed"],mode=sample["yaw_mode"],
                    initial={"initial_position_m":sample["initial_position_m"]})
        report = startup_probe(env,case,limit,policy,policy)
        assert len(report["points"][0]["gradient_norms"])==4
        assert report["windows"]["5"]["samples"]==max(0,report["prefix_steps"]-100)
        if report["prefix_steps"]<=100:
            assert report["windows"]["1"]["rmse_m"] is None
        with pytest.raises(ValueError,match="航线"):
            startup_probe(env,dict(case,route_seed=-1),limit,policy,policy)
        json.dumps(report,allow_nan=False)


def test_formal_transfer_records_validated_pilot_as_well_as_teacher():
    c,_=settings()
    origin=c["unified_transfer"]
    origin.update(phase="formal")
    with pytest.raises(ValueError):
        resolve_frozen_configuration(c)
    origin.update(pilot_run="20261221T002001Z-ppo-1234567890",pilot_checkpoint_id="00000001-000000032768",
                  pilot_model_sha256="f"*64)
    resolve_frozen_configuration(c)
    origin.update(pilot_run=origin["source_run"])
    with pytest.raises(ValueError):
        resolve_frozen_configuration(c)


def test_accepted_trim_probe_records_executed_thrust_without_optimization(tmp_path):
    from neuroflight.training.unified_study import fixed
    zero=[[0.,0.]]*3
    draft={"unified":{}, "position_task":{"stages":[dict(initial_offset_range_m=zero,initial_rpy_offset_range_rad=zero),{},{}]},
           "speed_curriculum":{"stages":[dict(max_speed_m_s=0.),{},{}]}}
    c=freeze_config(algo="ppo",steps=1024,seed=42,checkpoint_interval=256,
                    goal_task_v2=new_v2_task(draft,algo="ppo"))
    class TrimProbe:
        def get_distribution(self,x):
            return SimpleNamespace(mode=lambda:torch.zeros((1,4)))
    with closing(panel_environment(resolve_frozen_configuration(c),c["goal_task_v2"],"A")) as env:
        meta,rows=record_demo(env,TrimProbe(),19,("hover","fixed",0),30)
        fixed(tmp_path/"sample.json",meta)
        assert meta["accepted"] and rows["obs"].shape[1]==23
        np.testing.assert_allclose(rows["thrust_n"],np.tile(env._hover_thrust,(len(rows["step"]),1)))


def test_busy_slot_before_dispatch_keeps_next_hour_eligible(tmp_path,monkeypatch):
    from neuroflight.training.slots import TrainingBusy
    main=runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))["main"]
    monkeypatch.setattr(sys,"argv",["handoff","--dispatch"])
    def busy():
        raise TrainingBusy("held")
    root=tmp_path/"pending"
    runner=SimpleNamespace(other_reviewers=lambda:[])
    main.__globals__.update(modules=lambda:(runner,None),ROOT=root,STATE=root/"status.json",
                            readiness=lambda *_:{"review_complete":True,"active_runs":[]},
                            training_slot=busy,shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=60*2**30)))
    main()
    assert not root.exists()


def test_offline_coverage_plan_and_strict_fit_filter(tmp_path):
    from neuroflight.training.unified_study import coverage_missions, publish_demonstrations
    cases = list(coverage_missions())
    assert len(cases)==len({c["seed"] for c in cases})==81
    assert all(8150000<=c["seed"]<8170000 for c in cases)
    for fold in ("fit","dev"):
        assert {c["mission"][1] for c in cases if c["fold"]==fold}=={"fixed","independent","tangent"}
    rows=[dict(fold="fit",task=t,accepted=True,seed=i,steps=1,initial_yaw_deg=0,events={},mode=m)
          for i,(t,m) in enumerate(zip(("hover","legacy","transfer","yaw","track"),
                                         ("fixed","tangent","fixed","fixed","independent")))]
    rows.append(dict(rows[0],fold="dev",seed=5))
    events=dict.fromkeys(("left","right","up","down","restart"),dict(samples=1))
    rows.append(dict(rows[4],accepted=False,seed=6,events=events))
    def frames(i):
        return {"seed":np.array([i]),"action":np.zeros((1,4)),"raw":np.zeros((1,4))}
    files={"fit":[frames(i) for i in range(5)],"dev":[frames(5)]}
    with pytest.raises(ValueError,match="覆盖不足"):
        publish_demonstrations(tmp_path,rows,files,"no_restart.json")
    rows[4]["events"]=events
    files["fit"].append(frames(6))
    with pytest.raises(ValueError,match="合格航线"):
        publish_demonstrations(tmp_path,rows,files,"bad_fold.json")
    assert not (tmp_path/"fit.npz").exists()
    files["fit"].pop()
    publish_demonstrations(tmp_path,rows,files,"good.json")
    with np.load(tmp_path/"fit.npz") as data:
        assert data["seed"].tolist()==list(range(5))


def test_coverage_continuation_rejects_live_or_other_failed_state(tmp_path,monkeypatch):
    script=runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))
    claim=script["claim_coverage"]
    path=tmp_path/"status.json"
    claim.__globals__.update(ROOT=tmp_path,STATE=path,process_identity=lambda pid:"current")
    state=dict(phase="blocked",prior={"phase":"supplemental_demonstrations"},pid=12,identity="current")
    for changed in ({},{"identity":"prior","prior":{"phase":"pilot-B"}},{"identity":"prior"}):
        event={**state,**changed}
        write_json(path,event)
        with pytest.raises(ValueError):
            claim(None)
        assert json.loads(path.read_bytes())==event and not (tmp_path/"coverage-claim.json").exists()
    monkeypatch.setattr(sys,"argv",["handoff","--resume-coverage"])
    def fail(*args,**kwargs):
        raise AssertionError("ineligible continuation")
    claim.__globals__.update(modules=lambda:(None,None),run=fail,
        readiness=lambda *_:dict(review_complete=True,coordinator_alive=True,handoff=state))
    script["main"]()


def test_stability_response_and_executed_action_contract():
    from neuroflight.training.unified_distillation import (
        action_loss, install_response, local_dynamics, radius, trim_response,
    )
    c,_=settings()
    policy=student(c)
    response,_=trim_response(policy)
    first=policy.mlp_extractor.policy_net[0]
    trim_before=first(policy.trim).detach().clone()
    desired=response*1.03
    projector=install_response(policy,desired)
    torch.testing.assert_close(trim_before,first(policy.trim),atol=1e-6,rtol=1e-5)
    with torch.no_grad():
        update=projector@torch.randn_like(first.weight)*.02
        first.weight.add_(update)
        first.bias.sub_((update@policy.trim.T)[:,0])
    torch.testing.assert_close(trim_response(policy)[0],desired,atol=1e-5,rtol=1e-4)
    assert all(w.requires_grad for w in policy.parameters()) and not policy.optimizer.state
    dyn,dt=local_dynamics(c,.0005)
    assert dt==pytest.approx(.02) and np.isfinite(radius(desired,dyn))
    raw=torch.tensor([[2.,-4.,.2,0.]],requires_grad=True)
    loss=action_loss(raw,torch.tensor([[1.,-1.,.4,0.]]))
    assert loss.item()==pytest.approx(.01)
    loss.backward()
    assert raw.grad[0,0]==raw.grad[0,1]==0 and raw.grad[0,2]<0


def test_closed_loop_screen_rejects_instability_and_missing_groups():
    from neuroflight.training.unified_distillation import screen_passes
    kinds=['hover']*6+['transfer']*3+['track']*3+['legacy']*3
    rows=[dict(seed=i,task=x,completed=True,success=True) for i,x in enumerate(kinds)]
    assert screen_passes(rows)
    assert not screen_passes(rows[:-1])
    assert not screen_passes([*rows[:-1],rows[-2]])
    assert not screen_passes([dict(r,completed=False) for r in rows])
    assert not screen_passes([dict(r,success=r['task']!='hover') for r in rows])
    assert not screen_passes([dict(r,success=r['task']!='track') for r in rows])


def test_repair_only_allows_distinct_student_of_same_teacher():
    test=runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))["is_revised_pilot"]
    c,_=settings()
    a=c["unified_transfer"]
    prior=dict(run="previous",origin=a)
    b=dict(a,protocol_sha256="7"*64,actor_sha256="8"*64)
    assert test("previous",a,"pilot","B",b,prior)
    for same in ("protocol_sha256","actor_sha256"):
        assert not test("previous",a,"pilot","B",{**b,same:a[same]},prior)
    assert not test("previous",a,"formal","B",b,prior)
    assert not test("other",a,"pilot","B",b,prior)
    assert not test("previous",a,"pilot","B",dict(b,source_model_sha256="6"*64),prior)


def test_repair_honors_busy_and_completed_guard(tmp_path):
    helper=runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))["repair"]
    helper.__globals__.update(ORIGINAL=tmp_path,REPAIR=tmp_path/"new")
    flags=dict(review_complete=True,active_runs=[],coordinator_alive=False,free_gib=64)
    helper(None,None,dict(flags,active_runs=["busy"]))
    helper(None,None,dict(flags,coordinator_alive=True))
    assert not (tmp_path/"handoff.lock").exists()
    (tmp_path/"new").mkdir()
    write_json(tmp_path/"new"/"status.json",{"phase":"blocked"})
    helper(None,None,flags)
    assert json.loads((tmp_path/"new"/"status.json").read_bytes())=={"phase":"blocked"}


def test_update_pair_changes_only_learning_rate_and_has_new_identity():
    script=runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))
    spec=json.loads((PROJECT/"configs/unified-update-v3.json").read_text())
    legacy=json.loads((PROJECT/"configs/trajectory-aligned.json").read_text())
    old=freeze_config(algo="ppo",steps=32768,seed=42,goal_task_v2=new_v2_task(legacy,algo="ppo"))
    original=script["configuration"](old,32768)
    variant=script["configuration"](old,32768,update=spec)
    assert variant==dict(original,algorithm_overrides={"learning_rate":spec["learning_rate"]},
                         hyperparameters=dict(original["hyperparameters"],learning_rate=spec["learning_rate"]))
    assert script["configuration"](old,PLAN["formal_steps"],update=spec)["hyperparameters"]==variant["hyperparameters"]
    with pytest.raises(ValueError):
        script["configuration"](old,32768,update=dict(spec,learning_rate=spec["prior_learning_rate"]))
    check=script["allowed_previous"]
    check.__globals__["PLAN"]=dict(PLAN,update=spec)
    for arm in "ABC":
        origin=dict(settings()[0]["unified_transfer"],arm=arm)
        revised=dict(origin,protocol_sha256="5"*64)
        assert check("known",origin,revised,{"known":origin})
        assert not check("other",origin,revised,{"known":origin})
        assert not check("known",origin,origin,{"known":origin})
        assert not check("known",origin,dict(revised,phase="formal"),{"known":origin})
        assert not check("known",origin,dict(revised,review_sha256="7"*64),{"known":origin})


def test_update_cannot_redispatch_or_interrupt_prior_job(tmp_path):
    run=runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))["update_trial"]
    run.__globals__.update(UPDATE=tmp_path/"update",ORIGINAL=tmp_path)
    flags=dict(review_complete=True,active_runs=[],coordinator_alive=False,repair_alive=False,free_gib=55)
    for change in [dict(active_runs=["busy"]),dict(repair_alive=True),dict(update={"phase":"blocked"}),
                   dict(coordinator_alive=True),dict(review_complete=False)]:
        run(None,None,{**flags,**change})
    assert not (tmp_path/"handoff.lock").exists()
    (tmp_path/"update").mkdir()
    run(None,None,flags)
    assert not list((tmp_path/"update").iterdir())


def test_response_initialization_is_reproducible_actor_only():
    from neuroflight.training.unified_distillation import local_dynamics, trim_response, radius
    from neuroflight.training.unified_initial import weights
    from neuroflight.training.unified_response import initialize_response
    config, raw = settings()
    dynamics, _ = local_dynamics(config, 0.0005)
    prior = json.loads((PROJECT/"configs/unified-response-v4.json").read_text())["initialization"]
    p = student(config)
    untouched = {n: t.detach().clone() for n, t in p.named_parameters() if n not in weights(p)}
    initialize_response(p, dynamics, prior, 42)
    other = student(config)
    initialize_response(other, dynamics, prior, 42)
    assert raw != pack(p) == pack(other)
    assert not p.optimizer.state and not hasattr(p, "hold_actor")
    assert all(t.requires_grad and torch.isfinite(t).all() for t in weights(p).values())
    assert all(torch.equal(t, untouched[n]) for n, t in p.named_parameters() if n in untouched)
    assert radius(trim_response(p)[0], dynamics) < 1
    with pytest.raises(ValueError, match="旋翼方向"):
        initialize_response(p, (dynamics[0], torch.zeros_like(dynamics[1])), prior, 42)


def test_response_trial_does_not_duplicate_or_preempt(tmp_path):
    trial = runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))["response_trial"]
    dest = tmp_path/"trial"
    trial.__globals__.update(ORIGINAL=tmp_path, RESPONSE=dest)
    flags = dict(review_complete=True, active_runs=[], coordinator_alive=False,
                 update_alive=False, repair_alive=False, free_gib=70)
    for entry in (dict(active_runs=["busy"]), dict(update_alive=True),
                  dict(response={"phase":"blocked"}), dict(review_complete=False)):
        trial(None, None, flags | entry)
        assert not dest.exists()
    dest.mkdir()
    trial(None, None, flags)
    assert not list(dest.iterdir())


@pytest.mark.parametrize("status,alive", [("stopped",False),("running",True),("running",False)])
def test_formal_receipt_is_not_a_live_worker(tmp_path,monkeypatch,status,alive):
    from contextlib import closing
    import sqlite3
    script = runpy.run_path(str(PROJECT/"scripts/unified-handoff.py"))
    check = script["formal_status"]
    check.__globals__["process_identity"] = lambda pid: "worker" if alive else None
    origin = {"phase":"formal", "source_run":script["SOURCE"]}
    cfg = {"steps":256000000, "unified_transfer":origin}
    write_json(tmp_path/"formal-B.json",dict(run="formal-run",origin=origin,
                                             config_sha256=script["config_sha256"](cfg)))
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table runs (id,config,status,step,pid,process_identity)")
        assert check(db,[tmp_path])["status"]=="registry_missing"
        db.execute("insert into runs values(?,?,?,?,?,?)",
                   ("formal-run",json.dumps(cfg),status,4096,42,"worker"))
        live = check(db,[tmp_path])
    assert live["worker_alive"] is alive and live["status"] == status and live["step"] == 4096
    main = script["main"]
    monkeypatch.setattr(sys,"argv",["handoff","--response-trial"])
    main.__globals__.update(modules=lambda:(None,None), readiness=lambda *_:{"formal":live},
                            REPAIR=tmp_path, UPDATE=tmp_path, RESPONSE=tmp_path,
                            response_trial=lambda *_:pytest.fail("duplicate trial"))
    main()
