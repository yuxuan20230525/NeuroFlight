"""DIRECT-only acceptance tests. No learner update, teacher, or training worker."""
from collections import Counter
from contextlib import closing
import json
from math import pi
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.envs.motion import MODES
from neuroflight.envs.unified_course import MixedCourse, TRACKS, summary
from neuroflight.envs.unified_reward import costs
from neuroflight.envs.unified_route import UnifiedTracking
from neuroflight.training.checkpoints import publish_checkpoint, restore_latest
from neuroflight.training.managed import _model
from neuroflight.training.managed_config import (freeze_config, fork_weights_compatible, new_v2_task,
                                                resolve_frozen_configuration)
from neuroflight.training.precision_review import panel_environment


def config(**updates):
    task = {"unified": {}, **updates}
    return freeze_config(algo="ppo", seed=42, steps=2048, goal_task_v2=new_v2_task(task, algo="ppo"))


def environment(c, stage="A"):
    return panel_environment(resolve_frozen_configuration(c), c["goal_task_v2"],stage)


@pytest.mark.parametrize("ref", [(0.,0.),(.5,0.),(0.,-.4)])
def test_zero_reference_control_and_likelihood(ref):
    c = config()
    assert c["policy"]=="UnifiedPolicy" and c["net_arch"]==[64,32]
    assert c["contract"]["observation_dimensions"]==23
    with closing(environment(c)) as env:
        obs, _ = env.reset(seed=7)
        x = torch.tensor(obs).unsqueeze(0)
        assert x[0,:3].norm()>0 and x[0,19:].count_nonzero()==0
        x[0,19],x[0,22] = ref
        policy = _model(c, env,42).policy
        assert not hasattr(policy,"hold_actor") and not hasattr(policy,"hold_head")
        opt_ids = {id(p) for group in policy.optimizer.param_groups for p in group["params"]}
        assert all(p.requires_grad and id(p) in opt_ids for p in policy.parameters())
        a, _, logp = policy(x)
        torch.testing.assert_close(logp, policy.evaluate_actions(x,a)[1])
        mean = policy.get_distribution(x).mode()
        actor = policy.export_actor()
        assert not any("value" in name or "critic" in name for name,_ in actor.named_parameters())
        torch.testing.assert_close(actor(x),mean.clamp(-1.,1.))
        torch.testing.assert_close(mean,policy(x,deterministic=True)[0])
        for j in range(4):
            grad = torch.autograd.grad(mean[0,j],policy.mlp_extractor.policy_net[0].weight,retain_graph=True)[0]
            assert grad.isfinite().all() and grad.norm()>0.
        # Pure functional sensitivity test. Neither an optimizer nor an in-place update.
        w = actor.head.weight
        delta = torch.autograd.grad(actor(x).sum(),w)[0]
        changed = torch.func.functional_call(actor, {"head.weight": w+.001*delta}, (x,))
        assert ((changed-actor(x)).abs()>1.e-8).all()
        assert not policy.optimizer.state
        for index,value in [(7,torch.nan),(3,4.),(13,-1.),(17,5.)]:
            bad=x.clone()
            bad[0,index]=value
            with pytest.raises(ValueError):
                actor(bad)


def test_no_implicit_legacy_migration_or_control_blend():
    legacy=json.loads((Path(__file__).parents[1]/"configs"/"trajectory-aligned.json").read_text())
    old=freeze_config(algo="ppo",seed=42,steps=2048,goal_task_v2=new_v2_task(legacy,algo="ppo"))
    c=config()
    assert old["policy"]=="PrecisionPolicy"
    assert not fork_weights_compatible(old,c) and not fork_weights_compatible(c,old)
    assert "hold_anchor" not in c["goal_task_v2"]["trajectory"]["motion"]
    for invalid in ({"trajectory":legacy["trajectory"]}, {"yaw_weight":.2},
                    {"unified":{"blend_speed_m_s":1}},{"unified":{"weights":{"yaw":float("inf")}}},
                    {"unified":{"task_min_samples":11}},{"unified":{"version":"unknown"}}):
        with pytest.raises(ValueError):
            config(**invalid)
    with pytest.raises(ValueError):
        new_v2_task({"unified":{}},algo="sac")


@pytest.mark.parametrize("stage",list("ABC"))
def test_distribution_and_restore(stage):
    c=config()
    settings=c["goal_task_v2"]["unified"]
    mix=MixedCourse(settings)
    rng=np.random.default_rng(42)
    modes=[]
    for _ in range(100):
        kind,mode=mix.draw(stage,rng)
        modes.append(mode)
        mix.finish(kind,mode,100)
    assert Counter(mix.tasks)==Counter(settings["mix_percent"][stage])
    report=summary(settings,stage,[True]*100,mix.tasks,modes)
    assert sum(g["episodes"] for g in report["heading_modes"].values())==sum(t in TRACKS for t in mix.tasks)
    assert all(g["passed"] for g in report["heading_modes"].values())
    twin=MixedCourse(settings)
    twin.restore(json.loads(json.dumps(mix.snapshot())),stage,modes)
    assert twin.snapshot()==mix.snapshot()


def fill(env, failures):
    for j in range(100):
        kind,mode=env._mix.draw("A",env.np_random)
        env._mix.finish(kind,mode,100)
        env._mode_window.append(mode)
        env._course_results.append(not failures(j,kind,mode))


def test_promotion_boundaries_and_conditional_denominators():
    c=config()
    with closing(PositionYawEnv(configuration=resolve_frozen_configuration(c),task=c["goal_task_v2"])) as env:
        env.seed_sampler(12)
        # Exactly 90%, with each task at its own floor and three balanced heading groups.
        fill(env, lambda j,k,m: False)
        budget = Counter(hover=3, yaw=2, transfer=2, fixed=1, tangent=1, independent=1)
        for j, (kind, mode) in enumerate(zip(env._mix.tasks, env._mode_window, strict=True)):
            key = mode if kind=="track" else kind
            if budget[key]:
                budget[key] -= 1
                env._course_results[j] = False
        assert sum(env._course_results)==90
        env.reset()
        assert env._mix.level==0
        env._course_results[env._course_results.index(False)]=True
        assert sum(env._course_results)==91
        env.reset()
        assert env._mix.level==1 and not env._course_results and not env._mode_window
        fill(env,lambda j,k,m:False)
        _,info=env.reset()
        assert info["episode_sample"]["course_stage"]=="B" and env._mix.level==0
        assert not env._mix.tasks
    for condition in (lambda j,k,m:k=="yaw" and j<40,lambda j,k,m:m=="tangent" and j<60):
        with closing(environment(c)) as env:
            env.seed_sampler(7)
            fill(env,condition)
            assert sum(env._course_results)>90
            env.reset()
            assert env._mix.level==0


def test_pending_checkpoint_restore_and_early_failure(tmp_path):
    c=config()
    with closing(environment(c)) as env, closing(environment(c)) as resumed:
        original=_model(c,env,45)
        obs,info=env.reset(seed=111)
        for _ in range(240):
            _,_,term,end,final=env.step(-np.ones(4))
            if term: break
        assert term and not end and not final["episode_metrics"]["task_success"]
        assert final["reward_components"]=={"failure":-1.}
        assert env.curriculum_state()["course_results"]==[False]
        obs,info=env.reset()
        saved=json.loads(json.dumps(env.curriculum_state()))
        resumed.restore_curriculum(saved)
        other,info2=resumed.reset()
        np.testing.assert_array_equal(obs,other)
        assert info["episode_sample"]==info2["episode_sample"]
        assert resumed.curriculum_state()==env.curriculum_state()
        assert original.policy.optimizer.state=={}
    with closing(environment(c)) as a, closing(environment(c)) as b:
        m=_model(c,a,5)
        m.get_env().env_method("seed_sampler",22)
        obs,_=a.reset()
        publish_checkpoint(tmp_path,c,m,1,0)
        loaded=_model(c,b,3)
        restored=restore_latest(tmp_path,c,loaded,lambda p,e:pytest.fail(e))
        assert restored["step"]==0
        np.testing.assert_array_equal(b.reset()[0],obs)
        np.testing.assert_allclose(m.predict(obs,deterministic=True)[0],loaded.predict(obs,deterministic=True)[0])
        assert b.curriculum_state()==a.curriculum_state()


@pytest.mark.parametrize("mode",MODES)
def test_spatial_stop_restart_and_order(mode):
    c=config(unified={"pause_probability":1.})
    with closing(environment(c,"C")) as env:
        obs,info=env.reset(seed=35,evaluation_yaw_deg=180,mission=("race",mode,1))
        route=env.tracking.route
        a,b=route.stop
        assert route.at(a)==route.at(b)
        assert np.allclose(route.at(a)[1],0) and np.linalg.norm(route.at(b+20)[1])>0
        assert np.ptp(route.height)>.1
        assert np.diff(route.heading).min()<0<np.diff(route.heading).max()
        if mode=="independent":
            assert route.rates.min()<0<route.rates.max()
        assert len(route.markers())==11
        test=UnifiedTracking(route,env._trajectory,.1)
        for k in range(1,route.end+1):
            test.set_reference(k)
            state=SimpleNamespace(position_world=test.position,linear_velocity_world=test.velocity)
            test.record(k,state,np.zeros(4),0.,0.)
        m=test.metrics(True,True)
        assert m["task_success"] and m["passed_space_gates"]==10
        assert 0<m["effective_speed_m_s"]<=route.speed_limit
        assert {"first_scored","first_1s","first_5s","left","right","up","down","stop","restart"}<=m["segment_metrics"].keys()
        test.crossings.pop()
        assert not test.metrics(True,True)["task_success"]
        assert test.metrics(True,True)["effective_speed_m_s"] is None
        assert env.environment_steps==0 and not env.curriculum_state()["mixed"]["remaining"]
        assert env._mix.level==0


def test_stationary_reward_accounting():
    zero=[[0.,0.]]*3
    c=config(position_task={"stages":[dict(initial_offset_range_m=zero,initial_rpy_offset_range_rad=zero),{},{}]},
             speed_curriculum={"stages":[dict(max_speed_m_s=0.),{},{}]})
    with closing(environment(c)) as env:
        env.reset(seed=42,evaluation_yaw_deg=30,mission=("hover","fixed",0))
        total=0.
        for _ in range(500):
            _,reward,term,trunc,info=env.step(np.zeros(4))
            total+=reward
            assert reward==pytest.approx(sum(info["reward_components"].values()))
        metrics=info["episode_metrics"]
        assert trunc and not term
        assert total==pytest.approx(sum(metrics["reward_components"].values()))
        assert not env.curriculum_state()["course_results"] and env.environment_steps==0
        assert "tracking_gate_results" not in metrics
        assert metrics["task_success"] and metrics["hover_success"]
        assert metrics["reward_components"]["sustained_hover"] > 0


def test_axis_accounting_and_tracking_reference():
    task=config()["goal_task_v2"]
    args=dict(error=(.03,.04,0),heading=0.,velocity_error=0.,yaw_error=0.,rate_residual=0.,
              tilt=.15,action_delta2=0.,max_command=.4,tracking=True)
    loss=costs(task,**args)
    assert loss["along"]+loss["lateral"]==pytest.approx((.30*.03**2+.34*.04**2)/.005)
    assert loss["height"]==loss["tilt"]==loss["velocity"]==loss["rate"]==0.
    stationary = costs(task, **{**args, "tracking": False})
    assert stationary["tilt"] > 0.
    assert stationary == costs(task, **{**args, "heading": 1.3, "tracking": False})
    assert costs(task,**{**args,"velocity_error":.5})["velocity"]>0.
    assert costs(task,**{**args,"yaw_error":pi})["yaw"]>0.


def level_task():
    zero = [[0., 0.]]*3
    return config(position_task={"stages": [dict(initial_offset_range_m=zero, initial_rpy_offset_range_rad=zero), {}, {}]},
                  speed_curriculum={"stages": [dict(max_speed_m_s=0.), {}, {}]})


@pytest.mark.parametrize("kind", ["transfer", "track"])
def test_direct_motion_past_first_scored_action(kind):
    # Deliberately stay at trim for the whole flight. A missed route cannot earn bonuses.
    with closing(environment(level_task())) as env:
        _, info = env.reset(seed=13, evaluation_yaw_deg=30, mission=(kind, "fixed", 0))
        route = env.tracking.route
        total = 0.
        for k in range(1, env.max_episode_steps+1):
            obs, r, term, end, info = env.step(np.zeros(4, dtype=np.float32))
            total += r
            assert not term
            if k == 101:
                assert info["flight_phase"] == "track" and env.tracking.n == 1
                assert info["reward_costs"]["velocity"] > 0
                np.testing.assert_allclose(obs[19:22], route.at(k)[1], atol=1.e-7)
            if k in route.markers():
                assert info["reward_costs"]["waypoint"] > 0
        m = info["episode_metrics"]
        assert end and not m["task_success"] and not m["tracking_precision_success"]
        assert m["segment_metrics"]["first_scored"]["samples"] == 1
        assert m["segment_metrics"]["first_1s"]["samples"] == 50
        assert m["segment_metrics"]["first_5s"]["samples"] == min(route.duration, 250)
        assert not m["early_arrival_bonus"] and not m["sustained_hover_bonus"]
        assert not m["reward_components"]["pace"]
        assert total == pytest.approx(sum(m["reward_components"].values()))
        assert total == pytest.approx(sum(sum(g.values()) for g in m["phase_reward_components"].values()))
        assert not env.curriculum_state()["course_results"]


def test_gym_and_sb3_contract():
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3.common.env_checker import check_env as check_sb3
    with closing(environment(config())) as env:
        check_env(env, skip_render_check=True)
        check_sb3(env)


def test_old_route_benchmark_uses_identical_start_and_reference():
    from neuroflight.envs.trajectory import evaluation_task
    frozen = json.loads((Path(__file__).parents[1]/"configs"/"trajectory-aligned.json").read_text())
    old = freeze_config(algo="ppo", seed=42, steps=2048, goal_task_v2=new_v2_task(frozen, algo="ppo"))
    c = config()
    resolved = resolve_frozen_configuration(c)
    task = c["goal_task_v2"]
    old_task = old["goal_task_v2"]
    comparison = evaluation_task(task, resolved, {"baseline_task": old_task})
    assert comparison == old_task and "unified" in task
    with closing(panel_environment(resolved, comparison, "C")) as env, closing(environment(old, "C")) as old_env:
        o1, i1 = env.reset(seed=581003, evaluation_yaw_deg=180)
        o2, i2 = old_env.reset(seed=581003, evaluation_yaw_deg=180)
        np.testing.assert_array_equal(o1, o2)
        assert i1["episode_sample"] == i2["episode_sample"]
        assert env.tracking.route.at(101) == old_env.tracking.route.at(101)
    for key, bad in (("peak_m", .4), ("settle_steps", 200)):
        altered = {**old_task, "trajectory": {**old_task["trajectory"], key: bad}}
        with pytest.raises(ValueError):
            evaluation_task(task, resolved, {"baseline_task": altered})


def test_evaluation_stratifies_all_missions_and_preserves_individual_floors():
    from neuroflight.envs.unified_course import evaluation_missions
    from neuroflight.training.review_selection import panel_passes
    task = config()["goal_task_v2"]
    settings = task["unified"]
    seeds = list(range(411001, 411101))
    missions = evaluation_missions(settings, "B", seeds)
    assert evaluation_missions(settings, "B", seeds) == missions
    names, modes, levels = zip(*missions)
    assert Counter(names) == settings["mix_percent"]["B"] and set(levels) == {1}
    for n, expected in [(0,True), (5,False)]:
        failures = [i for i,t in enumerate(names) if t=="race"][:n]
        item = summary(settings, "B", [i not in failures for i in range(100)], names, modes)
        item.update(episodes=100, successes=100-n)
        assert panel_passes({"stages":{"B":item}}, "B", task) is expected


def test_real_checkpoint_mixed_review_without_training(tmp_path):
    from neuroflight.training.precision_review import review_course
    c = config()
    with closing(environment(c)) as env:
        model = _model(c, env, 42)
        env.seed_sampler(42)
        env.reset()
        publish_checkpoint(tmp_path, c, model, 1, 0)
    panel = review_course(tmp_path, c, seeds=list(range(30, 40)), stages=("A",))
    item = panel["stages"]["A"]
    assert item["episodes"] == 10 and item["trajectory_count"] == 3
    assert sum(m["episodes"] for m in item["heading_modes"].values()) == 3
    assert len(item["rows"]) == 10
    assert item["speed_level"] == 1 and panel["training_window"] == 0
    assert panel["step"] == 0
    lower = review_course(tmp_path,c,seeds=list(range(30,40)),stages=("A",),diagnostic_level=0)
    assert lower["diagnostic_level"] == 0 and lower["stages"]["A"]["speed_level"] == 0
    for a,b in zip(item["rows"],lower["stages"]["A"]["rows"],strict=True):
        assert a["sample_seeds"] == b["sample_seeds"] and a["task_kind"] == b["task_kind"]
        assert a["speed_level"] == 1 and b["speed_level"] == 0
    with pytest.raises(ValueError,match="速度档"):
        review_course(tmp_path,c,seeds=[30],stages=("A",),diagnostic_level=-1)


def test_workbench_preview_is_same_configuration_as_cli(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from neuroflight.workbench.training_api import router

    app = FastAPI()
    app.state.data_directory_override = tmp_path
    app.include_router(router)
    with TestClient(app) as client:
        response = client.get("/api/training/unified/defaults")
        assert response.status_code == 200, response.text
        defaults = response.json()
        assert config(**defaults["draft"]) == config()
        draft = defaults["draft"]
        draft["unified"]["weights"]["along"] = .42
        for distance in (.04, .21):
            p = client.post("/api/training/unified/preview",
                            json={"goal_task_v2": draft, "example_error_m": distance})
            assert p.status_code == 200, p.text
            c = config(**draft)
            assert p.json()["summary"] == c["reward_scoring"]
            loss = costs(c["goal_task_v2"], error=(distance,0.,0.), heading=0., velocity_error=0.,
                         yaw_error=0., rate_residual=0., tilt=0., action_delta2=0., max_command=0., tracking=True)
            assert p.json()["example"]["along"]["deduction"] == pytest.approx(loss["along"])
        draft["unified"]["mix_percent"]["C"]["hover"] = 0
        assert client.post("/api/training/unified/preview",json={"goal_task_v2": draft}).status_code == 422
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("finished", [99, 100, 200])
def test_restore_next_mission_at_course_boundaries(finished):
    c = config()
    def flight():
        return PositionYawEnv(configuration=resolve_frozen_configuration(c), task=c["goal_task_v2"])
    with closing(flight()) as a, closing(flight()) as b:
        a.seed_sampler(45)
        if finished == 200:
            a._mix.level = 1
        for _ in range(min(100,finished)):
            kind, mode = a._mix.draw("A", a.np_random)
            a._mix.finish(kind, mode, 100)
            a._mode_window.append(mode)
            a._course_results.append(True)
        snapshot = json.loads(json.dumps(a.curriculum_state()))
        b.restore_curriculum(snapshot)
        x, first = a.reset()
        y, other = b.reset()
        np.testing.assert_array_equal(x, y)
        assert first["episode_sample"] == other["episode_sample"]
        assert a.curriculum_state() == b.curriculum_state()
        assert a._mix.level == int(finished == 100)
        assert a._course["yaw"] == ("B" if finished == 200 else "A")
        assert len(a._course_results) == (99 if finished < 100 else 0)
        with closing(flight()) as after:
            after.restore_curriculum(json.loads(json.dumps(a.curriculum_state())))
            assert after.reset()[1]["episode_sample"] == first["episode_sample"]


def test_preview_uses_exported_actor_and_actual_episode_horizon(tmp_path):
    import time
    from neuroflight.training.registry import Registry
    from neuroflight.workbench.policy_preview import trajectory_candidate, GUIDE_POINTS
    from neuroflight.workbench.preview import Preview
    c = config()
    registry = Registry(tmp_path)
    run = "flight-test"
    registry.create(run, c)
    folder = registry.run_path(run)
    folder.mkdir(parents=True)
    with closing(environment(c)) as env:
        model = _model(c, env, 42)
        env.seed_sampler(42)
        env.reset()
        saved = publish_checkpoint(folder, c, model, 1, 0)
    registry.event(run, 1, {"type":"checkpoint", **saved})
    candidate = trajectory_candidate(tmp_path, run)
    with closing(Preview(resolve_frozen_configuration(c), candidate=candidate, stage="C")) as preview:
        preview.start()
        deadline = time.monotonic()+18
        while time.monotonic() < deadline:
            item = preview.latest()
            if item and item["policy"]["decision_step"] > 0:
                break
            time.sleep(.02)
        else:
            pytest.fail("independent DIRECT preview timed out")
        p = item["policy"]
        t = p["tracking"]
        assert len(t["guide_m"]) == GUIDE_POINTS and t["space_gates"] == 10
        with closing(environment(c,"C")) as reference:
            obs, info = reference.reset(seed=p["seed"], evaluation_yaw_deg=180)
            assert t["horizon"] == reference.max_episode_steps < c["goal_task_v2"]["max_episode_steps"]
            assert t["yaw_mode"] == info["yaw_mode"]
            assert t["gate_radius_m"] == reference.tracking.radius
            assert t["gate_planes"] == [
                {"center_m": list(center), "normal": list(normal)}
                for center, normal, _ in reference.tracking.gates
            ]
            assert t["speed_cap_m_s"] == c["goal_task_v2"]["unified"]["speeds_m_s"]["C"][-1]
            for _ in range(p["decision_step"]):
                obs, *_ = reference.step(model.predict(obs, deterministic=True)[0])
            np.testing.assert_allclose(item["position_world"], reference.snapshot().position_world, atol=1e-9)


def test_compact_first_peak_event_window(tmp_path):
    from neuroflight.training.reward_logging import RewardReview, record_reward_logging
    root = record_reward_logging(tmp_path, 1, "review", 0, "a"*64, unified=True)
    review = RewardReview(root, 1)
    review.consume([dict(episode_index=1, decision_step=j, step=j, arrival_event=False,
                         components={}, end_reason=None, first_peak_breach=j==123)
                    for j in range(1,151)])
    sampled = [row for row in review._ready if "first_peak_breach" in row["sample_reasons"]]
    assert [row["decision_step"] for row in sampled] == list(range(119,128))
    assert sampled[4]["event_markers"] == ["first_peak_breach"]


def test_gear_review_cannot_qualify_or_compare_across_levels():
    from neuroflight.training.review_selection import compare_panels, panel_passes
    c = config()["goal_task_v2"]
    group = dict(passed=True, episodes=100, successes=100)
    stage = dict(episodes=100, successes=100, mean_return=1, yaw_limit_deg=90,
                 task_groups={k:group for k in c["unified"]["mix_percent"]["A"]},
                 heading_modes={k:group for k in MODES})
    panel = dict(policy="deterministic", seeds=[1], step=0, stages={"A":stage})
    assert panel_passes(panel,"A",c)
    probe = dict(panel, diagnostic_level=0)
    assert not panel_passes(probe,"A",c)
    assert compare_panels(probe,dict(panel,step=1)) == {}
    assert compare_panels(probe,dict(probe,step=1,diagnostic_level=1)) == {}


def test_gear_diagnostic_keeps_missing_windows_and_rejects_different_routes():
    from neuroflight.training.gear_review import paired_results
    row = dict(seed=1, route_completed=False, completed_horizon=False, task_kind="race",
               yaw_mode="fixed", hover_success=False, task_success=False,
               tracking_gate_results=None, tracking_precision_success=False, tracking_rmse_m=0.)
    result = paired_results([row],[row])
    total = result["current"]["total"]
    assert total["moving"]==1 and total["full_windows"]==0 and total["tracking_rmse_m"] is None
    assert result["current"]["headings"]["tangent"]["episodes"] == 0
    for other in (dict(row,speed_level=1),dict(row,seed=2),dict(row,yaw_mode="independent")):
        with pytest.raises(ValueError,match="配对"):
            paired_results([row],[other])


def test_real_gear_report_cache_and_display_exclude_invalid_checkpoint(tmp_path, monkeypatch):
    from neuroflight.training import gear_review, review_selection
    import runpy
    from neuroflight.training.registry import Registry, latest_gear_review

    c = config()
    root = tmp_path
    registry = Registry(root)
    registry.create("gear-test", c)
    tmp_path = registry.run_path("gear-test")
    tmp_path.mkdir(parents=True)
    (tmp_path/"configuration.json").write_text(json.dumps(c))
    with closing(environment(c)) as env:
        model = _model(c, env, 42)
        env.seed_sampler(42)
        env.reset()
        cp = publish_checkpoint(tmp_path, c, model, 1, 0)
    registry.event("gear-test", 1, {"type": "checkpoint", **cp})
    for module in (gear_review, review_selection):
        monkeypatch.setattr(module, "PANEL_SIZE", 10)
    name = "00000001-000000000000"
    lookup = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/gear-review.py"))["registered_pair"]
    report = gear_review.current_gear(*lookup(root, "gear-test"))
    assert report["current"] == report["zero"]
    assert not report["new_failures"] and not report["recovered"]
    assert report["current"]["total"]["moving"] == 5
    monkeypatch.setattr(gear_review,"review_course",lambda *_a,**_k: pytest.fail("duplicate evaluation"))
    assert gear_review.current_gear(tmp_path,c,name,name)==report
    entry = dict(path="checkpoints/"+name,step=0,error=None)
    summary = latest_gear_review(tmp_path,c,[entry])
    assert registry.detail("gear-test")["gear_review"] == summary
    assert summary["step"]==0 and summary["stage"]=="A" and summary["level"]==0
    assert latest_gear_review(tmp_path,c,[dict(entry,error="bad")]) is None
    assert latest_gear_review(tmp_path,dict(c,seed=1),[entry]) is None
    assert not (tmp_path/"precision-review"/"latest.json").exists()
    path = next((tmp_path/"precision-review"/"gear").glob("*-pair.json"))
    path.write_text("{}")
    assert latest_gear_review(tmp_path,c,[entry]) is None
    assert registry.detail("gear-test")["gear_review"] is None
    with pytest.raises(ValueError,match="已变更"):
        gear_review.current_gear(tmp_path,c,name,name)
