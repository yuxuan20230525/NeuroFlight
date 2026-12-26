"""Joint 3-D path and heading acceptance, including legacy trajectory snapshots."""
import json
from math import radians
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuroflight.envs.goal_v2 import wrap_to_pi
from neuroflight.envs.motion import RandomRoute
from neuroflight.envs.trajectory import TrackingEpisode, freeze_trajectory
from neuroflight.training.managed_config import (
    fork_weights_compatible, freeze_config, freeze_fork_config, new_v2_task, resolve_frozen_configuration,
)
from neuroflight.training.precision_review import panel_environment


def plan(name="trajectory-strict"):
    return json.loads((Path(__file__).resolve().parents[1]/"configs"/f"{name}.json").read_text())


def config(name="trajectory-strict"):
    return freeze_config(algo="ppo", seed=42, steps=2048, goal_task_v2=new_v2_task(plan(name), algo="ppo"))


def episode():
    t = freeze_trajectory(plan()["trajectory"],7500,1.,.02)
    r = RandomRoute(dict(course_stage="C",target_position_m=(0.,0.,1.),target_yaw_rad=0.,
                         sample_seeds=dict(target_position=8,target_yaw=17)),t,.02)
    # Short fixture, 100 moving steps with one scheduled checkpoint at the end.
    r.duration = r.spec["segment_steps"] = 100
    r.end = r.settle+r.duration
    return TrackingEpisode(r,t)


def record(ep, index, error, yaw_deg):
    k=ep.route.settle+index
    ep.set_reference(k)
    x,y,z=ep.position
    state=SimpleNamespace(position_world=(x,y,z+error),linear_velocity_world=ep.velocity)
    ep.record(k,state,np.zeros(4),error,radians(yaw_deg))


@pytest.mark.parametrize("key",["rmse_m","p95_m","peak_m","waypoint_m","yaw_rmse_deg","yaw_peak_deg"])
def test_each_gate_can_veto_a_good_hover(key):
    ep=episode()
    record(ep,0,1.,90.)
    for i in range(1,101):
        err=yaw=0.
        if key=="rmse_m":err=.051
        if key=="p95_m" and i<=6:err=.11
        if key=="peak_m" and i==11:err=.201
        if key=="waypoint_m" and i==100:err=.101
        if key=="yaw_rmse_deg":yaw=3.1
        if key=="yaw_peak_deg" and i==25:yaw=-10.1
        record(ep,i,err,yaw)
    record(ep,101,2.,120.)
    result=ep.metrics(True,True)
    assert result["tracking_steps"]==100
    assert [k for k,v in result["tracking_gate_results"].items() if not v]==[key]
    assert result["hover_success"] and not result["task_success"] and not result["tracking_precision_success"]


def test_inclusive_limits_shortest_angle_and_incomplete_flight():
    ep=episode()
    none=ep.metrics(False,False)
    assert none["tracking_gate_results"] is None and none["tracking_yaw_peak_rad"] is None
    assert not none["tracking_precision_success"] and not none["task_success"]
    for i in range(1,101):
        record(ep,i,.05,3.)
    assert ep.metrics(True,True)["task_success"]
    assert not ep.metrics(False,True)["task_success"]
    assert not ep.metrics(True,False)["task_success"]
    ep=episode()
    for i in range(1,101):
        record(ep,i,.20 if i==1 else .10 if i>94 else 0.,
               -10 if i==1 else np.degrees(wrap_to_pi(radians(179)-radians(-179))))
    passes=ep.metrics(True,True)
    assert passes["task_success"] and passes["tracking_p95_m"]==pytest.approx(.1)
    assert passes["tracking_waypoint_peak_m"]==pytest.approx(.1)
    assert passes["tracking_yaw_peak_rad"]==pytest.approx(radians(10))


@pytest.mark.parametrize("key,value",[("p95_m",None),("yaw_peak_deg",181),("yaw_rmse_deg",11),
                                      ("yaw_rmse_deg",True),("yaw_peak_deg",float("nan")),
                                      ("p95_m",.21),("p95_m",0),("waypoint_m",None)])
def test_no_partial_or_invalid_strict_thresholds(key,value):
    t=plan()["trajectory"]
    if value is None:del t[key]
    else:t[key]=value
    with pytest.raises(ValueError):freeze_trajectory(t,7500,1.,.02)


def test_versioned_gates_survive_fork_restore_and_keep_old_rules():
    old=config("trajectory-weave")
    new=freeze_fork_config(old,steps=2048,seed=42,changes={"goal_task_v2":plan()})
    assert old["contract"]["success_criteria_version"]=="route-and-hold-v2"
    assert new["contract"]["success_criteria_version"]=="route-and-hold-v3"
    assert new["reward_scoring"]["version"]=="trajectory-rate-v3"
    assert "航向 RMSE" in new["reward_scoring"]["formulas"]["settlement"]
    assert fork_weights_compatible(old,new)
    assert "yaw_peak_deg" not in old["goal_task_v2"]["trajectory"]
    for c in (old,new):
        with panel_environment(resolve_frozen_configuration(c),c["goal_task_v2"],"C") as env:
            env.reset(seed=5)
            ep=env.tracking
            ep.route.duration=100
            ep.route.end=ep.route.settle+100
            ep.remaining={ep.route.end}
            ep.markers=1
            for i in range(1,101):record(ep,i,.025,45.)
            assert ep.metrics(True,True)["task_success"] == (c is old)


def test_tracking_rewards_phase_timing_sign_and_ceiling():
    ep=episode()
    assert ep.score_step(0,0.,0.)=={}
    ep.set_reference(101)
    perfect=ep.score_step(101,0.,0.)
    assert perfect["tracking_joint"]==.05 and sum(perfect.values())==.05
    assert ep.score_step(101,.025,0.)["tracking_joint"]==pytest.approx(.0375)
    assert ep.score_step(101,.05,0.)["tracking_joint"]==0
    assert ep.score_step(101,0.,radians(3))["tracking_joint"]==0
    assert ep.score_step(101,.1,0.)["tracking_tail"]==0
    assert ep.score_step(101,.2,0.)["tracking_tail"]==pytest.approx(-.06)
    assert ep.score_step(101,.2,radians(10))["tracking_position_peak"]==0
    assert ep.score_step(101,.201,radians(-10.01))["tracking_yaw_peak"]==-.15
    assert ep.score_step(101,.201,0.)["tracking_position_peak"]==-.2
    ep.set_reference(200)
    assert ep.score_step(200,0.,0.)["tracking_waypoint"]==.5
    assert ep.score_step(200,.10,0.)["tracking_waypoint"]==0
    assert ep.score_step(200,.11,0.)["tracking_waypoint"]<0
    record(ep,100,0.,0.)
    assert ep.score_step(200,0.,0.)["tracking_waypoint"]==0
    ep.set_reference(201)
    assert ep.score_step(201,0.,0.)=={}
    c=config()
    l=c["reward_scoring"]["limits"]
    assert l["base_step_max"]==1.55
    assert l["base_episode_max"]==7500+6600*.05+11*.5
    assert l["episode_return_upper_bound"]==l["base_episode_max"]+5+10


def test_linked_thresholds_and_custom_reward_schedule():
    from neuroflight.envs.goal_v2_scoring import score_summary
    t=plan()["trajectory"]
    t.update(rmse_m=.04,yaw_rmse_deg=2.5)
    t["tracking_rewards"].update(joint=.03,waypoint=.2)
    frozen=freeze_trajectory(t,7500,1.,.02)
    assert frozen["motion"]["position_scale_m"]==.04
    assert frozen["motion"]["yaw_scale_deg"]==2.5
    c=config()
    summary=score_summary({**c["goal_task_v2"],"trajectory":frozen},.02)
    assert summary["limits"]["episode_return_upper_bound"]==pytest.approx(7515+6600*.03+11*.2)
    for v in [-1,1.1,True,float("nan")]:
        t["tracking_rewards"]["joint"]=v
        with pytest.raises(ValueError):freeze_trajectory(t,7500,1.,.02)
    del t["tracking_rewards"]["joint"]
    with pytest.raises(ValueError):freeze_trajectory(t,7500,1.,.02)


@pytest.mark.parametrize("profile", ["trajectory-strict", "trajectory-aligned"])
def test_real_direct_reward_additivity_and_early_failure(profile):
    c=config(profile)
    with panel_environment(resolve_frozen_configuration(c),c["goal_task_v2"],"A") as env:
        env.reset(seed=586002)
        total=0.
        for index in range(1,500):
            _,reward,dead,done,info=env.step(np.zeros(4) if index<130 else -np.ones(4))
            parts=info["reward_components"]
            assert sum(parts.values())==pytest.approx(reward,abs=1e-10)
            total+=reward
            if index<=100 or dead:
                assert all(v==0 for k,v in parts.items() if k.startswith("tracking_"))
            if dead or done:
                assert dead and not done and index>130
                ep=info["episode_metrics"]
                assert not ep["task_success"] and ep["tracking_gate_results"] is None
                assert ep["early_arrival_bonus"]==ep["sustained_hover_bonus"]==0
                assert sum(ep["reward_components"].values())==pytest.approx(total)
                assert ep["base_return"]==pytest.approx(total)
                break
        else:pytest.fail("expected early termination")


def test_preview_uses_stationary_step_ceiling_for_stationary_example():
    from neuroflight.envs.goal_v2_scoring import draft_score_summary
    task = config()["goal_task_v2"]
    summary = draft_score_summary(
        scoring=task["scoring"], yaw_weight=task["yaw_weight"], max_episode_steps=task["max_episode_steps"],
        control_dt_s=.02, precision_position_m=task["success"]["position_m"], precision=task["precision"],
        trajectory=task["trajectory"], hold_s=task["success"]["hold_s"], example_position_error_m=0.,
    )
    assert summary["position_error_example"]["loss_from_full_score"] == 0.
    assert summary["limits"]["base_step_max"] == 1.55


def test_final_review_checks_mode_coverage_and_floor_on_both_panels():
    from neuroflight.training.review_selection import summarize_modes, panel_passes
    task = config()["goal_task_v2"]
    motion = task["trajectory"]["motion"]

    def passes(counts, misses):
        rows = [{"yaw_mode": mode, "task_success": i >= failed}
                for mode, count, failed in zip(motion["yaw_modes"], counts, misses, strict=True)
                for i in range(count)]
        stage = {"episodes": len(rows), "successes": sum(row["task_success"] for row in rows),
                 "heading_modes": summarize_modes(rows, motion)}
        return panel_passes({"stages": {"A": stage}}, "A", task)

    assert not passes([40, 40, 20], [3, 3, 4])  # 90% overall
    assert not passes([40, 40, 20], [0, 0, 6])  # 94% overall but only 70% independent
    assert not passes([44, 42, 14], [0, 0, 0])
    assert passes([40, 40, 20], [2, 2, 5])  # 91% overall and 75% independent


def test_v4_dense_costs_track_the_two_rms_gates_without_changing_success():
    from neuroflight.envs.trajectory import tracking_mse_penalties
    old = config()
    new = freeze_fork_config(old, steps=2048, seed=42, changes={"goal_task_v2": plan("trajectory-aligned")})
    assert fork_weights_compatible(old, new)
    assert new["contract"]["reward_version"] == "trajectory-rate-v4"
    assert old["contract"]["reward_version"] == "trajectory-rate-v3"
    assert old["contract"]["success_criteria_version"] == new["contract"]["success_criteria_version"]
    assert new["reward_scoring"]["limits"]["episode_return_upper_bound"] == 7850.5
    assert "tracking_mse" not in old["reward_scoring"]["formulas"]
    for c in (old, new):
        resolve_frozen_configuration(c)
    ep = episode()
    assert "tracking_yaw_mse" not in ep.score_step(101, .05, radians(3.))
    ep.cfg = new["goal_task_v2"]["trajectory"]
    ep.set_reference(101)
    weights = ep.cfg["tracking_rewards"]
    perfect = ep.score_step(101, 0., 0.)
    assert perfect["tracking_position_mse"] == perfect["tracking_yaw_mse"] == 0.
    exact = ep.score_step(101, .05, radians(-3.))
    assert exact["tracking_position_mse"] == -.02
    assert exact["tracking_yaw_mse"] == -.06
    assert ep.score_step(101, .05, radians(6.))["tracking_yaw_mse"] == pytest.approx(-.24)
    assert ep.score_step(101, .5, radians(100.))["tracking_yaw_mse"] == pytest.approx(-.96)
    assert ep.score_step(101, .5, radians(100.))["tracking_position_mse"] == pytest.approx(-.32)
    ep.set_reference(201)
    assert ep.score_step(201, .5, radians(100.)) == {}
    # Given the same errors, extra loss equals N times the normalized squared RMS below the cap.
    samples = [(.03,1.), (.08,-4.), (.01,9.)]
    rows = [tracking_mse_penalties(weights, e/.05, a/3.) for e,a in samples]
    assert sum(r['tracking_yaw_mse'] for r in rows) == pytest.approx(-.06 * (1+16+81)/9)
    assert sum(r['tracking_position_mse'] for r in rows) == pytest.approx(-.02 * (9+64+1)/25)


def test_v4_requires_both_weights_and_follows_edited_thresholds():
    from neuroflight.envs.goal_v2_scoring import draft_score_summary
    task = config('trajectory-aligned')['goal_task_v2']
    t = task["trajectory"]
    t.update(rmse_m=.035, yaw_rmse_deg=2.)
    t["tracking_rewards"].update(position_mse=.04, yaw_mse=.03)
    summary = draft_score_summary(scoring=task["scoring"], yaw_weight=task["yaw_weight"],
            max_episode_steps=7500, control_dt_s=.02, precision_position_m=.01,
            precision=task["precision"], trajectory=t, hold_s=1.)
    assert summary["limits"]["tracking_yaw_mse_cap"] == .48
    assert summary["limits"]["tracking_position_mse_cap"] == .64
    assert "0.035 m" in summary["formulas"]["tracking_mse"]
    assert summary["limits"]["episode_return_upper_bound"] == 7850.5
    for v in (-.1, 1.001, True, float("nan")):
        t["tracking_rewards"]["yaw_mse"] = v
        with pytest.raises(ValueError):
            freeze_trajectory(t,7500,1.,.02)
    del t["tracking_rewards"]["yaw_mse"]
    with pytest.raises(ValueError):
        freeze_trajectory(t,7500,1.,.02)


def test_same_panel_flags_higher_return_with_fewer_successes():
    from neuroflight.training.review_selection import compare_panels, review_rank
    def panel(step, successes, score, tangent):
        return dict(run_id='test', step=step, config_sha256='sample', evaluation_task_sha256='frozen',
                    seeds=list(range(100)), policy='deterministic', simulation='PyBullet DIRECT',
                    stages={'A': dict(episodes=100, yaw_limit_deg=30, successes=successes,
                         completed=100, mean_hold_s=5., mean_steady_m_full=.00001, mean_return=score,
                         heading_modes={'tangent': {'success_rate':tangent}})})
    old = panel(0,73,6801.36,12/39)
    changed = panel(3637248,62,6821.51,1/39)
    diff = compare_panels(old,changed)['A']
    assert diff['return_up_success_down'] and diff['success_delta'] == -11
    assert review_rank(old,'A') > review_rank(changed,'A')
    assert review_rank(old,'A') > review_rank(panel(1,73,7000.,1/39),'A')
    assert compare_panels(old,dict(changed,seeds=[12])) == {}
    assert compare_panels(old,dict(changed,config_sha256='other')) == {}
    assert compare_panels(changed, old) == {}
    assert compare_panels(old, old) == {}
    before = panel(0, 26, 6492.14, 10/13)
    after = panel(561152, 18, 6546.97, 1/13)
    for d, ok, other in ((before, 10, 8), (after, 1, 9)):
        d["seeds"] = list(range(30))
        d["stages"]["A"].update(episodes=30, completed=30, heading_modes={
            "tangent": dict(episodes=13, successes=ok),
            "independent": dict(episodes=9, successes=other),
            "fixed": dict(episodes=8, successes=8),
        })
    result = compare_panels(before, after)["A"]
    assert result["return_up_success_down"] and result["success_delta"] == -8
    assert result["heading_deltas"] == dict(tangent=-9, independent=1, fixed=0)
    after["stages"]["A"]["heading_modes"]["tangent"]["episodes"] = 12
    assert "tangent" not in compare_panels(before, after)["A"]["heading_deltas"]
