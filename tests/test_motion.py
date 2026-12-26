from contextlib import closing
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.envs.motion import VirtualPosition, rate_error
from neuroflight.training.managed_config import freeze_config,new_v2_task,resolve_frozen_configuration
from neuroflight.training.precision_review import panel_environment
from neuroflight.training.managed import _model
from neuroflight.training.checkpoints import publish_checkpoint,restore_fork_weights,verify_fork_checkpoint


def config(file="trajectory-v2.json", **overrides):
    task = json.loads((Path(__file__).parents[1]/"configs"/file).read_text())
    task["trajectory"]["motion"].update(overrides)
    return freeze_config(algo="ppo", steps=2048, seed=42, goal_task_v2=new_v2_task(task,algo="ppo"))


@pytest.mark.parametrize("mode",["fixed","tangent","independent"])
def test_random_motion_reproducible(mode):
    c = config(yaw_modes=[mode])
    assert c["contract"]["observation_dimensions"] == 23
    for stage in "ABC":
        with closing(panel_environment(resolve_frozen_configuration(c), c["goal_task_v2"],stage)) as e:
            obs,_ = e.reset(seed=950314)
            route = e.tracking.route
            assert obs.shape == (23,) and obs.dtype == np.float32
            assert route.mode == mode and len(route.markers()) == 11
            assert route.yaw_at(0)[1] == route.yaw_at(route.end)[1] == 0
            assert np.allclose(route.at(route.end)[1],0.)
            assert np.max(np.abs(np.array(route.polyline(500))[:,:2])) < 2.95
            assert np.abs(np.diff(route.xy)).sum() == pytest.approx(55, abs=.002)
            assert (np.abs(route.rates).max() > 0) == (mode != "fixed")
            if mode == "tangent":
                np.testing.assert_allclose(np.exp(1j*route.yaw),np.exp(1j*route.heading),atol=1e-8)
            obs2,_ = e.reset(seed=950314)
            np.testing.assert_array_equal(obs,obs2)
            np.testing.assert_array_equal(route.xy,e.tracking.route.xy)
            for _ in range(180):
                obs,r,dead,end,info = e.step(np.zeros(4))
                if dead or end:
                    break
                assert np.isclose(obs[22],info["reference_yaw_rate_rad_s"])
                assert sum(info["reward_components"].values()) == pytest.approx(r)
                assert info["guidance_position_m"] == info["target_position_m"]


def test_rate_and_virtual_stick():
    # A pure world yaw under nonzero roll has components on two body axes.
    a = .22
    assert rate_error((np.sin(a/2),0,0,np.cos(a/2)),(0,np.sin(a),np.cos(a)),1.) < 1.e-12
    sim = VirtualPosition((0,0,1),(0,0,0),0.)
    for _ in range(30):
        p,v,y,w = sim.advance([1,0,.5,.5],np.pi/2,.02)
    assert abs(p[0]) < 1e-8 and p[1]>0 and p[2]>1 and w>0
    for _ in range(40):
        last = sim.advance([0]*4,y,.02)
    assert last[1] == (0,0,0) and last[2] == y
    assert sim.advance([0]*4,y,.02)==last
    with pytest.raises(ValueError):
        sim.advance([0,0,np.nan,0],y,.02)


def test_mode_window_and_restore():
    c = config()
    def env():
        return PositionYawEnv(configuration=resolve_frozen_configuration(c),task=c["goal_task_v2"])
    with closing(env()) as e, closing(env()) as resumed:
        e.seed_sampler(12)
        e._course_results.extend([False]*10+[True]*90)
        e._mode_window.extend(["fixed"]*100)
        assert e._unified_stage_at_reset()==1
        e._course_results.append(True)
        assert e._unified_stage_at_reset()==1
        e._mode_window.extend(["fixed","tangent","independent"]*33+["fixed"])
        state=e.curriculum_state()
        resumed.restore_curriculum(state)
        for instance in (e,resumed):
            first,info = instance.reset()
            assert info["episode_sample"]["course_stage"]=="B"
            assert not instance.curriculum_state()["mode_window"]
        assert resumed.curriculum_state()==e.curriculum_state()
        with closing(env()) as other:
            other.restore_curriculum(e.curriculum_state())
            np.testing.assert_array_equal(other.reset()[0],first)
            assert other.tracking.route.mode==e.tracking.route.mode


@pytest.mark.parametrize("m", [dict(yaw_modes=[]),dict(yaw_modes=["unknown"]),dict(hold_anchor=1),
                                dict(position_scale_m=0),dict(max_speed_m_s=.1)])
def test_motion_validation(m):
    with pytest.raises(ValueError):
        config(**m)


def test_migration_and_anchor(tmp_path):
    child=config()
    parent=freeze_config(algo="ppo", steps=2048, seed=42,
                         goal_task_v2=new_v2_task({"trajectory":{}},algo="ppo"))
    def env(c):
        return PositionYawEnv(configuration=resolve_frozen_configuration(c),task=c["goal_task_v2"])
    with closing(env(parent)) as old,closing(env(child)) as new:
        src=_model(parent,old,17)
        dst=_model(child,new,42)
        src.get_env().env_method("seed_sampler",765)
        cp=publish_checkpoint(tmp_path,parent,src,1,0)
        key=cp["checkpoint_id"]
        verified=verify_fork_checkpoint(tmp_path,parent,key)
        initial=dst.policy.value_net.weight.detach().clone()
        restore_fork_weights(tmp_path,parent,key,dst,model_sha256=verified["model_sha256"])
        assert torch.equal(dst.policy.value_net.weight,initial) and not dst.policy.optimizer.state
        x,_=new.reset(seed=12)
        x[19:23]=0
        ys=src.predict(x[:22],deterministic=True)[0]
        with torch.no_grad():
            dst.policy.action_net.weight.add_(.5)
        np.testing.assert_allclose(dst.predict(x,deterministic=True)[0],ys,atol=1.e-6)
        assert all(not p.requires_grad for p in dst.policy.hold_actor.parameters())


def test_motion_and_hover_costs_temporal_budget():
    from neuroflight.envs.goal_v2_scoring import terminal_bonuses
    c=config()
    with closing(panel_environment(resolve_frozen_configuration(c),c["goal_task_v2"],"A")) as e:
        e.reset(seed=21)
        state=e.snapshot()
        e.tracking.phase='track'
        moving=e._precision_costs(state,.08,1.,0.)
        assert moving["precision_position"]==pytest.approx(.09)
        e.tracking.phase='hold'
        assert e._precision_costs(state,.03,1.,0.)["precision_position"]==pytest.approx(.09)
        # Full credit starts exactly when the eligible hold interval begins.
        phase=e.max_episode_steps-e.tracking.route.end
        assert terminal_bonuses(e.v2_task['scoring'],first_start=0,tail_steps=phase,horizon=phase)==(5.,10.)


def test_frozen_trajectory_defaults_and_fork_match():
    from neuroflight.workbench.training_api import trajectory_defaults
    plan=trajectory_defaults(motion=True)
    cfg=config("trajectory-aligned.json")
    assert plan["max_episode_steps"]==cfg["goal_task_v2"]["max_episode_steps"]
    plan["trajectory"]["motion"]["hold_anchor"]=True
    assert plan["trajectory"]==cfg["goal_task_v2"]["trajectory"]


@pytest.mark.parametrize("stage", "ABC")
def test_weave_spatial_reference_and_repeatability(stage):
    c = config("trajectory-weave.json")
    t = c["goal_task_v2"]
    with closing(panel_environment(resolve_frozen_configuration(c), t, stage)) as env:
        for seed in (586001, 586002, 586007):
            obs, info = env.reset(seed=seed)
            r = env.tracking.route
            assert r.spec["shape"] == "weave-v1" and obs.shape == (23,)
            assert not t["trajectory"]["guidance"]["enabled"]
            assert r.at(0)[0] == tuple(info["target_position_m"])
            assert r.at(r.end+400) == r.at(r.end)
            assert np.allclose([r.at(0)[1], r.at(r.end)[1]], 0.)
            points = np.asarray(r.polyline(r.duration+1))
            velocity = np.column_stack((r.velocity.real, r.velocity.imag, r.vz))
            dt = env.control_dt_s
            m = t["trajectory"]["motion"]
            assert np.linalg.norm(np.diff(points,axis=0),axis=1).sum() == pytest.approx(55,abs=.002)
            assert np.max(np.abs(points[:,:2])) < 2.95
            assert points[:,2].min() > .4 and points[:,2].max() < 3
            assert np.ptp(points[:,2]) > 1.7*r.spec["height_amplitude_m"]
            assert r.vz.min() < 0 < r.vz.max()
            np.testing.assert_allclose(np.gradient(points,dt,axis=0),velocity,atol=1.5e-4)
            for key in ("max_speed_m_s","max_acceleration_m_s2","max_jerk_m_s3"):
                assert np.linalg.norm(velocity,axis=1).max() <= m[key]
                velocity = np.diff(velocity,axis=0)/dt
            assert np.abs(r.rates).max() <= m["max_yaw_rate_rad_s"]
            turns = np.diff(r.heading)
            assert np.count_nonzero(np.diff(np.signbit(turns[np.abs(turns)>1e-5]))) >= 5
            assert min(turns[turns>0].sum(), -turns[turns<0].sum()) >= .32*abs(turns).sum()
            env.reset(seed=seed)
            np.testing.assert_array_equal(points,env.tracking.route.polyline(r.duration+1))
            env._decision = r.settle+400
            env._update_reference()
            state = env.snapshot()
            obs = env._observation(state)
            assert obs[2] == pytest.approx(points[400,2]-state.position_world[2],abs=1e-6)
            assert obs[21] == pytest.approx(r.vz[400]) and obs[21] != 0
            assert env._velocity_cost(state) == pytest.approx(t["trajectory"]["velocity_weight"] *
                np.linalg.norm(np.subtract(state.linear_velocity_world, r.at(env._decision)[1]))**2)


def test_weave_fork_legacy_and_preview_contract():
    from neuroflight.envs.trajectory import evaluation_task
    from neuroflight.training.managed_config import freeze_fork_config, fork_weights_compatible
    parent=config()
    resolved=resolve_frozen_configuration(parent)
    with closing(panel_environment(resolved,parent["goal_task_v2"],"C")) as env:
        env.reset(seed=586001)
        assert np.ptp(np.asarray(env.tracking.route.polyline())[:,2]) == 0
    settings=json.loads((Path(__file__).parents[1]/"configs/trajectory-weave.json").read_text())
    child=freeze_fork_config(parent,steps=256,seed=42,changes={"goal_task_v2":settings})
    assert fork_weights_compatible(parent,child)
    assert evaluation_task(parent["goal_task_v2"],resolved,settings)==child["goal_task_v2"]
    assert parent["goal_task_v2"]["trajectory"]["stages"][2]["shape"]=="random"
    leg=settings["trajectory"]["stages"][2]
    for invalid in (True, -1, float("nan"), .79):
        leg["height_amplitude_m"]=invalid
        with pytest.raises(ValueError):
            evaluation_task(parent["goal_task_v2"],resolved,settings)
    leg.update(shape="line")
    with pytest.raises(ValueError,match="刷新工作站"):
        evaluation_task(parent["goal_task_v2"],resolved,settings)
