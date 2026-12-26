from contextlib import closing
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.envs.trajectory import Route, TrackingEpisode, freeze_trajectory
from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration
from neuroflight.training.managed import _model
from neuroflight.training.checkpoints import publish_checkpoint, restore_fork_weights, verify_fork_checkpoint
from neuroflight.training.precision_review import panel_environment


def config(task):
    return freeze_config(algo="ppo", steps=2048, seed=42, goal_task_v2=new_v2_task(task, algo="ppo"))


@pytest.mark.parametrize("shape", ["line", "circle", "eight"])
def test_smooth_velocity_and_continuous_reversals(shape):
    spec = dict(span_m=2., shape=shape, segment_steps=200, repeats=2)
    route = Route((.1, .2, 1.), .17, spec, 10, .02)
    np.testing.assert_allclose(route.at(0), route.at(route.end), atol=1e-13)
    if shape == "line":
        assert np.linalg.norm(route.at(210)[1]) == 0
    for k in range(11,410,7):
        finite = np.subtract(route.at(k+.001)[0], route.at(k-.001)[0])/.00004
        np.testing.assert_allclose(route.at(k)[1], finite, atol=1e-8)
    for flying in (False, True):
        rec = TrackingEpisode(route, {"rmse_m": 10, "peak_m":10, "waypoint_m": 5})
        for k in range(1,route.end+1):
            rec.set_reference(k)
            state = SimpleNamespace(position_world=rec.position if flying else route.origin,
                                    linear_velocity_world=rec.velocity)
            rec.record(k, state, [0]*4, np.linalg.norm(np.subtract(state.position_world, rec.position)))
        metrics = rec.metrics(True, True)
        assert bool(metrics["task_success"]) is flying
        assert metrics["hover_success"] and not rec.metrics(False, False)["task_success"]
        assert not rec.metrics(True, False)["task_success"]


@pytest.mark.parametrize("bad", [
    {"settle_steps":True}, {"stages":[{}]}, {"stages":[{}, {}, {"segment_steps":1499}]},
    {"peak_m":.01}, {"stages":[{"shape":"demo"}, {}, {}]}, {"rmse_m":float("nan")},
    {"variant":"unknown"}, {"extra":1},
])
def test_reject_invalid_routes(bad):
    with pytest.raises(ValueError):
        freeze_trajectory(bad, 1500, 1., .02)


def test_position_contract_and_trajectory_reset():
    c = config({"trajectory":{}})
    cfg = resolve_frozen_configuration(c)
    with closing(panel_environment(cfg, c["goal_task_v2"], "C")) as env:
        obs, info = env.reset(seed=77)
        assert obs.shape == (22,) and obs.dtype == np.float32 and env.observation_space.contains(obs)
        np.testing.assert_array_equal(obs[-3:], 0)
        np.testing.assert_allclose(obs[:3], np.subtract(info["target_position_m"],env.snapshot().position_world), atol=1e-7)
        assert env.control_dt_s == .02
        state = deepcopy(env.curriculum_state())
        assert state["pending_episode"]
        assert env.tracking.telemetry()["tracking_rmse_m"] is None
        with pytest.raises(ValueError):
            env.step(np.ones(4)*2)
        assert env.tracking.n == env.environment_steps == 0
        with closing(panel_environment(cfg, c["goal_task_v2"], "C")) as other:
            other.restore_curriculum(state)
            copy, second = other.reset()
            np.testing.assert_array_equal(obs,copy)
            assert info["episode_sample"] == second["episode_sample"]
        for seed in range(50):
            env.reset(seed=seed,evaluation_yaw_deg=180)
            assert max(abs(p) for pt in env.tracking.route.polyline() for p in pt) <= 3
        assert not env.curriculum_state()["course_results"]


def test_failed_route_no_credit_and_moving_reward():
    task = {"trajectory":{"settle_steps":0,"velocity_weight":.37,
            "stages":[{"segment_steps":100,"repeats":2}]*3}, "max_episode_steps":300}
    c = config(task)
    with closing(PositionYawEnv(configuration=resolve_frozen_configuration(c),task=c["goal_task_v2"])) as env:
        obs,_ = env.reset(seed=24)
        for k in range(1,301):
            obs,r,terminated,truncated,info = env.step(np.zeros(4))
            assert r == pytest.approx(sum(info["reward_components"].values()))
            assert env.snapshot().step <= 5*k
            np.testing.assert_allclose(obs[:3], np.subtract(info["target_position_m"],info["position_world"]), atol=1e-7)
            np.testing.assert_allclose(obs[19:],info["reference_velocity_world_m_s"],atol=1e-7)
            if k <= 200 and not terminated:
                assert not env.continuous_hold_s and not info["arrival_event"]
                dv=np.subtract(info["linear_velocity_world"],obs[19:])
                assert info["reward_costs"]["linear_velocity"] == pytest.approx(.37*dv.dot(dv))
            if terminated or truncated:
                break
        metrics = info["episode_metrics"]
        assert not metrics["task_success"] and not metrics["route_completed"]
        assert env.curriculum_state()["course_results"] == [False]
        assert metrics["early_arrival_bonus"] == metrics["sustained_hover_bonus"] == 0


def test_19_to_22_weight_transfer_is_explicit_and_preserves_actions(tmp_path):
    a,b = config({}),config({"trajectory":{}})
    cfg=resolve_frozen_configuration(a)
    with closing(PositionYawEnv(configuration=cfg,task=a["goal_task_v2"])) as old, closing(
            PositionYawEnv(configuration=cfg,task=b["goal_task_v2"])) as new:
        first, second = _model(a,old,42), _model(b,new,44)
        old.seed_sampler(123)
        baseline=publish_checkpoint(tmp_path,a,first,1,0)
        restore_fork_weights(tmp_path,a,baseline["checkpoint_id"],second,model_sha256=verify_fork_checkpoint(tmp_path,a,baseline["checkpoint_id"])["model_sha256"])
        obs,_=old.reset(seed=8)
        for v in ([0,0,0],[.1,.2,0]):
            actor=second.predict(np.append(obs,v).astype(np.float32),deterministic=True)[0]
            np.testing.assert_allclose(first.predict(obs,deterministic=True)[0],actor,atol=1e-6)
        assert not second.policy.optimizer.state
        assert torch.count_nonzero(second.policy.mlp_extractor.policy_net[0].weight[:,19:]) == 0


def test_trajectory_contract_checkers():
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3.common.env_checker import check_env as check_sb3
    cfg = config({"trajectory": {}})
    with closing(PositionYawEnv(configuration=resolve_frozen_configuration(cfg),
                                task=cfg["goal_task_v2"])) as env:
        check_env(env, skip_render_check=True)
        check_sb3(env)


def test_trajectory_preview_reads_22d_checkpoint_and_rejects_invalid_selection(tmp_path):
    from fastapi.testclient import TestClient
    from neuroflight.training.registry import Registry
    from neuroflight.workbench.policy_preview import GUIDE_POINTS
    from neuroflight.workbench.server import create_app

    run = "trajectory-preview"
    cfg = config({"trajectory": {}})
    registry = Registry(tmp_path)
    registry.create(run, cfg)
    folder = registry.run_path(run)
    folder.mkdir(parents=True)
    with closing(panel_environment(resolve_frozen_configuration(cfg), cfg["goal_task_v2"], "A")) as env:
        model = _model(cfg, env, 42)
        env.seed_sampler(123)
        cp = publish_checkpoint(folder, cfg, model, 1, 0)
    registry.event(run, 1, {"type": "checkpoint", **cp})
    with TestClient(create_app(data_dir=tmp_path)) as client:
        session = client.get("/api/preview/session").json()
        paused = client.post("/api/preview/pause", json={"revision": session["revision"]}).json()
        choice = {"revision": paused["revision"], "source": "trajectory", "stage": "A", "run_id": run}
        for invalid in ({"run_id": "../"}, {"route": {"trajectory": {"variant": "unknown"}}}):
            assert client.post("/api/preview/reset", json={**choice, **invalid}).status_code == 422
            assert client.get("/api/preview/session").json()["revision"] == paused["revision"]
        defaults = client.get("/api/training/trajectory/defaults").json()
        guidance = defaults["trajectory"]["guidance"]
        assert guidance["enabled"] is False
        choice["route"] = {"trajectory": {"guidance": {**guidance, "enabled": True}}}
        response = client.post("/api/preview/reset", json=choice)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["status"] == "paused" and data["policy"]["baseline"] is False
        assert data["policy"]["run_id"] == run and data["policy"]["stage"] == "A"
        first = data["initial_snapshot"]["policy"]
        assert first["decision_step"] == 0 and first["tracking"]["phase"] == "settle"
        assert data["policy"]["trajectory"]["guidance"]["enabled"] is True
        assert first["tracking"]["guidance_position_m"] == first["target_position_m"]
        assert first["tracking"]["guidance_limited"] is False
        assert len(first["tracking"]["guide_m"]) == GUIDE_POINTS
        assert first["tracking"]["guide_m"][0] == pytest.approx(first["target_position_m"])
        assert client.get("/api/preview/latest").json() == data["initial_snapshot"]


def test_score_preview_uses_frozen_route_contract(tmp_path):
    from fastapi.testclient import TestClient
    from neuroflight.workbench.server import create_app
    from neuroflight.envs.goal_v2_scoring import score_summary
    task = config({"trajectory": {"velocity_weight": .347}})["goal_task_v2"]
    request = {k: task[k] for k in ("max_episode_steps", "scoring", "precision", "yaw_weight", "trajectory")}
    request.update(hold_s=task["success"]["hold_s"], precision_position_m=task["success"]["position_m"],
                   action_delta_weight=task["position_task"]["reward"]["action_delta_weight"])
    with TestClient(create_app(data_dir=tmp_path)) as client:
        for mode in ("position", "velocity"):
            request["trajectory"]["variant"] = mode
            result = client.post("/api/training/goal-task/scoring", json=request)
            assert result.status_code == 200, result.text
            expected = score_summary(task, .02)
            assert result.json()["weights"] == expected["weights"]
            assert result.json()["formulas"] == expected["formulas"]
            assert result.json()["version"] == f"trajectory-{mode}-v1"
        request["max_episode_steps"] = 400
        assert client.post("/api/training/goal-task/scoring", json=request).status_code == 422


def test_curve_alignment_keeps_old_snapshots_and_offsets():
    from neuroflight.envs.trajectory import WORKBENCH_DEFAULTS
    spec = {"stages": [{}, {}, {"shape": "circle", "span_m": 5}]}
    original = config({"trajectory": spec})
    centered = config({"trajectory": {**spec, "circle_placement": "centered"}})
    assert "circle_placement" not in original["goal_task_v2"]["trajectory"]
    assert WORKBENCH_DEFAULTS["circle_placement"] == "centered"
    with pytest.raises(ValueError):
        freeze_trajectory({"circle_placement": "invalid"}, 1500, 1, .02)
    with closing(panel_environment(resolve_frozen_configuration(original), original["goal_task_v2"], "C")) as old, \
            closing(panel_environment(resolve_frozen_configuration(centered), centered["goal_task_v2"], "C")) as new:
        for seed in (927601, 927602, 927603):
            a, _ = old.reset(seed=seed, evaluation_yaw_deg=180)
            b, _ = new.reset(seed=seed, evaluation_yaw_deg=180)
            np.testing.assert_allclose(a, b, atol=1e-6)
            route = new.tracking.route
            diameter = np.array([route.origin, route.at(route.settle + route.duration/2)[0]])
            np.testing.assert_allclose(diameter.mean(axis=0)[:2], 0, atol=1e-7)
            assert np.abs(np.asarray(route.polyline())[:, :2]).max() <= 2.5 + 1e-9


@pytest.mark.parametrize("bad", [
    None, {"enabled": 1}, {"forward_s": float("nan")}, {"lateral_s": float("inf")},
    {"forward_s": -1.}, {"max_offset_m": 0}, {"version": "unknown"}, {"unsafe": True},
])
def test_guidance_rejects_ambiguous_or_invalid_settings(bad):
    from neuroflight.envs.trajectory import GUIDANCE_PRESET
    with pytest.raises(ValueError):
        config({"trajectory": {"guidance": None if bad is None else {**GUIDANCE_PRESET, **bad}}})


def test_guidance_is_horizontal_bounded_and_rotation_equivariant():
    from neuroflight.envs.trajectory import GUIDANCE_PRESET, guidance_point
    g = {**GUIDANCE_PRESET, "enabled": True, "forward_s": .8, "lateral_s": .25}
    now = (0., 0., 1.)
    assert guidance_point(now, (1., 0., 0.), GUIDANCE_PRESET) == (now, False)
    assert guidance_point(now, (0., 0., 0.), g) == (now, False)
    assert guidance_point(now, (1., 0., 0.), g) == ((.8, .25, 1.), False)
    assert guidance_point(now, (0., -1., 0.), g) == ((.25, -.8, 1.), False)
    aim, limited = guidance_point(now, (30., 5., 0.), g)
    assert limited and np.linalg.norm(aim[:2]) == pytest.approx(g["max_offset_m"])
    aim, limited = guidance_point((2.9, 0., 1.2), (1., 0., 0.), g)
    assert limited and aim == (3., .25, 1.2)


@pytest.mark.parametrize("variant", ["position", "velocity"])
def test_guidance_changes_only_policy_input_not_truth_reward_or_gates(variant):
    from neuroflight.envs.trajectory import GUIDANCE_PRESET, evaluation_task
    from neuroflight.training.managed_config import freeze_fork_config, fork_weights_compatible
    g = {**GUIDANCE_PRESET, "enabled": True}
    task = {"trajectory": {"variant": variant, "settle_steps": 0}}
    a = config(task)
    b = freeze_fork_config(a, steps=2048, seed=42, changes={"goal_task_v2": {"trajectory": {"guidance": g}}})
    assert "guidance_version" not in a["contract"]
    assert b["contract"]["guidance_version"] == g["version"] and fork_weights_compatible(a, b)
    sim = resolve_frozen_configuration(b)
    assert evaluation_task(b["goal_task_v2"], sim, {"trajectory": {}})["trajectory"]["guidance"] == g
    off = evaluation_task(b["goal_task_v2"], sim, {"trajectory": {"guidance": GUIDANCE_PRESET}})
    assert not off["trajectory"]["guidance"]["enabled"]
    with closing(panel_environment(sim, a["goal_task_v2"], "C")) as original, \
            closing(panel_environment(sim, b["goal_task_v2"], "C")) as guided:
        init, _ = original.reset(seed=147, evaluation_yaw_deg=180)
        shifted, _ = guided.reset(seed=147, evaluation_yaw_deg=180)
        np.testing.assert_array_equal(shifted, init)
        assert len(shifted) == (22 if variant == "velocity" else 19)
        different = False
        for _ in range(1500):
            act = np.zeros(4, np.float32)
            before, r0, t0, u0, x = original.step(act)
            after, r1, t1, u1, y = guided.step(act)
            assert (r0, t0, u0) == (r1, t1, u1)
            for field in ("position_world", "target_position_m", "reference_velocity_world_m_s",
                          "position_error_m", "reward_components", "tracking_rmse_m",
                          "all_stability_conditions_met", "arrival_event"):
                assert x[field] == y[field]
            np.testing.assert_array_equal(before[3:], after[3:])
            np.testing.assert_allclose(after[:3], np.subtract(y["guidance_position_m"], y["position_world"]), atol=1e-7)
            different |= not np.array_equal(after[:3], before[:3])
            if t1 or u1:
                assert y["episode_metrics"]["task_success"] == x["episode_metrics"]["task_success"]
                break
        assert different


def test_tracking_components_and_turn_return_to_synchronous_point():
    from neuroflight.envs.trajectory import GUIDANCE_PRESET
    route = Route((0.,0.,1.), .7, dict(span_m=1., shape="line", segment_steps=50, repeats=2), 4, .02)
    cfg = dict(rmse_m=.5, peak_m=1., waypoint_m=.3, guidance={**GUIDANCE_PRESET, "enabled": True})
    rec = TrackingEpisode(route, cfg)
    assert rec.metrics(False, False)["tracking_along_rmse_m"] is None
    for k in range(1, route.end + 2):
        rec.set_reference(k)
        if k <= 4 or k in (54, 104, 105):
            assert rec.aim == rec.position
        state = SimpleNamespace(position_world=np.add(rec.position, [.1, -.1, .05]),
                                linear_velocity_world=rec.velocity)
        rec.record(k, state, np.zeros(4), .15)
    d = rec.metrics(True, True)
    assert d["task_success"] and d["tracking_height_rmse_m"] == pytest.approx(.05)
    assert sum(d[f"tracking_{axis}_rmse_m"]**2 for axis in ("along","lateral","height")) == pytest.approx(.15**2)
