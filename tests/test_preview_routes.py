"""Simulated flight presets must remain repeatable, compatible and evaluation-only."""
from contextlib import closing
from copy import deepcopy
import json

import numpy as np
import pytest

from neuroflight.envs import route_timing
from neuroflight.training.managed_config import freeze_config, resolve_frozen_configuration
from neuroflight.training.precision_review import panel_environment
from neuroflight.training.reference_contract import YAW_VERSION
from neuroflight.workbench.preview_routes import preview_presets, reset_preview


def _config(version=YAW_VERSION):
    settings = {"pause_probability": 0.}
    if version:
        settings["timing"] = route_timing.VERSION
    return freeze_config(algo="ppo", steps=256, seed=42, goal_task_v2={"unified": settings},
                         reference_observation_version=version)


def _panel(cfg, stage):
    return closing(panel_environment(resolve_frozen_configuration(cfg), cfg["goal_task_v2"], stage, config=cfg))


def test_presets_filtered_before_the_preview_starts():
    cfg = _config()
    for old in ({}, {"goal_task_v2": None}, {"goal_task_v2": {"trajectory": {}}}):
        assert preview_presets(old, "C") == []
    early = preview_presets(cfg, "A")
    late = preview_presets(cfg, "C")
    assert json.loads(json.dumps(late)) == late
    assert len({p["id"] for p in late}) == len(late)
    assert {p["id"] for p in late} - {p["id"] for p in early} == {
        "race-fixed", "race-tangent", "race-independent"
    }
    with _panel(cfg, "A") as env:
        limit = env.v2_task["precision"]["yaw_levels_deg"]["A"][-1]
        for preset in ("race-fixed", "not-a-route", [], 123):
            with pytest.raises(ValueError, match="不适用"):
                reset_preview(env, seed=42, yaw_limit=limit, preset=preset)
        with pytest.raises(ValueError, match="独立评估"):
            env.reset(seed=42, evaluation_route=lambda *args: None)
        with pytest.raises(ValueError, match="独立统一"):
            env.reset(seed=42, mission=("track", "fixed", 0), evaluation_route=lambda *args: None)


@pytest.mark.parametrize("version,dim", [(None, 23), (YAW_VERSION, 32)])
def test_fixed_seed_replays_the_same_bullet_state_guide_and_gates(version, dim):
    cfg = _config(version)
    snapshot = deepcopy(cfg)
    with _panel(cfg, "C") as env:
        for preset in preview_presets(cfg, "C"):
            key = preset["id"]

            def sample():
                obs, info = reset_preview(env, seed=617004, yaw_limit=180., preset=key)
                assert obs.shape == (dim,)
                assert env.observation_space.contains(obs)
                tr = env.tracking
                nxt, *_ = env.step(np.zeros(4, dtype=np.float32))
                return obs, nxt, tr.route.polyline(321), tr.gates, info["target_yaw_rad"]

            before = sample()
            after = sample()
            for a, b in zip(before, after, strict=True):
                if isinstance(a, np.ndarray):
                    np.testing.assert_array_equal(a, b)
                else:
                    assert a == b
            assert env.environment_steps == 0
            assert env.curriculum_state()["course_results"] == []
        # Using a preset never replaces the default sampled route on later resets.
        reset_preview(env, seed=42, yaw_limit=180., preset=None)
        assert env.tracking.route.spec["shape"] == "weave-v1"
        assert env.tracking.route.kind == "track"
        assert env.tracking.route.stop is None
    assert cfg == snapshot


@pytest.mark.parametrize("stage", "ABC")
def test_shapes_follow_the_real_clock_with_different_altitudes_headings_and_gates(stage):
    cfg = _config()
    with _panel(cfg, stage) as env:
        task = env.v2_task
        limit = task["precision"]["yaw_levels_deg"][stage][-1]
        motion = task["trajectory"]["motion"]
        for key in ("slalom", "overpass", "helix", "restart"):
            _, info = reset_preview(env, seed=42, yaw_limit=limit, preset=key)
            route = env.tracking.route
            assert len(env.tracking.gates) == route.spec["repeats"] - 1
            assert route.dt == env.control_dt_s
            assert route.settle == task["trajectory"]["settle_steps"]
            assert route.end < env.max_episode_steps <= task["max_episode_steps"]
            xyz = np.asarray(route.polyline(321))
            assert np.all(abs(xyz[:, :2]) < 3.)
            assert 0. < xyz[:, 2].min() < xyz[:, 2].max() < 3.
            assert route_timing.ratios(route.velocity, route.vz, route.rates, route.dt,
                                       motion, np.unwrap(route.yaw)).max() <= 1.
            assert np.hypot(abs(route.velocity), route.vz).max() <= route.speed_limit + 1.e-7
            assert np.allclose(route.at(route.end)[1], 0.)
            if key == "overpass":
                j = np.argmin(abs(route.distance-route.distance[-1]/2))
                assert abs(route.xy[j]) <= route.speed_limit*route.dt
                assert route.height[j] == pytest.approx(route.spec["height_amplitude_m"], abs=1.e-4)
                np.testing.assert_allclose(np.exp(1j*route.yaw), np.exp(1j*route.heading))
            if key == "helix":
                assert route.height.min() < 0 < route.height.max()
                assert route.rates.min() < 0 < route.rates.max()
            if key in ("slalom", "restart"):
                assert not route.rates.any()
            if key == "restart":
                start, end = route.stop
                assert end-start == info["episode_sample"]["stop_steps"]
                assert (end-start)*route.dt == task["unified"]["pause_s"]
                assert route.at(start) == route.at(end)
                assert np.linalg.norm(route.at(end+20)[1]) > 0.
            else:
                assert route.stop is None
