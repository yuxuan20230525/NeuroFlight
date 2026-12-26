"""Reproduce the original fast turn, then check every retimed reference sample."""
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from neuroflight.envs import route_timing
from neuroflight.sim.pybullet.airframe import load_airframe
from neuroflight.training.managed_config import (
    freeze_config, freeze_fork_config, new_v2_task, resolve_frozen_configuration,
)
from neuroflight.training.precision_review import panel_environment
from neuroflight.training.reference_contract import YAW_VERSION


@pytest.fixture
def legacy():
    # A frozen 32D contract predating the new planner. Do not apply fresh-run defaults.
    return freeze_config(algo="ppo", steps=2048, seed=42, reference_observation_version=YAW_VERSION,
                         goal_task_v2={"unified": {"pause_probability": 1.}})


def _fork(source, **overrides):
    settings = {"timing": route_timing.VERSION, **overrides}
    return freeze_fork_config(source, steps=2048, seed=42, inherited_stage="C",
                              changes={"goal_task_v2": {"unified": settings}})


def _route(config, mode="tangent"):
    with closing(panel_environment(resolve_frozen_configuration(config), config["goal_task_v2"],
                                   "C", config=config)) as env:
        obs, _ = env.reset(seed=581038, evaluation_yaw_deg=180, mission=("race", mode, 1))
        assert obs.shape == (32,)
        route = env.tracking.route
        assert env.control_dt_s == route.dt == .02
        assert route.settle == 100
        assert env.max_episode_steps == route.end + 400
        return route


def test_bidirectional_yaw_authority_uses_both_motor_limits_and_thrust_reserve():
    frame = load_airframe("x500")
    limits = route_timing.envelope(frame, {"max_yaw_acceleration_rad_s2": 24.})
    rotor = frame.rotors[0]
    # Symmetric X500: each pair must increase/decrease thrust by the same amount.
    fractions = np.array([0., .15, .50, .85, 1.])
    resultant = 4 * rotor.max_thrust * fractions / frame.mass
    margin = rotor.max_thrust * np.minimum(fractions, 1 - fractions)
    expected = 4 * rotor.yaw_moment_per_thrust * margin / frame.inertia[2][2]
    assert 0 < limits["utilization"] < 1
    np.testing.assert_allclose(route_timing.authority(limits, resultant),
                               expected * limits["utilization"], atol=1.e-12)

    weak = replace(rotor, max_speed=.85 * rotor.max_speed, time_constant_down=.1)
    reduced = route_timing.envelope(replace(frame, rotors=(weak, *frame.rotors[1:])),
                                    {"max_yaw_acceleration_rad_s2": 24.})
    assert 0 < reduced["yaw_acceleration_rad_s2"] < limits["yaw_acceleration_rad_s2"]
    assert reduced["yaw_jerk_rad_s3"] < limits["yaw_jerk_rad_s3"]


def test_reject_impossible_allocation_or_unresolved_plan():
    frame = load_airframe("x500")
    singular = replace(frame, rotors=tuple(replace(r, yaw_moment_per_thrust=0.) for r in frame.rotors))
    for invalid in (singular, replace(frame, mass=2 * frame.mass)):
        with pytest.raises(ValueError):
            route_timing.envelope(invalid, {"max_yaw_acceleration_rad_s2": 24.})
    distance = np.linspace(0., 1., 101)
    for ratio in (1.01, float("nan")):
        with pytest.raises(ValueError):
            route_timing.retime(distance, np.ones_like(distance),
                                lambda _: ((distance,), np.full_like(distance, ratio)))


@pytest.mark.parametrize("mode", ["fixed", "tangent", "independent"])
@pytest.mark.parametrize("user_limit", [24., 1.25])
def test_reference_envelope_and_stop_restart(legacy, mode, user_limit):
    cfg = _fork(legacy, max_yaw_acceleration_rad_s2=user_limit)
    route = _route(cfg, mode)
    motion = cfg["goal_task_v2"]["trajectory"]["motion"]
    limits = motion["timing"]
    assert limits["yaw_acceleration_rad_s2"] == pytest.approx(
        min(user_limit, route_timing.authority(limits, limits["gravity"])))
    velocity = np.column_stack((route.velocity.real, route.velocity.imag, route.vz))
    acc = np.diff(velocity, axis=0, prepend=velocity[:1]) / route.dt
    resultant = np.linalg.norm(acc + [0., 0., limits["gravity"]], axis=1)
    alpha = np.diff(route.rates, prepend=0.) / route.dt
    assert np.all(abs(alpha) <= route_timing.authority(limits, resultant) + 1.e-10)
    assert abs(alpha).max() <= limits["yaw_acceleration_rad_s2"] + 1.e-10
    assert abs(np.diff(alpha, append=0.) / route.dt).max() <= limits["yaw_jerk_rad_s3"] + 1.e-10
    assert abs(route.rates).max() <= motion["max_yaw_rate_rad_s"]
    assert np.linalg.norm(velocity, axis=1).max() <= route.speed_limit + 1.e-7
    assert np.linalg.norm(acc, axis=1).max() <= motion["max_acceleration_m_s2"]
    assert np.linalg.norm(np.diff(acc, axis=0) / route.dt, axis=1).max() <= motion["max_jerk_m_s3"]
    assert np.diff(route.heading).min() < 0 < np.diff(route.heading).max()
    assert route.vz.min() < 0 < route.vz.max()
    if mode == "fixed":
        assert not route.rates.any()
    else:
        assert route.rates.min() < 0 < route.rates.max()
        if mode == "tangent":
            np.testing.assert_allclose(np.exp(1j * route.yaw), np.exp(1j * route.heading), atol=1.e-12)

    start, end = route.stop
    assert (end - start) * route.dt == cfg["goal_task_v2"]["unified"]["pause_s"]
    assert route.at(start) == route.at(end)
    np.testing.assert_allclose(velocity[route.index(start):route.index(end)+1], 0., atol=1.e-10)
    assert np.linalg.norm(route.at(end+20)[1]) > 0


def test_legacy_replay_and_new_clock_preserve_geometry_and_thresholds(legacy):
    frozen = deepcopy(legacy)
    cfg = _fork(legacy)
    assert legacy == frozen
    old, new = _route(json.loads(json.dumps(legacy))), _route(json.loads(json.dumps(cfg)))
    assert old.duration == 2629 and old.stop == (1124, 1174)
    assert np.max(np.abs(np.diff(old.rates))) / old.dt == pytest.approx(12.33168228)
    assert new.duration > old.duration
    assert old.seed == new.seed and old.speed_limit == new.speed_limit
    assert legacy["contract"] == cfg["contract"]
    before, after = (c["goal_task_v2"]["trajectory"] for c in (legacy, cfg))
    assert "timing" not in before["motion"]
    assert {k:v for k,v in before.items() if k != "motion"} == {k:v for k,v in after.items() if k != "motion"}
    assert old.distance[old.index(old.stop[0])] == pytest.approx(new.distance[new.index(new.stop[0])])
    assert old.distance[-1] == pytest.approx(new.distance[-1])
    assert len(old.markers()) == len(new.markers())
    # Compare by arc length because passage times intentionally change.
    arc = np.linspace(0., old.distance[-1], 501)
    for key in ("xy", "height"):
        np.testing.assert_allclose(np.interp(arc, old.distance, getattr(old, key)),
                                   np.interp(arc, new.distance, getattr(new, key)), atol=5.e-4)
    for t, u in zip(old.markers(), new.markers(), strict=True):
        assert abs(old.distance[old.index(t)] - new.distance[new.index(u)]) <= new.speed_limit * new.dt


def test_new_default_is_frozen_and_rejects_modified_envelope():
    task = new_v2_task({"unified": {}}, algo="ppo")
    cfg = freeze_config(algo="ppo", steps=2048, seed=42, goal_task_v2=task)
    timing = cfg["goal_task_v2"]["trajectory"]["motion"]["timing"]
    assert timing["version"] == route_timing.VERSION
    timing["yaw_acceleration_rad_s2"] *= 2
    with pytest.raises(ValueError):
        resolve_frozen_configuration(cfg)


def test_timing_fork_recomputes_on_change_of_scene_and_rejects_too_short_budget(legacy):
    first = _fork(legacy)
    second = freeze_fork_config(first, steps=2048, seed=42, changes={
        "scene": {**first["scene"], "gravity_m_s2": 9.81},
    })
    def limit(c):
        return c["goal_task_v2"]["trajectory"]["motion"]["timing"]["yaw_acceleration_rad_s2"]
    assert limit(second) < limit(first)
    resolve_frozen_configuration(second)
    with pytest.raises(ValueError, match="回合上限"):
        _fork(legacy, max_yaw_acceleration_rad_s2=.1)


def test_same_geometry_across_gears_and_angle_difference_limits(legacy):
    cfg = _fork(legacy, speeds_m_s={"C": [.94, 1.05]})
    task = cfg["goal_task_v2"]
    limits = task["trajectory"]["motion"]["timing"]
    with closing(panel_environment(resolve_frozen_configuration(cfg), task, "C", config=cfg)) as env:
        durations = []
        for level in range(2):
            _, info = env.reset(seed=581045, evaluation_yaw_deg=180, mission=("race","tangent",level))
            r = env.tracking.route
            durations.append(r.duration)
            increments = np.diff(np.unwrap(r.yaw))/r.dt
            alpha = np.diff(np.pad(increments, (1,1)))/r.dt
            assert max(abs(alpha)) <= limits["yaw_acceleration_rad_s2"]
            assert max(abs(np.diff(alpha)/r.dt)) <= limits["yaw_jerk_rad_s3"]
            sample = info["episode_sample"]
            assert 0 < sample["planned_mean_speed_m_s"] < sample["planned_peak_speed_m_s"] <= r.speed_limit
            assert sample["planned_peak_yaw_accel_rad_s2"] == pytest.approx(max(abs(np.diff(r.rates)))/r.dt)
        assert durations[0] > durations[1]


def test_inverse_clock_respects_continuous_density():
    grid = np.linspace(0., 2., 101)
    density = 1. + grid
    clock = grid + grid**2/2
    x = np.linspace(0., clock[-1], 501)
    s, scale = route_timing.inverse_clock(grid,clock,density,x)
    np.testing.assert_allclose(s + s**2/2, x, atol=1e-13)
    np.testing.assert_allclose(scale, 1+s, atol=1e-13)
