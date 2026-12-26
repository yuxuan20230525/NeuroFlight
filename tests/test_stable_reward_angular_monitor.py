"""Verify scored and learner returns on the same PyBullet DIRECT physics."""

from contextlib import closing
from math import expm1, hypot, radians

import numpy as np
import pybullet as bullet
import pytest

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.training.managed import _EpisodeMonitor
from scripts.stable_reward_angular_monitor import ANGULAR_SHAPING, LATE_ANGULAR_SHAPING, AngularSignalMonitor


ZERO = np.zeros(4, dtype=np.float32)


def place(env, *, x=0.0, tilt=0.0, roll_rate=0.0):
    sim = env._sim
    orientation = bullet.getQuaternionFromEuler((radians(tilt), 0, env._target_yaw))
    _, inertial = bullet.multiplyTransforms((0, 0, 0), orientation, (0, 0, 0), sim._body_to_inertial_pose)
    bullet.resetBasePositionAndOrientation(sim._body, (x, 0, 1), inertial, physicsClientId=sim._client)
    world_rate = bullet.rotateVector(orientation, (roll_rate, 0.0, 0.0))
    bullet.resetBaseVelocity(sim._body, (0, 0, 0), world_rate, physicsClientId=sim._client)


def reset(monitor, configuration):
    monitor.reset(seed=42, options={
        "initial_position_m": [0, 0, 1], "target_position_m": [0, 0, 1],
        "target_yaw_rad": configuration.scene["initial_rpy_rad"][2],
        "initial_linear_velocity_world_m_s": [0, 0, 0],
    })


def test_angular_signal_keeps_exact_scores_but_changes_learner_rewards():
    config = resolve_pair()
    task = {"max_episode_steps": 5, "success": {"hold_s": .04}, "scoring": {}}
    with (closing(_EpisodeMonitor(PositionYawEnv(configuration=config, task=task))) as plain,
          closing(AngularSignalMonitor(PositionYawEnv(configuration=config, task=task), ANGULAR_SHAPING)) as shaped):
        expected_rate_cost = .0005 * -expm1(-4)
        assert shaped._angular_cost(.001, .005) == 0
        assert shaped._angular_cost(.003, .01) == pytest.approx(expected_rate_cost)
        assert shaped._angular_cost(.003, .02) == pytest.approx(expected_rate_cost / 2)
        assert shaped._angular_cost(.003, .03) == 0
        assert shaped._angular_cost(1.0, 0.0) == .0005

        for monitor in (plain, shaped):
            reset(monitor, config)
        outputs = []
        for state in (
            {"x": .04, "roll_rate": .004}, {"x": .02, "roll_rate": .004},
            {"roll_rate": .004}, {}, {},
        ):
            for monitor in (plain, shaped):
                place(monitor.env, **state)
            expected, raw, terminated, truncated, original = plain.step(ZERO)
            actual, learner_reward, shaped_terminated, shaped_truncated, info = shaped.step(ZERO)
            np.testing.assert_array_equal(actual, expected)
            assert (terminated, truncated) == (shaped_terminated, shaped_truncated)
            for key in ("reward_components", "reward_costs", "all_stability_conditions_met", "end_reason"):
                assert original[key] == info[key]
            trace = shaped.reward_trace[-1]
            assert trace["research_angular_rate_xy_rad_s"] == hypot(*info["angular_velocity_body"][:2])
            assert trace["research_position_error_m"] == info["position_error_m"]
            assert trace["reward"] == raw
            assert sum(trace["components"].values()) == pytest.approx(raw, abs=1e-12)
            assert trace["research_learning_reward"] == learner_reward == raw - trace["research_angular_cost"]
            outputs.append(trace)

        assert truncated and not terminated
        costs = [row["research_angular_cost"] for row in outputs]
        assert costs[0] == costs[3] == costs[4] == 0
        assert 0 < costs[1] < costs[2] <= .0005
        episode = shaped.completed[-1]
        assert episode["task_success"]
        assert episode["early_arrival_bonus"] > 0 and episode["sustained_hover_bonus"] > 0
        assert {key: episode[key] for key in plain.completed[-1]} == plain.completed[-1]
        assert episode["research_angular_cost_sum"] == sum(costs)
        assert episode["research_learning_return"] == sum(row["research_learning_reward"] for row in outputs)
        assert episode["research_learning_return"] == pytest.approx(episode["return"] - sum(costs), abs=1e-12)
        assert info["episode"]["r"] == original["episode"]["r"]


def test_angular_signal_skips_true_termination_and_resets_episode_totals():
    config = resolve_pair()
    with closing(AngularSignalMonitor(PositionYawEnv(configuration=config, task={"scoring": {}}), ANGULAR_SHAPING)) as monitor:
        reset(monitor, config)
        place(monitor.env, roll_rate=.01)
        monitor.step(ZERO)
        assert monitor.reward_trace[-1]["research_angular_cost"] > 0
        reset(monitor, config)
        place(monitor.env, tilt=80, roll_rate=.01)
        _, reward, terminated, truncated, info = monitor.step(ZERO)
        assert terminated and not truncated and info["end_reason"] == "excessive_tilt"
        trace = monitor.reward_trace[-1]
        assert trace["research_position_error_m"] < .01
        assert trace["research_angular_rate_xy_rad_s"] > .001
        assert trace["research_angular_cost"] == monitor.completed[-1]["research_angular_cost_sum"] == 0
        assert reward == trace["reward"] == monitor.completed[-1]["research_learning_return"]


def test_late_angular_signal_gates_rate_in_space_and_zero_based_time():
    config = resolve_pair()
    with closing(AngularSignalMonitor(PositionYawEnv(configuration=config, task={"scoring": {}}),
                                      LATE_ANGULAR_SHAPING)) as monitor:
        full_cost = .003 * -expm1(-1)
        assert monitor._angular_cost(.004, .01, 249) == 0
        assert monitor._angular_cost(.004, .01, 250) == 0
        assert monitor._angular_cost(.004, .01, 251) == pytest.approx(full_cost * .001184)
        assert monitor._angular_cost(.004, .01, 275) == pytest.approx(full_cost * .5)
        assert monitor._angular_cost(.004, .01, 299) == pytest.approx(full_cost * .998816)
        assert monitor._angular_cost(.004, .01, 300) == pytest.approx(full_cost)
        assert monitor._angular_cost(.004, .01, 301) == pytest.approx(full_cost)
        assert monitor._angular_cost(.004, .02, 275) == pytest.approx(full_cost * .25)
        assert monitor._angular_cost(.004, .03, 300) == 0
        assert monitor._angular_cost(.001, .01, 300) == 0
        assert monitor._angular_cost(1, .01, 300) == .003


@pytest.mark.parametrize("last_step_terminates", [False, True])
def test_late_angular_signal_replays_same_scores_and_episode_end(last_step_terminates):
    config = resolve_pair()
    task = {"max_episode_steps": 302, "scoring": {}}
    with (closing(_EpisodeMonitor(PositionYawEnv(configuration=config, task=task))) as plain,
          closing(AngularSignalMonitor(PositionYawEnv(configuration=config, task=task),
                                       LATE_ANGULAR_SHAPING)) as shaped):
        for monitor in (plain, shaped):
            reset(monitor, config)
        for phase in range(302):
            tilt = 80 if phase == 301 and last_step_terminates else 0
            for monitor in (plain, shaped):
                place(monitor.env, tilt=tilt, roll_rate=.004)
            expected, raw, orig_terminated, orig_truncated, original = plain.step(ZERO)
            actual, learner_reward, terminated, truncated, info = shaped.step(ZERO)
            np.testing.assert_array_equal(actual, expected)
            assert (terminated, truncated) == (orig_terminated, orig_truncated)
            assert info["decision_step"] == phase + 1
            for key in ("reward_components", "reward_costs", "all_stability_conditions_met", "end_reason"):
                assert info[key] == original[key]
            trace = shaped.reward_trace[-1]
            cost = trace["research_angular_cost"]
            assert trace["reward"] == raw
            assert learner_reward == raw - cost
            if phase <= 250 or terminated:
                assert cost == 0
            else:
                assert cost > 0
        assert terminated is last_step_terminates and truncated is not last_step_terminates
        assert {key: shaped.completed[-1][key] for key in plain.completed[-1]} == plain.completed[-1]
        assert shaped.completed[-1]["research_angular_cost_sum"] == sum(
            trace["research_angular_cost"] for trace in shaped.reward_trace
        )
