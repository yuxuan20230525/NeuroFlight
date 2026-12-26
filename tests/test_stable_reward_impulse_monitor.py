"""Verify when a research disturbance reaches PyBullet and policy inputs."""

from contextlib import closing
from dataclasses import replace
from math import radians

import numpy as np
import pybullet as bullet
import pytest
import torch

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.training.managed import _EpisodeMonitor
from scripts.stable_reward_impulse_monitor import IMPULSE_TRAINING, ImpulseTrainingMonitor


ZERO = np.zeros(4, dtype=np.float32)
FORCED = {
    **IMPULSE_TRAINING,
    "probability": 1,
    "earliest_decision": 1,
    "latest_decision": 1,
    "min_delta_v_m_s": .03,
    "max_delta_v_m_s": .03,
    "directions": [[1, 0, 0]],
}


def make_env(horizon=4):
    return PositionYawEnv(configuration=resolve_pair(), task={
        "max_episode_steps": horizon,
        "success": {"hold_s": .02, "linear_speed_m_s": .01},
        "scoring": {},
    })


def reset_calm(monitor):
    return monitor.reset(seed=456, options={
        "initial_position_m": [0, 0, 1],
        "target_position_m": [0, 0, 1],
        "target_yaw_rad": monitor.env._initial_rpy[2],
        "initial_linear_velocity_world_m_s": [0, 0, 0],
    })


def test_impulse_changes_next_observation_but_keeps_scored_step_and_histories():
    with (closing(_EpisodeMonitor(make_env())) as plain,
          closing(ImpulseTrainingMonitor(make_env(), FORCED, 17)) as augmented):
        for monitor in (plain, augmented):
            reset_calm(monitor)
            sim = monitor.env._sim
            bullet.resetBaseVelocity(sim._body, (0, 0, 0), (0, 0, .0005), physicsClientId=sim._client)

        expected, raw, term, trunc, info = plain.step(ZERO)
        observed, reward, disturbed_term, disturbed_trunc, disturbed_info = augmented.step(ZERO)
        assert (term, trunc, disturbed_term, disturbed_trunc) == (False,) * 4
        assert reward == raw and disturbed_info == info
        assert disturbed_info["all_stability_conditions_met"]
        assert plain.env._joint_streak == augmented.env._joint_streak == 1
        assert plain.env._gate_streaks == augmented.env._gate_streaks
        assert plain.env._episode.samples == augmented.env._episode.samples
        assert plain.env._reward_sum == augmented.env._reward_sum

        before = plain.env._sim.snapshot()
        after = augmented.env._sim.snapshot()
        np.testing.assert_allclose(np.subtract(after.linear_velocity_world, before.linear_velocity_world), [.03, 0, 0], atol=1e-14)
        assert replace(after, linear_velocity_world=before.linear_velocity_world) == before
        np.testing.assert_array_equal(observed, augmented.env._observation(after))
        np.testing.assert_array_equal(np.delete(observed, [7, 8, 9]), np.delete(expected, [7, 8, 9]))
        np.testing.assert_allclose(observed[7:10] - expected[7:10], [.03, 0, 0], atol=1e-8)

        trace = augmented.reward_trace[-1]
        assert trace == {
            **plain.reward_trace[-1],
            "research_impulse_applied": True,
            "research_impulse_delta_world_m_s": [.03, 0, 0],
            "research_impulse_velocity_before_world_m_s": list(before.linear_velocity_world),
            "research_impulse_velocity_after_world_m_s": list(after.linear_velocity_world),
        }
        _, next_raw, _, _, _ = plain.step(ZERO)
        _, next_reward, _, _, next_info = augmented.step(ZERO)
        assert not next_info["all_stability_conditions_met"]
        assert augmented.env._joint_streak == 0
        assert next_reward < next_raw

        augmented.step(ZERO)
        _, _, terminated, truncated, _ = augmented.step(ZERO)
        assert truncated and not terminated
        assert [row["research_impulse_applied"] for row in augmented.reward_trace] == [True, False, False, False]
        assert sum(row["reward"] for row in augmented.reward_trace) == augmented.completed[-1]["return"]
        assert augmented.completed[-1]["research_impulse_applied"] is True

        reset_observation, _ = reset_calm(augmented)
        assert not augmented._impulse_applied
        np.testing.assert_array_equal(reset_observation[7:10], [0, 0, 0])
        augmented.step(ZERO)
        assert augmented.reward_trace[-1]["research_impulse_applied"] is True


@pytest.mark.parametrize("early_failure", [False, True])
def test_impulse_is_not_applied_on_either_kind_of_ending_step(early_failure):
    with closing(ImpulseTrainingMonitor(make_env(horizon=3 if early_failure else 1), FORCED, 17)) as monitor:
        reset_calm(monitor)
        if early_failure:
            sim = monitor.env._sim
            orientation = bullet.getQuaternionFromEuler((radians(80), 0, monitor.env._target_yaw))
            _, inertial = bullet.multiplyTransforms((0, 0, 0), orientation, (0, 0, 0), sim._body_to_inertial_pose)
            bullet.resetBasePositionAndOrientation(sim._body, (0, 0, 1), inertial, physicsClientId=sim._client)
        observation, _, terminated, truncated, info = monitor.step(ZERO)
        assert (terminated, truncated) == (early_failure, not early_failure)
        assert info["end_reason"] == ("excessive_tilt" if early_failure else "time_limit")
        assert monitor.reward_trace[-1]["research_impulse_applied"] is False
        assert "research_impulse_delta_world_m_s" not in monitor.reward_trace[-1]
        assert monitor.completed[-1]["research_impulse_applied"] is False
        np.testing.assert_array_equal(observation, monitor.env._observation(monitor.env._sim.snapshot()))


def test_episode_impulse_schedule_has_its_own_rng_and_reuses_pending_reset():
    seed = 42
    torch_before = torch.get_rng_state()
    legacy_before = np.random.get_state()
    with (closing(_EpisodeMonitor(make_env())) as plain,
          closing(ImpulseTrainingMonitor(make_env(), IMPULSE_TRAINING, seed)) as augmented,
          closing(ImpulseTrainingMonitor(make_env(), IMPULSE_TRAINING, seed)) as restored):
        schedules = []
        for episode_index in range(1, 17):
            kwargs = {"seed": 456} if episode_index == 1 else {}
            observation, info = plain.reset(**kwargs)
            candidate_obs, candidate_info = augmented.reset(**kwargs)
            np.testing.assert_array_equal(candidate_obs, observation)
            assert candidate_info == info
            assert candidate_info["episode_sample"]["episode_index"] == episode_index
            assert augmented.env.curriculum_state() == plain.env.curriculum_state()

            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, episode_index, 0x4E464952])))
            expected = None
            if rng.random() < .5:
                decision = rng.integers(200, 276)
                axis = IMPULSE_TRAINING["directions"][rng.integers(4)]
                magnitude = rng.uniform(.02, .035)
                expected = decision, [component * magnitude for component in axis]
            assert augmented._impulse == expected
            schedules.append(expected)

        assert any(schedule is None for schedule in schedules)
        assert any(schedule is not None for schedule in schedules)
        restored.env.restore_curriculum(augmented.env.curriculum_state())
        restored_obs, restored_info = restored.reset()
        assert restored_info == candidate_info
        np.testing.assert_array_equal(restored_obs, candidate_obs)
        assert restored._impulse == augmented._impulse

    torch.testing.assert_close(torch.get_rng_state(), torch_before)
    legacy_after = np.random.get_state()
    assert legacy_after[0] == legacy_before[0] and legacy_after[2:] == legacy_before[2:]
    np.testing.assert_array_equal(legacy_after[1], legacy_before[1])
