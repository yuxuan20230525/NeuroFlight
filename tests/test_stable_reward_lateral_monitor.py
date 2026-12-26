"""Check lateral disturbance scoring, causality and sampling in PyBullet DIRECT."""

from contextlib import closing
from dataclasses import replace
from math import cos, radians, sin

import numpy as np
import pybullet as bullet
import pytest

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal_v2 import PositionYawEnv
from scripts.stable_reward_lateral_monitor import LATERAL_IMPULSE_TRAINING, LateralImpulseMonitor
from scripts.stable_reward_target_frame import TARGET_FRAME, TargetFrameMonitor, transform_observation


_ACTION = np.zeros(4, dtype=np.float32)
_FORCED = {
    **LATERAL_IMPULSE_TRAINING,
    "probability": 1.,
    "earliest_decision": 1,
    "latest_decision": 1,
    "min_delta_v_m_s": .03,
    "max_delta_v_m_s": .03,
}
_ROTATED_FRAME = {**TARGET_FRAME, "anchor_yaw_rad": -.45}


def make_env(horizon):
    return PositionYawEnv(configuration=resolve_pair(), task={
        "max_episode_steps": horizon,
        "success": {"hold_s": .02, "linear_speed_m_s": .01},
        "scoring": {},
    })


def reset_at_target(monitor):
    return monitor.reset(seed=456, options={
        "initial_position_m": [0., 0., 1.],
        "target_position_m": [0., 0., 1.],
        "target_yaw_rad": monitor.env._initial_rpy[2],
        "initial_linear_velocity_world_m_s": [0., 0., 0.],
    })


def test_lateral_pulse_preserves_scored_state_and_updates_next_policy_input():
    with (closing(TargetFrameMonitor(make_env(2), _ROTATED_FRAME)) as plain,
          closing(LateralImpulseMonitor(make_env(2), _FORCED, 17, _ROTATED_FRAME)) as disturbed):
        reset_at_target(plain)
        start_observation, start_info = reset_at_target(disturbed)
        yaw = start_info["target_yaw_rad"]
        old_input, old_reward, old_term, old_trunc, old_info = plain.step(_ACTION)
        new_input, new_reward, new_term, new_trunc, new_info = disturbed.step(_ACTION)

        assert (old_term, old_trunc, new_term, new_trunc) == (False,) * 4
        assert new_info == old_info and new_reward == old_reward
        assert new_info["all_stability_conditions_met"]
        assert disturbed.env._joint_streak == plain.env._joint_streak == 1
        assert disturbed.env._episode.samples == plain.env._episode.samples
        assert disturbed.env._reward_sum == plain.env._reward_sum
        before = plain.env._sim.snapshot()
        after = disturbed.env._sim.snapshot()
        assert replace(after, linear_velocity_world=before.linear_velocity_world) == before

        raw_next = disturbed.env._observation(after)
        np.testing.assert_array_equal(new_input, transform_observation(raw_next, yaw, _ROTATED_FRAME))
        np.testing.assert_array_equal(np.delete(new_input, [7, 8, 9]), np.delete(old_input, [7, 8, 9]))
        trace = disturbed.reward_trace[-1]
        delta = trace["research_impulse_delta_world_m_s"]
        forward = np.asarray([cos(yaw), sin(yaw), 0.])
        lateral = np.asarray([-sin(yaw), cos(yaw), 0.])
        assert np.dot(delta, forward) == pytest.approx(0., abs=1e-15)
        assert abs(np.dot(delta, lateral)) == pytest.approx(.03)
        np.testing.assert_allclose(
            np.subtract(after.linear_velocity_world, before.linear_velocity_world), delta, atol=1e-14,
        )
        assert trace == {
            **plain.reward_trace[-1],
            "research_impulse_applied": True,
            "research_impulse_delta_world_m_s": delta,
            "research_impulse_velocity_before_world_m_s": list(before.linear_velocity_world),
            "research_impulse_velocity_after_world_m_s": list(after.linear_velocity_world),
        }
        assert trace["research_policy_observation"] == start_observation.tolist()

        _, _, terminated, truncated, info = disturbed.step(_ACTION)
        assert truncated and not terminated
        assert not info["all_stability_conditions_met"]
        assert disturbed.env._joint_streak == 0
        ending_trace = disturbed.reward_trace[-1]
        assert ending_trace["research_impulse_applied"] is False
        assert ending_trace["research_world_observation"] == raw_next.tolist()
        assert ending_trace["research_policy_observation"] == new_input.tolist()
        assert disturbed.completed[-1]["research_impulse_applied"] is True
        assert sum(row["reward"] for row in disturbed.reward_trace) == disturbed.completed[-1]["return"]


@pytest.mark.parametrize("physical_failure", [False, True])
def test_never_applies_a_scheduled_pulse_on_an_ending_decision(physical_failure):
    with closing(LateralImpulseMonitor(make_env(3 if physical_failure else 1), _FORCED, 17, TARGET_FRAME)) as monitor:
        _, info = reset_at_target(monitor)
        yaw = info["target_yaw_rad"]
        sim = monitor.env._sim
        if physical_failure:
            orientation = bullet.getQuaternionFromEuler((radians(80), 0, yaw))
            _, inertial = bullet.multiplyTransforms((0, 0, 0), orientation, (0, 0, 0), sim._body_to_inertial_pose)
            bullet.resetBasePositionAndOrientation(sim._body, (0, 0, 1), inertial, physicsClientId=sim._client)
        observation, _, terminated, truncated, _ = monitor.step(_ACTION)
        assert (terminated, truncated) == (physical_failure, not physical_failure)
        assert monitor.reward_trace[-1]["research_impulse_applied"] is False
        assert "research_impulse_delta_world_m_s" not in monitor.reward_trace[-1]
        assert monitor.completed[-1]["research_impulse_applied"] is False
        expected = transform_observation(monitor.env._observation(sim.snapshot()), yaw)
        np.testing.assert_array_equal(observation, expected)


def test_episode_sampler_matches_independent_rng_and_pending_checkpoint_reset():
    seed = 42
    with (closing(TargetFrameMonitor(make_env(500))) as plain,
          closing(LateralImpulseMonitor(make_env(500), LATERAL_IMPULSE_TRAINING, seed, TARGET_FRAME)) as disturbed,
          closing(LateralImpulseMonitor(make_env(500), LATERAL_IMPULSE_TRAINING, seed, TARGET_FRAME)) as restored):
        exposure = []
        for episode_index in range(1, 25):
            kwargs = {"seed": 456} if episode_index == 1 else {}
            old_input, old_info = plain.reset(**kwargs)
            new_input, new_info = disturbed.reset(**kwargs)
            np.testing.assert_array_equal(new_input, old_input)
            assert new_info == old_info
            assert disturbed.env.curriculum_state() == plain.env.curriculum_state()
            assert new_info["episode_sample"]["episode_index"] == episode_index

            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, episode_index, 0x4E464C49])))
            expected = None
            if rng.random() < .75:
                decision = int(rng.integers(230, 249))
                sign = 2 * int(rng.integers(2)) - 1
                magnitude = float(rng.uniform(.025, .035))
                yaw = new_info["target_yaw_rad"]
                expected = decision, [-sign * magnitude * sin(yaw), sign * magnitude * cos(yaw), 0.]
                exposure.append(sign)
            else:
                exposure.append(0)
            assert disturbed._impulse == expected
            assert not disturbed._impulse_applied

        assert set(exposure) == {-1, 0, 1}
        restored.env.restore_curriculum(disturbed.env.curriculum_state())
        restored_input, restored_info = restored.reset()
        np.testing.assert_array_equal(restored_input, new_input)
        assert restored_info == new_info and restored._impulse == disturbed._impulse
