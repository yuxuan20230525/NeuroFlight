"""Check the frozen target-state feedback rule and DIRECT scoring boundaries."""

from contextlib import closing

import numpy as np
import pytest

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal_v2 import PositionYawEnv
from scripts.stable_reward_target_frame import TARGET_FRAME, TargetFrameMonitor
from scripts.stable_reward_taper_monitor import (
    STATE_FEEDBACK_TAPER, StateFeedbackMonitor, taper_policy_observation,
)


def sample(position=.005, speed=.01, *, dtype=np.float32):
    observation = np.zeros(19, dtype=dtype)
    observation[0], observation[6], observation[7], observation[18] = position, 1, speed, 1
    observation[10:13] = (.04, -.02, .05)
    return observation


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("position,speed,gain", [(.005, .01, .65), (.02, .035, .9125),
                                                  (.031, .01, 1.), (.005, .051, 1.)])
def test_taper_scales_only_roll_and_pitch_as_replayed(dtype, position, speed, gain):
    original = sample(position, speed, dtype=dtype)
    before = original.copy()
    adapted = taper_policy_observation(original)
    assert adapted.dtype == original.dtype
    np.testing.assert_array_equal(original, before)
    np.testing.assert_array_equal(adapted[[*range(10), *range(12, 19)]], original[[*range(10), *range(12, 19)]])
    np.testing.assert_allclose(adapted[10:12], original[10:12] * gain, atol=2e-9, rtol=1e-7)


def _world_info(info):
    if "episode" not in info:
        return info
    return {**info, "episode": {key: val for key, val in info["episode"].items() if key != "t"}}


def test_direct_monitor_keeps_truth_and_records_actual_pre_action_input():
    configuration = resolve_pair()
    task = {"max_episode_steps": 3, "success": {"hold_s": .02}, "scoring": {}}
    options = {"initial_position_m": [0., 0., 1.], "target_position_m": [.005, 0., 1.],
               "target_yaw_rad": .45, "initial_linear_velocity_world_m_s": [.01, 0., 0.]}
    action = np.asarray([.006, 0., -.006, 0.], dtype=np.float32)
    with (closing(TargetFrameMonitor(PositionYawEnv(configuration=configuration, task=task), TARGET_FRAME)) as plain,
          closing(StateFeedbackMonitor(PositionYawEnv(configuration=configuration, task=task))) as adapted):
        previous_frame, ref_info = plain.reset(seed=456, options=options)
        previous_policy, info = adapted.reset(seed=456, options=options)
        assert info == ref_info
        np.testing.assert_array_equal(previous_policy, taper_policy_observation(previous_frame))
        for step in range(1, 4):
            framed, base_reward, base_terminated, base_truncated, baseline = plain.step(action)
            policy, reward, terminated, truncated, actual = adapted.step(action)
            assert (reward, terminated, truncated) == (base_reward, base_terminated, base_truncated)
            assert _world_info(actual) == _world_info(baseline)
            assert adapted.env._sim.snapshot() == plain.env._sim.snapshot()
            np.testing.assert_array_equal(policy, taper_policy_observation(framed))
            trace = adapted.reward_trace[-1]
            baseline_trace = plain.reward_trace[-1]
            assert trace["research_feedback_body_rate_rad_s"] == framed[10:13].tolist()
            assert trace["research_feedback_gain_after_step"] == .65
            assert trace["research_feedback_position_norm_m"] == float(np.linalg.norm(framed[:3]))
            assert trace["research_feedback_speed_norm_m_s"] == float(np.linalg.norm(framed[7:10]))
            if step in (1, 3):
                assert trace["research_world_observation"] == baseline_trace["research_world_observation"]
                assert trace["research_framed_observation"] == baseline_trace["research_policy_observation"]
                assert trace["research_framed_observation"] == previous_frame.tolist()
                assert trace["research_policy_observation"] == previous_policy.tolist()
                assert trace["research_state_feedback_gain"] == .65
                if step == 3:
                    assert np.any(previous_frame[10:12] != previous_policy[10:12])
            else:
                assert set(trace) - set(baseline_trace) == {
                    "research_feedback_body_rate_rad_s", "research_feedback_gain_after_step",
                    "research_feedback_position_norm_m", "research_feedback_speed_norm_m_s",
                }
                assert {key: trace[key] for key in baseline_trace} == baseline_trace
            previous_frame, previous_policy = framed, policy
        assert truncated and not terminated
        assert adapted.completed == plain.completed
        assert adapted.opened == plain.opened


def test_taper_rejects_invalid_policy_inputs_and_contract():
    with pytest.raises(ValueError, match="specification"):
        taper_policy_observation(sample(), {**STATE_FEEDBACK_TAPER, "min_gain": .75})
    with pytest.raises(ValueError, match="finite position–yaw observation"):
        taper_policy_observation(np.full(19, np.nan))
