"""Exercise the research-only fixed observation frame in PyBullet DIRECT."""

from contextlib import closing
from math import cos, pi, sin

import numpy as np
import pybullet as bullet
import pytest

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal_v2 import PositionYawEnv, _yaw, wrap_to_pi
from neuroflight.training.managed import _EpisodeMonitor
from scripts.stable_reward_target_frame import TARGET_FRAME, TargetFrameMonitor, transform_observation


ANCHOR = TARGET_FRAME["anchor_yaw_rad"]
_TASK = {"max_episode_steps": 3, "success": {"hold_s": .02}, "scoring": {}}
_ZERO = np.zeros(4, dtype=np.float32)
_AUDIT_FIELDS = {"research_target_yaw_rad", "research_world_observation", "research_policy_observation"}


def _input(dtype=np.float32, yaw=.53):
    return np.asarray((.1, -.3, .2, *bullet.getQuaternionFromEuler((.1, -.2, yaw)), .2, .3, -.1,
                       .07, .08, .09, .3, .4, .5, .6, sin(.07), cos(.07)), dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_frame_rotation_preserves_z_body_rotors_yaw_error_and_dtype(dtype):
    source = _input(dtype)
    initial = source.copy()
    result = transform_observation(source, ANCHOR - pi / 2)
    assert result.dtype == source.dtype
    np.testing.assert_array_equal(source, initial)
    np.testing.assert_array_equal(result[[2, 9, *range(10, 19)]], source[[2, 9, *range(10, 19)]])
    np.testing.assert_allclose(result[:3], [.3, .1, .2], atol=2e-8)
    np.testing.assert_allclose(result[7:10], [-.3, .2, -.1], atol=2e-8)
    expected = bullet.getQuaternionFromEuler((.1, -.2, .53 + pi / 2))
    np.testing.assert_allclose(result[3:7], expected, atol=6e-8)
    assert transform_observation(source, ANCHOR) is source


def test_representation_is_invariant_to_paired_world_rotations_across_quaternion_wrap():
    source = _input(np.float64, yaw=2.97)
    target = 2.8
    expected = transform_observation(source, target)
    for phi in (-3.12, -.2, .6, 3.0):
        rotated = _input(np.float64, yaw=2.97 + phi)
        if rotated[6] < 0:
            rotated[3:7] *= -1
        for start in (0, 7):
            x, y = source[start:start + 2]
            rotated[start:start + 2] = cos(phi) * x - sin(phi) * y, sin(phi) * x + cos(phi) * y
        result = transform_observation(rotated, wrap_to_pi(target + phi))
        np.testing.assert_allclose(result, expected, atol=2e-15)
        assert result[6] > 0
        assert _yaw(result[3:7]) == pytest.approx(ANCHOR + .17)


def _world_info(info):
    if "episode" not in info:
        return info
    return {**info, "episode": {key: value for key, value in info["episode"].items() if key != "t"}}


def test_monitor_changes_observations_only_and_uses_new_episode_target():
    configuration = resolve_pair()
    with (closing(_EpisodeMonitor(PositionYawEnv(configuration=configuration, task=_TASK))) as plain,
          closing(TargetFrameMonitor(PositionYawEnv(configuration=configuration, task=_TASK))) as adapted):
        for yaw in (.64, -.21, ANCHOR):
            options = {"initial_position_m": [0, 0, 1], "target_position_m": [.1, .05, 1], "target_yaw_rad": yaw,
                       "initial_linear_velocity_world_m_s": [.04, .02, 0]}
            reference, reference_info = plain.reset(seed=456, options=options)
            actual, info = adapted.reset(seed=456, options=options)
            assert info == reference_info
            assert adapted.observation_space.contains(actual)
            np.testing.assert_array_equal(actual, transform_observation(reference, yaw))
            assert adapted.max_episode_steps == plain.env.max_episode_steps == 3
            for step in range(1, adapted.max_episode_steps + 1):
                ref_obs, ref_reward, ref_term, ref_trunc, ref_info = plain.step(_ZERO)
                obs, reward, term, trunc, step_info = adapted.step(_ZERO)
                np.testing.assert_array_equal(obs, transform_observation(ref_obs, yaw))
                assert (reward, term, trunc) == (ref_reward, ref_term, ref_trunc)
                assert _world_info(step_info) == _world_info(ref_info)
                trace = adapted.reward_trace[-1]
                assert {key: value for key, value in trace.items() if key not in _AUDIT_FIELDS} == plain.reward_trace[-1]
                if step == 1 or trunc:
                    assert {key: trace[key] for key in _AUDIT_FIELDS} == {
                        "research_target_yaw_rad": yaw,
                        "research_world_observation": reference.tolist(),
                        "research_policy_observation": actual.tolist(),
                    }
                else:
                    assert not _AUDIT_FIELDS & trace.keys()
                reference, actual = ref_obs, obs
            assert trunc and not term
            assert adapted.completed == plain.completed
            assert adapted.opened == plain.opened


def test_frame_rejects_unknown_spec_and_nonfinite_input():
    with pytest.raises(ValueError, match="specification"):
        transform_observation(_input(), 0, {**TARGET_FRAME, "version": "unknown"})
    with pytest.raises(ValueError, match="anchor yaw"):
        transform_observation(_input(), 0, {**TARGET_FRAME, "anchor_yaw_rad": float("nan")})
    with pytest.raises(ValueError, match="target yaw must be finite"):
        transform_observation(_input(), float("inf"))
    with pytest.raises(ValueError, match="finite position–yaw observation"):
        transform_observation(np.full(19, np.nan, dtype=np.float32), 0)
