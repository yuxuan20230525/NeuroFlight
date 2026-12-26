"""Express research PPO inputs in a fixed frame aligned with each target yaw."""

from math import cos, isfinite, pi, sin

import numpy as np

from neuroflight.envs.goal_v2 import OBSERVATION_DIMENSION, PositionYawEnv, wrap_to_pi
from neuroflight.training.managed import _EpisodeMonitor


TARGET_FRAME = {"version": "target-yaw-fixed-frame-v1", "anchor_yaw_rad": .24}


def _anchor_yaw(spec):
    if (not isinstance(spec, dict) or spec.keys() != TARGET_FRAME.keys()
            or spec["version"] != TARGET_FRAME["version"]):
        raise ValueError("Unknown target yaw frame specification.")
    anchor = spec["anchor_yaw_rad"]
    if type(anchor) not in (float, int) or not -pi <= anchor < pi:
        raise ValueError("The anchor yaw must be in [-π, π) radians.")
    return float(anchor)


def transform_observation(observation, target_yaw_rad, spec=TARGET_FRAME):
    """Rotate world vectors and attitude, keeping body FLU observations unchanged."""
    return _rotate_observation(observation, target_yaw_rad, _anchor_yaw(spec))


def _rotate_observation(observation, target_yaw_rad, anchor_yaw_rad):
    if (not isinstance(observation, np.ndarray) or observation.shape != (OBSERVATION_DIMENSION,)
            or not np.issubdtype(observation.dtype, np.floating) or not np.isfinite(observation).all()):
        raise ValueError("The target yaw frame requires a finite position–yaw observation.")
    if not isfinite(target_yaw_rad):
        raise ValueError("The target yaw must be finite.")
    angle = wrap_to_pi(anchor_yaw_rad - wrap_to_pi(target_yaw_rad))
    if angle == 0.0:
        return observation

    rotated = observation.copy()
    c, s = cos(angle), sin(angle)
    # World-frame position error and linear velocity occupy 0:3 and 7:10.
    for start in (0, 7):
        x, y = map(float, observation[start:start + 2])
        rotated[start:start + 2] = c * x - s * y, s * x + c * y

    # Left-multiply the body-to-world xyzw quaternion by the frame rotation.
    c, s = cos(angle / 2), sin(angle / 2)
    x, y, z, w = map(float, observation[3:7])
    attitude = np.array((c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z))
    norm = np.linalg.norm(attitude)
    if norm == 0.0:
        raise ValueError("The observation attitude quaternion must be nonzero.")
    attitude /= norm
    if next(value for value in (attitude[3], *attitude[:3]) if value != 0.0) < 0.0:
        attitude = -attitude
    rotated[3:7] = attitude
    return rotated


class TargetFrameMonitor(_EpisodeMonitor):
    """Transform learner inputs only, leaving scoring and telemetry in world coordinates."""

    def __init__(self, env, spec=TARGET_FRAME):
        super().__init__(env)
        if not isinstance(env, PositionYawEnv) or env._sim._gui:
            raise ValueError("A fixed target yaw frame requires a position–yaw PyBullet DIRECT environment.")
        self._anchor_yaw_rad = _anchor_yaw(spec)
        self._frame_target_yaw_rad = self._anchor_yaw_rad
        self._previous_observations = None

    @property
    def max_episode_steps(self):
        return self.env.max_episode_steps

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self._frame_target_yaw_rad = info["target_yaw_rad"]
        transformed = _rotate_observation(observation, self._frame_target_yaw_rad, self._anchor_yaw_rad)
        self._previous_observations = observation, transformed
        return transformed, info

    def step(self, action):
        trace_count = len(self.reward_trace)
        observation, reward, terminated, truncated, info = super().step(action)
        transformed = _rotate_observation(observation, self._frame_target_yaw_rad, self._anchor_yaw_rad)
        if info["decision_step"] in (1, 250) or terminated or truncated:
            if len(self.reward_trace) != trace_count + 1:
                raise RuntimeError("Training frames require a scored position–yaw trace.")
            # The action responds to the previous decision's observation, or to reset at decision one.
            world_input, policy_input = self._previous_observations
            self.reward_trace[-1].update(
                research_target_yaw_rad=self._frame_target_yaw_rad,
                research_world_observation=world_input.tolist(),
                research_policy_observation=policy_input.tolist(),
            )
        self._previous_observations = observation, transformed
        return transformed, reward, terminated, truncated, info
