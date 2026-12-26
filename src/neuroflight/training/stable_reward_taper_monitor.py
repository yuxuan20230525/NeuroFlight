"""Taper roll and pitch rate feedback near the target in DIRECT studies."""

import numpy as np

from neuroflight.envs.goal_v2 import OBSERVATION_DIMENSION

from .stable_reward_target_frame import TARGET_FRAME, TargetFrameMonitor


STATE_FEEDBACK_TAPER = {
    "version": "state-feedback-taper-v1",
    "min_gain": .65,
    "position_m": [.01, .03],
    "speed_m_s": [.02, .05],
}


def _validate_specification(specification):
    if not isinstance(specification, dict) or specification != STATE_FEEDBACK_TAPER:
        raise ValueError("Unknown state feedback taper specification.")


def _smoothstep(value):
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def _taper(observation):
    position = np.linalg.norm(observation[:3])
    speed = np.linalg.norm(observation[7:10])
    # Keep the explicit widths from the validated replay and its floating-point order.
    activation = _smoothstep((.03 - position) / .02) * _smoothstep((.05 - speed) / .03)
    gain = 1.0 - (1.0 - .65) * activation
    if gain == 1.0:
        return observation, gain, float(position), float(speed)
    tapered = observation.copy()
    tapered[10:12] *= gain
    return tapered, gain, float(position), float(speed)


def taper_policy_observation(observation, specification=STATE_FEEDBACK_TAPER):
    """Apply the frozen feedback rule to a target-frame position–yaw observation."""
    _validate_specification(specification)
    if (not isinstance(observation, np.ndarray) or observation.shape != (OBSERVATION_DIMENSION,)
            or not np.issubdtype(observation.dtype, np.floating) or not np.isfinite(observation).all()):
        raise ValueError("State feedback taper requires a finite position–yaw observation.")
    return _taper(observation)[0]


class StateFeedbackMonitor(TargetFrameMonitor):
    """Adapt the actor and critic input, keeping the reward and gates on physical truth."""

    def __init__(self, env, frame_spec=TARGET_FRAME, specification=STATE_FEEDBACK_TAPER):
        _validate_specification(specification)
        super().__init__(env, frame_spec)
        self._previous_feedback = None

    def reset(self, **kwargs):
        framed, info = super().reset(**kwargs)
        self._previous_feedback = _taper(framed)
        return self._previous_feedback[0], info

    def step(self, action):
        trace_count = len(self.reward_trace)
        framed, reward, terminated, truncated, info = super().step(action)
        if len(self.reward_trace) != trace_count + 1:
            raise RuntimeError("State feedback research requires a scored position–yaw trace.")
        trace = self.reward_trace[-1]
        if info["decision_step"] in (1, 250) or terminated or truncated:
            policy_input, gain, _, _ = self._previous_feedback
            trace["research_framed_observation"] = trace["research_policy_observation"]
            trace["research_policy_observation"] = policy_input.tolist()
            trace["research_state_feedback_gain"] = gain
        self._previous_feedback = _taper(framed)
        policy, gain, position, speed = self._previous_feedback
        trace["research_feedback_body_rate_rad_s"] = framed[10:13].tolist()
        trace["research_feedback_gain_after_step"] = gain
        trace["research_feedback_position_norm_m"] = position
        trace["research_feedback_speed_norm_m_s"] = speed
        return policy, reward, terminated, truncated, info
