"""Isolate an angular-rate learning signal from scores in PyBullet research runs."""

from math import expm1, hypot, isfinite

from neuroflight.training.managed import _EpisodeMonitor


ANGULAR_SHAPING = {
    "version": "near-target-transverse-rate-v1",
    "beta": .0005,
    "rate_threshold_rad_s": .001,
    "rate_scale_rad_s": .001,
    "full_within_m": .01,
    "fade_to_m": .03,
}
LATE_ANGULAR_SHAPING = {
    **ANGULAR_SHAPING,
    "version": "near-target-late-transverse-rate-v1",
    "beta": .003,
    "rate_scale_rad_s": .003,
    "zero_through_step": 250,
    "full_from_step": 300,
}


def _smoothstep(fraction):
    fraction = max(0.0, min(1.0, fraction))
    return fraction * fraction * (3 - 2 * fraction)


class AngularSignalMonitor(_EpisodeMonitor):
    """Apply a bounded learner-only penalty using post-step SI/FLU telemetry."""

    def __init__(self, env, shaping):
        super().__init__(env)
        version = shaping.get("version")
        late = version == LATE_ANGULAR_SHAPING["version"]
        schema = LATE_ANGULAR_SHAPING if late else ANGULAR_SHAPING
        if shaping.keys() != schema.keys() or version != schema["version"]:
            raise ValueError("Unknown near-target angular learning signal specification.")
        for key in ANGULAR_SHAPING.keys() - {"version"}:
            value = shaping[key]
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number.")
        self._beta = shaping["beta"]
        self._rate_threshold = shaping["rate_threshold_rad_s"]
        self._rate_scale = shaping["rate_scale_rad_s"]
        self._full_distance = shaping["full_within_m"]
        self._fade_distance = shaping["fade_to_m"]
        if self._rate_scale == 0 or self._fade_distance <= self._full_distance:
            raise ValueError("The angular rate scale and spatial fade width must be positive.")
        self._phase_steps = None
        if late:
            zero_step = shaping["zero_through_step"]
            full_step = shaping["full_from_step"]
            if type(zero_step) is not int or type(full_step) is not int or not 0 <= zero_step < full_step:
                raise ValueError("Angular phase steps must be nonnegative integers in increasing order.")
            self._phase_steps = (zero_step, full_step)
        self._cost_sum = 0.0
        self._learning_return = 0.0

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self._cost_sum = 0.0
        self._learning_return = 0.0
        return observation, info

    def _angular_cost(self, rate, distance, phase=0):
        spatial_gate = _smoothstep((self._fade_distance - distance) / (self._fade_distance - self._full_distance))
        excess = max(rate - self._rate_threshold, 0.0) / self._rate_scale
        cost = self._beta * spatial_gate * -expm1(-excess * excess)
        if self._phase_steps is None:
            return cost
        zero_step, full_step = self._phase_steps
        return cost * _smoothstep((phase - zero_step) / (full_step - zero_step))

    def step(self, action):
        trace_count = len(self.reward_trace)
        observation, reward, terminated, truncated, info = super().step(action)
        if len(self.reward_trace) != trace_count + 1:
            raise RuntimeError("The angular learning signal requires a scored position–yaw trace.")
        p, q, _ = info["angular_velocity_body"]
        rate = hypot(p, q)
        distance = float(info["position_error_m"])
        if not isfinite(rate) or not isfinite(distance) or distance < 0:
            raise RuntimeError("The simulator emitted invalid angular learning telemetry.")
        cost = 0.0 if terminated else self._angular_cost(rate, distance, info["decision_step"] - 1)
        learning_reward = reward - cost
        self.reward_trace[-1].update(
            research_position_error_m=distance, research_angular_rate_xy_rad_s=rate,
            research_angular_cost=cost, research_learning_reward=learning_reward,
        )
        self._cost_sum += cost
        self._learning_return += learning_reward
        if terminated or truncated:
            self.completed[-1].update(
                research_angular_cost_sum=self._cost_sum, research_learning_return=self._learning_return,
            )
        return observation, learning_reward, terminated, truncated, info
