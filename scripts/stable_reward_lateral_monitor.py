"""Apply a seeded lateral velocity disturbance in the research target frame."""

from math import cos, isfinite, sin

import numpy as np
import pybullet as bullet

if __package__:
    from .stable_reward_target_frame import TargetFrameMonitor, _rotate_observation
else:
    from stable_reward_target_frame import TargetFrameMonitor, _rotate_observation


LATERAL_IMPULSE_TRAINING = {
    "version": "lateral-recovery-impulse-v1",
    "probability": .75,
    "earliest_decision": 230,
    "latest_decision": 248,
    "min_delta_v_m_s": .025,
    "max_delta_v_m_s": .035,
    "axis": "target_heading_lateral",
}


class LateralImpulseMonitor(TargetFrameMonitor):
    """Change the next action's input after the disturbance step has been scored."""

    def __init__(self, env, specification, seed, frame_spec):
        super().__init__(env, frame_spec)
        if (not isinstance(specification, dict) or specification.keys() != LATERAL_IMPULSE_TRAINING.keys()
                or specification["version"] != LATERAL_IMPULSE_TRAINING["version"]
                or specification["axis"] != LATERAL_IMPULSE_TRAINING["axis"]):
            raise ValueError("Unknown lateral research impulse specification.")
        if type(seed) is not int or seed < 0:
            raise ValueError("The lateral impulse seed must be a nonnegative integer.")
        probability = specification["probability"]
        if type(probability) not in (int, float) or not 0 <= probability <= 1:
            raise ValueError("The lateral impulse probability must be in [0, 1].")
        earliest, latest = (specification[key] for key in ("earliest_decision", "latest_decision"))
        if type(earliest) is not int or type(latest) is not int or not 1 <= earliest <= latest:
            raise ValueError("Lateral impulse decisions must be positive integers in increasing order.")
        minimum, maximum = (specification[key] for key in ("min_delta_v_m_s", "max_delta_v_m_s"))
        if (any(type(value) not in (int, float) or not isfinite(value) for value in (minimum, maximum))
                or not 0 < minimum <= maximum):
            raise ValueError("Lateral impulse magnitude bounds must be finite positive numbers in increasing order.")
        self._seed = seed
        self._probability = probability
        self._decisions = earliest, latest + 1
        self._magnitudes = minimum, maximum
        self._impulse = None
        self._impulse_applied = False

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        if self.current_episode is None:
            raise RuntimeError("Lateral impulse training requires an environment with v2 episode samples.")
        episode_index = self.current_episode["episode_index"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self._seed, episode_index, 0x4E464C49])))
        self._impulse = None
        self._impulse_applied = False
        if rng.random() < self._probability:
            decision = int(rng.integers(*self._decisions))
            sign = 2 * int(rng.integers(2)) - 1
            magnitude = float(rng.uniform(*self._magnitudes))
            yaw = self._frame_target_yaw_rad
            self._impulse = decision, [-(sign * magnitude) * sin(yaw), (sign * magnitude) * cos(yaw), 0.0]
        return observation, info

    def step(self, action):
        trace_count = len(self.reward_trace)
        observation, reward, terminated, truncated, info = super().step(action)
        if len(self.reward_trace) != trace_count + 1:
            raise RuntimeError("Lateral impulse training requires a scored position–yaw trace.")
        trace = self.reward_trace[-1]
        trace["research_impulse_applied"] = False
        if not (terminated or truncated) and self._impulse and info["decision_step"] == self._impulse[0]:
            delta = self._impulse[1]
            simulation = self.env._sim
            client = simulation._open_client()
            linear, angular = bullet.getBaseVelocity(simulation._body, physicsClientId=client)
            after = [velocity + change for velocity, change in zip(linear, delta, strict=True)]
            bullet.resetBaseVelocity(simulation._body, linearVelocity=after, angularVelocity=angular,
                                     physicsClientId=client)
            state = simulation.snapshot()
            world = self.env._observation(state)
            observation = _rotate_observation(world, self._frame_target_yaw_rad, self._anchor_yaw_rad)
            self._previous_observations = world, observation
            self._impulse = None
            self._impulse_applied = True
            trace.update(
                research_impulse_applied=True,
                research_impulse_delta_world_m_s=delta,
                research_impulse_velocity_before_world_m_s=list(linear),
                research_impulse_velocity_after_world_m_s=list(state.linear_velocity_world),
            )
        if terminated or truncated:
            self.completed[-1]["research_impulse_applied"] = self._impulse_applied
        return observation, reward, terminated, truncated, info
