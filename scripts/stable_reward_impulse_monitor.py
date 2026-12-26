"""Add a reproducible horizontal velocity disturbance to research training."""

from math import isfinite

import numpy as np
import pybullet as bullet

from neuroflight.training.managed import _EpisodeMonitor


IMPULSE_TRAINING = {
    "version": "horizontal-recovery-impulse-v1",
    "probability": .5,
    "earliest_decision": 200,
    "latest_decision": 275,
    "min_delta_v_m_s": .02,
    "max_delta_v_m_s": .035,
    "directions": [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
}


class ImpulseTrainingMonitor(_EpisodeMonitor):
    """Disturb the next observation while preserving the sampled step's score."""

    def __init__(self, env, specification, seed):
        super().__init__(env)
        if env._sim._gui:
            raise ValueError("Impulse training requires a PyBullet DIRECT environment.")
        if specification.keys() != IMPULSE_TRAINING.keys() or specification["version"] != IMPULSE_TRAINING["version"]:
            raise ValueError("Unknown horizontal training impulse specification.")
        if type(seed) is not int or seed < 0:
            raise ValueError("The training impulse seed must be a nonnegative integer.")
        probability = specification["probability"]
        if type(probability) not in (int, float) or not 0 <= probability <= 1:
            raise ValueError("The training impulse probability must be in [0, 1].")
        earliest, latest = (specification[key] for key in ("earliest_decision", "latest_decision"))
        if type(earliest) is not int or type(latest) is not int or not 1 <= earliest <= latest:
            raise ValueError("Training impulse decisions must be positive integers in increasing order.")
        minimum, maximum = (specification[key] for key in ("min_delta_v_m_s", "max_delta_v_m_s"))
        if any(type(value) not in (int, float) or not isfinite(value) for value in (minimum, maximum)) or not 0 < minimum <= maximum:
            raise ValueError("The training impulse magnitude bounds must be finite positive numbers in increasing order.")
        directions = specification["directions"]
        if not isinstance(directions, list) or not directions or any(axis not in IMPULSE_TRAINING["directions"] for axis in directions):
            raise ValueError("Training impulse directions must be horizontal unit axes.")
        self._seed = seed
        self._probability = probability
        self._decisions = earliest, latest + 1
        self._magnitudes = minimum, maximum
        self._directions = tuple(tuple(axis) for axis in directions)
        self._impulse = None
        self._impulse_applied = False

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        if self.current_episode is None:
            raise RuntimeError("Training impulses require an environment with v2 episode samples.")
        episode_index = self.current_episode["episode_index"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self._seed, episode_index, 0x4E464952])))
        self._impulse = None
        self._impulse_applied = False
        if rng.random() < self._probability:
            decision = int(rng.integers(*self._decisions))
            direction = self._directions[rng.integers(len(self._directions))]
            magnitude = float(rng.uniform(*self._magnitudes))
            self._impulse = decision, [component * magnitude for component in direction]
        return observation, info

    def step(self, action):
        trace_count = len(self.reward_trace)
        observation, reward, terminated, truncated, info = super().step(action)
        if len(self.reward_trace) != trace_count + 1:
            raise RuntimeError("Training impulses require a scored position–yaw trace.")
        trace = self.reward_trace[-1]
        trace["research_impulse_applied"] = False
        if not (terminated or truncated) and self._impulse and info["decision_step"] == self._impulse[0]:
            delta = self._impulse[1]
            simulation = self.env._sim
            client = simulation._open_client()
            linear, angular = bullet.getBaseVelocity(simulation._body, physicsClientId=client)
            after = [velocity + change for velocity, change in zip(linear, delta, strict=True)]
            bullet.resetBaseVelocity(simulation._body, linearVelocity=after,
                                     angularVelocity=angular, physicsClientId=client)
            state = simulation.snapshot()
            observation = self.env._observation(state)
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
