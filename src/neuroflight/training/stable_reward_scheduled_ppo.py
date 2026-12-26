"""Research-only PPO with episode-indexed sampling noise in PyBullet DIRECT studies."""

from contextlib import contextmanager

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


EXPLORATION_SCHEDULE = {
    "version": "episode-gaussian-linear-v1",
    "start_step": 100,
    "end_step": 250,
    "end_multiplier": 1 / 64,
}


def std_multipliers(episode_steps):
    start = EXPLORATION_SCHEDULE["start_step"]
    finish = EXPLORATION_SCHEDULE["end_step"]
    floor = EXPLORATION_SCHEDULE["end_multiplier"]
    progress = np.clip((episode_steps - start) / (finish - start), 0.0, 1.0)
    return (1.0 - (1.0 - floor) * progress).astype(np.float32)


class ScheduledRolloutBuffer(RolloutBuffer):
    """Attach an episode step and its sampling scale to each existing PPO transition."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.next_episode_steps = np.zeros(self.n_envs, dtype=np.int64)

    def reset(self) -> None:
        super().reset()
        self.episode_steps = np.zeros((self.buffer_size, self.n_envs), dtype=np.int64)
        self.exploration_scales = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def record_exploration(self, episode_starts):
        # SB3 supplies starts for the observation being acted on. True and time-limit
        # terminations both reset the vector environment and therefore reset this phase.
        current = np.where(episode_starts, 0, self.next_episode_steps)
        scales = std_multipliers(current)
        self.episode_steps[self.pos] = current
        self.exploration_scales[self.pos] = scales
        self.next_episode_steps = current + 1
        return self.to_torch(scales)

    def get(self, batch_size=None):
        if not self.generator_ready:
            self._flat_exploration_scales = self.swap_and_flatten(self.exploration_scales).flatten()
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds, env=None):
        sample = super()._get_samples(batch_inds, env)
        scales = self.to_torch(self._flat_exploration_scales[batch_inds])
        # Keep the unchanged PPO optimization loop. Only evaluate_actions sees the
        # paired context; no features or observation-space dimensions are added.
        return sample._replace(observations=(sample.observations, scales))


class ScheduledActorCriticPolicy(ActorCriticPolicy):
    _collection_scales = None
    _active_log_scale = None

    @contextmanager
    def _scaled_distribution(self, scales):
        previous = self._active_log_scale
        try:
            self._active_log_scale = scales.log().reshape(-1, 1)
            yield
        finally:
            self._active_log_scale = previous

    def _get_action_dist_from_latent(self, latent_pi):
        if self._active_log_scale is None:
            return super()._get_action_dist_from_latent(latent_pi)
        return self.action_dist.proba_distribution(self.action_net(latent_pi), self.log_std + self._active_log_scale)

    def forward(self, obs, deterministic=False):
        if self._collection_scales is None:
            return super().forward(obs, deterministic)
        with self._scaled_distribution(self._collection_scales()):
            return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        if not isinstance(obs, tuple):
            return super().evaluate_actions(obs, actions)
        observation, scales = obs
        with self._scaled_distribution(scales):
            return super().evaluate_actions(observation, actions)


class ScheduledPPO(PPO):
    """Use the same per-transition Gaussian scale at collection and gradient time."""

    def __init__(self, policy, env, **kwargs):
        if policy not in ("MlpPolicy", ScheduledActorCriticPolicy):
            raise ValueError("Scheduled PPO requires the fully connected policy.")
        if kwargs.get("use_sde") or kwargs.get("rollout_buffer_class") not in (None, ScheduledRolloutBuffer):
            raise ValueError("Scheduled PPO uses its own diagonal Gaussian rollout buffer.")
        super().__init__(ScheduledActorCriticPolicy, env, **{**kwargs, "rollout_buffer_class": ScheduledRolloutBuffer})

    def _setup_model(self) -> None:
        super()._setup_model()
        if (not isinstance(self.observation_space, spaces.Box) or not isinstance(self.action_space, spaces.Box)
                or not isinstance(self.policy.action_dist, DiagGaussianDistribution) or self.policy.squash_output):
            raise ValueError("Scheduled PPO requires Box observations and unsquashed diagonal Gaussian actions.")

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        self.policy._collection_scales = lambda: rollout_buffer.record_exploration(self._last_episode_starts)
        try:
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        finally:
            self.policy._collection_scales = None

    def train(self) -> None:
        buffer = self.rollout_buffer
        start_step, end_step = EXPLORATION_SCHEDULE["start_step"], EXPLORATION_SCHEDULE["end_step"]
        boundary_steps = (0, start_step - 1, start_step, start_step + 1, end_step - 1, end_step, end_step + 1)
        same_shape_indices = np.flatnonzero(np.any(np.isin(buffer.episode_steps, boundary_steps), axis=1))
        same_shape_indices = np.unique(np.r_[0, same_shape_indices, buffer.buffer_size - 1])
        same_shape_ratio_error = max(self._frozen_ratio_error(index) for index in same_shape_indices)
        if same_shape_ratio_error > 2e-5:
            raise RuntimeError(f"Replaying scheduled PPO with the collection batch changed the ratio by {same_shape_ratio_error:g}.")
        observations, actions, old_log_probs, scales = (
            buffer.swap_and_flatten(array) for array in
            (buffer.observations, buffer.actions, buffer.log_probs, buffer.exploration_scales)
        )
        # This audit does not mutate the NumPy sampler or consume Torch random draws.
        frozen_logprob_error = 0.0
        frozen_ratio_error = 0.0
        with torch.no_grad():
            for start in range(0, len(scales), self.batch_size):
                batch = slice(start, start + self.batch_size)
                _, log_probs, _ = self.policy.evaluate_actions(
                    (buffer.to_torch(observations[batch]), buffer.to_torch(scales[batch])),
                    buffer.to_torch(actions[batch]),
                )
                difference = log_probs - buffer.to_torch(old_log_probs[batch]).flatten()
                if not torch.isfinite(difference).all():
                    raise RuntimeError("Nonfinite on-policy likelihood in the scheduled PPO rollout.")
                frozen_logprob_error = max(frozen_logprob_error, difference.abs().max().item())
                frozen_ratio_error = max(frozen_ratio_error, difference.expm1().abs().max().item())
        super().train()
        self.logger.record("train/exploration_same_shape_frozen_ratio_error_max", same_shape_ratio_error)
        self.logger.record("train/exploration_frozen_logprob_error_max", frozen_logprob_error)
        self.logger.record("train/exploration_frozen_ratio_error_max", frozen_ratio_error)
        self.logger.record("train/exploration_sampled_scale_min", float(scales.min()))
        self.logger.record("train/exploration_sampled_scale_max", float(scales.max()))
        self.logger.record("train/exploration_sampled_at_floor", float(np.mean(scales == EXPLORATION_SCHEDULE["end_multiplier"])))

    @torch.no_grad()
    def _frozen_ratio_error(self, index):
        buffer = self.rollout_buffer
        _, log_probs, _ = self.policy.evaluate_actions(
            (buffer.to_torch(buffer.observations[index]), buffer.to_torch(buffer.exploration_scales[index])),
            buffer.to_torch(buffer.actions[index]),
        )
        ratio_error = (log_probs - buffer.to_torch(buffer.log_probs[index])).expm1().abs()
        if not torch.isfinite(ratio_error).all():
            raise RuntimeError("Nonfinite same-shape likelihood in the scheduled PPO rollout.")
        return ratio_error.max().item()
