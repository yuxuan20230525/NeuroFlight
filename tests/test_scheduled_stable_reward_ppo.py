"""Keep the experimental PPO likelihood and Gymnasium boundaries reproducible."""

from contextlib import closing

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from neuroflight.training.managed import _training_threads
from scripts.stable_reward_scheduled_ppo import EXPLORATION_SCHEDULE, ScheduledPPO, std_multipliers


class _HorizonEnvironment(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)

    def __init__(self, horizon, timeout):
        self.horizon = horizon
        self.timeout = timeout

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_index = 0
        return np.zeros(3, dtype=np.float32), {}

    def step(self, action):
        self.step_index += 1
        done = self.step_index == self.horizon
        observation = np.asarray([action[0], action[1], self.step_index / 1000], dtype=np.float32)
        return observation, 1.0, done and not self.timeout, done and self.timeout, {}


def test_scheduled_exploration_knots():
    scale = std_multipliers(np.arange(501))
    assert EXPLORATION_SCHEDULE == {
        "version": "episode-gaussian-linear-v1", "start_step": 100, "end_step": 250, "end_multiplier": 1 / 64,
    }
    assert np.all(scale[:101] == 1.0)
    assert np.all(np.diff(scale[100:251]) < 0)
    assert scale[175] == pytest.approx((1 + 1 / 64) / 2)
    assert np.all(scale[250:] == 1 / 64)


def test_scheduled_ppo_replays_the_likelihood_and_keeps_sb3_timeout_bootstrapping():
    horizon_steps = np.asarray([301, 118])
    environments = [lambda: _HorizonEnvironment(301, True), lambda: _HorizonEnvironment(118, False)]
    options = {"n_steps": 192, "batch_size": 32, "n_epochs": 1, "seed": 42, "device": "cpu"}
    with _training_threads(1), closing(DummyVecEnv(environments)) as env:
        model = ScheduledPPO("MlpPolicy", env, **options)
        with torch.no_grad():
            model.policy.value_net.weight.zero_()
            model.policy.value_net.bias.fill_(0.25)
        _, callback = model._setup_learn(768)
        buffer = model.rollout_buffer
        assert model.collect_rollouts(env, callback, buffer, 192)
        assert model.collect_rollouts(env, callback, buffer, 192)

        phases = np.arange(192, 384)[:, None] % horizon_steps
        assert np.array_equal(buffer.episode_steps, phases)
        assert np.array_equal(buffer.exploration_scales, std_multipliers(phases))
        expected_rewards = np.ones_like(buffer.rewards)
        expected_rewards[301 - 1 - 192, 0] += model.gamma * 0.25
        assert np.array_equal(buffer.rewards, expected_rewards)

        errors = [model._frozen_ratio_error(index) for index in range(buffer.buffer_size)]
        assert max(errors) < 2e-5
        model.train()
        assert model.logger.name_to_value["train/exploration_same_shape_frozen_ratio_error_max"] < 2e-5
        assert model.logger.name_to_value["train/exploration_frozen_ratio_error_max"] < 2e-5

        ordinary = PPO("MlpPolicy", env, **options)
        ordinary.policy.load_state_dict(model.policy.state_dict(), strict=True)
        observation = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
        assert np.array_equal(ordinary.predict(observation, deterministic=True)[0],
                              model.predict(observation, deterministic=True)[0])
