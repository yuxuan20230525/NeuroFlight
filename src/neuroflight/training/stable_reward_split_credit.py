"""Research PPO with separate base and finite-horizon terminal bonus credit."""

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import DummyVecEnv

from neuroflight.envs.goal_v2 import OBSERVATION_DIMENSION, PositionYawEnv

from .stable_reward_scheduled_ppo import ScheduledPPO


SPLIT_BONUS_CREDIT = {
    "version": "finite-horizon-split-bonus-v1",
    "phase_bin_steps": 25,
    "sample_stride_steps": 5,
    "prior_count": 5,
}
UNDISCOUNTED_SPLIT_BONUS_CREDIT = {
    **SPLIT_BONUS_CREDIT,
    "version": "finite-horizon-split-bonus-undiscounted-v1",
    "bonus_gamma": 1.0,
}
_POSITION_BINS_M = (.005, .01, .02)
_ANGULAR_SPEED_BINS_RAD_S = (.0005, .001, .003, .01)
_STREAK_BINS_STEPS = (0, 10, 25, 50)
_FIRST_START_BINS_STEPS = (-1, 250, 300, 350, 400, 450)


def _validate_spec(spec):
    if isinstance(spec, dict):
        for supported in (SPLIT_BONUS_CREDIT, UNDISCOUNTED_SPLIT_BONUS_CREDIT):
            if spec == supported and all(type(spec[key]) is type(value) for key, value in supported.items()):
                return
    raise ValueError("Unknown finite-horizon split bonus configuration.")


@dataclass(frozen=True)
class BonusContext:
    decision: int
    streak: int
    first_start: int | None
    position_error_m: float
    angular_speed_rad_s: float

    def keys(self, phase_bin_steps):
        phase = (self.decision // phase_bin_steps,)
        physical = (*phase, bisect_right(_POSITION_BINS_M, self.position_error_m),
                    bisect_right(_ANGULAR_SPEED_BINS_RAD_S, self.angular_speed_rad_s))
        streak = (*physical, bisect_right(_STREAK_BINS_STEPS, self.streak))
        first_start = -1 if self.first_start is None else self.first_start
        return (), phase, physical, streak, (*streak, bisect_right(_FIRST_START_BINS_STEPS, first_start))


@dataclass(frozen=True)
class BonusTransition:
    context: BonusContext
    paid: float
    done: bool


class BonusValueEstimator:
    """Estimate terminal payout from previous complete, scored episodes only."""

    def __init__(self, horizon, hold, early_max, hover_max, spec=SPLIT_BONUS_CREDIT):
        _validate_spec(spec)
        self.horizon, self.hold = horizon, hold
        self.early_max, self.hover_max = early_max, hover_max
        self.max_payout = self.early_max + self.hover_max
        self.phase_bin_steps = spec["phase_bin_steps"]
        self.sample_stride_steps = spec["sample_stride_steps"]
        self.prior_count = spec["prior_count"]
        self.completed_episodes = 0
        self._groups = ({}, {}, {}, {}, {})

    def _maximum_payout(self, context):
        remaining = self.horizon - context.decision
        if remaining <= 0 or context.streak + remaining < self.hold:
            return 0.0
        earliest_start = context.first_start
        if earliest_start is None:
            earliest_start = context.decision - context.streak
        return (
            self.early_max * ((self.horizon - earliest_start) / self.horizon)
            + self.hover_max * ((context.streak + remaining) / self.horizon)
        )

    def predict(self, context, gamma):
        upper_bound = self._maximum_payout(context)
        if upper_bound == 0.0:
            return 0.0
        prediction = 0.0
        for group, key in zip(self._groups, context.keys(self.phase_bin_steps), strict=True):
            if key in group:
                count, total = group[key]
                prior = self.prior_count if key else 0
                prediction = (total + prior * prediction) / (count + prior)
        return gamma ** (self.horizon - context.decision - 1) * min(upper_bound, prediction)

    def fit_completed(self, contexts, paid):
        if not isfinite(paid) or not 0.0 <= paid <= self.max_payout:
            raise ValueError("Completed episode has invalid terminal bonus payout.")
        self.completed_episodes += 1
        for context in contexts:
            if context.decision % self.sample_stride_steps or not self._maximum_payout(context):
                continue
            for group, key in zip(self._groups, context.keys(self.phase_bin_steps), strict=True):
                count, total = group.get(key, (0, 0.0))
                group[key] = count + 1, total + paid

    def snapshot(self):
        groups = [
            [[list(key), count, total] for key, (count, total) in sorted(group.items())]
            for group in self._groups
        ]
        return {"completed_episodes": self.completed_episodes, "groups": groups}

    def restore(self, state):
        completed = state["completed_episodes"]
        groups = state["groups"]
        if type(completed) is not int or completed < 0 or len(groups) != len(self._groups):
            raise ValueError("Invalid split bonus estimator snapshot.")
        restored = []
        for width, rows in zip((0, 1, 3, 4, 5), groups, strict=True):
            group = {}
            for coordinates, count, total in rows:
                key = tuple(coordinates)
                if (len(key) != width or any(type(i) is not int or i < 0 for i in key) or key in group
                        or type(count) is not int or count <= 0 or not isfinite(total)
                        or not 0 <= total <= self.max_payout * count):
                    raise ValueError("Invalid split bonus estimator group.")
                group[key] = count, total
            restored.append(group)
        self.completed_episodes = completed
        self._groups = tuple(restored)


def bonus_advantages(transitions, last_context, estimator, gamma):
    """Compute lambda-one advantages, ending bonus continuation on every episode end."""
    result = np.empty(len(transitions), dtype=np.float32)
    continuation = 0.0 if last_context is None else estimator.predict(last_context, gamma)
    for index in range(len(transitions) - 1, -1, -1):
        sample = transitions[index]
        continuation = sample.paid + (0.0 if sample.done else gamma * continuation)
        result[index] = continuation - estimator.predict(sample.context, gamma)
    return result


class SplitBonusMonitor(gym.Wrapper):
    """Record the actual pre-action state without changing observations, rewards or flags."""

    def __init__(self, monitor, spec=SPLIT_BONUS_CREDIT):
        super().__init__(monitor)
        physics = monitor.unwrapped
        if not isinstance(physics, PositionYawEnv) or physics._sim._gui or physics._scoring is None:
            raise ValueError("Split bonus credit requires scored position–yaw PyBullet DIRECT episodes.")
        scoring = physics._scoring
        self.physics = physics
        self.estimator = BonusValueEstimator(physics.max_episode_steps, physics._hold_steps,
                                             scoring["early_arrival_max"], scoring["sustained_hover_max"], spec)
        self.specification = dict(spec)
        self.context = None
        self._episode = []
        self.transitions = []
        self.completed = []
        self.collecting = False

    def _context(self, observation):
        if observation.shape != (OBSERVATION_DIMENSION,) or not np.isfinite(observation).all():
            raise ValueError("Split bonus credit needs a finite 19-dimensional pre-action observation.")
        state = self.physics
        return BonusContext(
            state._decision, state._joint_streak, state._first_stable_start_step,
            float(np.linalg.norm(observation[:3])), float(np.linalg.norm(observation[10:13])),
        )

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._episode = []
        if self.estimator.max_payout:
            self.context = self._context(observation)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.estimator.max_payout:
            done = terminated or truncated
            components = info["reward_components"]
            paid = components["early_arrival"] + components["sustained_hover"]
            if not isfinite(paid) or paid < 0 or paid > self.estimator.max_payout or (paid and not truncated):
                raise ValueError("Unexpected position–yaw terminal bonus during split credit collection.")
            self._episode.append(self.context)
            if self.collecting:
                self.transitions.append(BonusTransition(self.context, paid, done))
                if done:
                    self.completed.append((self._episode, paid))
            self.context = None if done else self._context(observation)
        return observation, reward, terminated, truncated, info


class SplitBonusPPO(ScheduledPPO):
    """Optimize combined advantages while the original PPO critic fits base returns."""

    def __init__(self, policy, env, *, split_credit=SPLIT_BONUS_CREDIT, **kwargs):
        _validate_spec(split_credit)
        self.split_credit_spec = dict(split_credit)
        self.split_credit_state = None
        self._split_restore_pending = True
        self._split_metrics = {}
        super().__init__(policy, env, **kwargs)
        if isinstance(env, DummyVecEnv) and env.num_envs == 1 and isinstance(env.envs[0], SplitBonusMonitor):
            self.split_credit_state = env.envs[0].estimator.snapshot()

    def _setup_model(self):
        _validate_spec(self.split_credit_spec)
        if self.gae_lambda != 1.0:
            raise ValueError("Split bonus credit requires gae_lambda=1.")
        super()._setup_model()

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "_split_restore_pending", "_split_metrics"]

    def restore_bonus_state(self, state):
        """Install validated JSON history before the next on-policy rollout."""
        self.split_credit_state = state
        self._split_restore_pending = True

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        if not isinstance(env, DummyVecEnv) or env.num_envs != 1 or not isinstance(env.envs[0], SplitBonusMonitor):
            raise ValueError("Split bonus credit needs one monitored environment in DummyVecEnv.")
        monitor = env.envs[0]
        if monitor.specification != self.split_credit_spec:
            raise ValueError("Split bonus model and environment specifications differ.")
        estimator = monitor.estimator
        if self._split_restore_pending:
            if self.split_credit_state is not None:
                estimator.restore(self.split_credit_state)
            self.split_credit_state = estimator.snapshot()
            self._split_restore_pending = False
        if not estimator.max_payout:
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)

        monitor.transitions.clear()
        monitor.completed.clear()
        monitor.collecting = True
        try:
            collected = super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
            if not collected:
                return False
            self._split_returns(rollout_buffer, monitor)
            return True
        finally:
            monitor.collecting = False
            monitor.transitions.clear()
            monitor.completed.clear()

    def _split_returns(self, buffer, monitor):
        transitions = monitor.transitions
        if len(transitions) != buffer.buffer_size:
            raise RuntimeError("The split bonus trace did not match the PPO rollout.")
        dones = np.asarray([sample.done for sample in transitions], dtype=bool)
        expected_dones = np.r_[buffer.episode_starts[1:, 0].astype(bool), self._last_episode_starts[0]]
        if not np.array_equal(dones, expected_dones) or any(
            sample.context.decision != phase for sample, phase in zip(transitions, buffer.episode_steps[:, 0], strict=True)
        ):
            raise RuntimeError("Split bonus trace uses a different episode boundary or decision than PPO.")

        paid = np.asarray([sample.paid for sample in transitions], dtype=np.float32)
        if paid.any():
            buffer.rewards[:, 0] -= paid
            with torch.no_grad():
                last_values = self.policy.predict_values(obs_as_tensor(self._last_obs, self.device))
            # Stock collection has already added timeout bootstraps for the base value function.
            buffer.compute_returns_and_advantage(last_values, self._last_episode_starts)
        estimator = monitor.estimator
        last_context = None if dones[-1] else monitor.context
        # The legacy split-credit variant inherits PPO gamma. An explicit override
        # only affects the add-on advantage and its estimate at rollout cutoffs.
        bonus_gamma = self.split_credit_spec.get("bonus_gamma", self.gamma)
        bonus = bonus_advantages(transitions, last_context, estimator, bonus_gamma)
        buffer.advantages[:, 0] += bonus
        self._split_metrics = {
            "split_bonus_fit_episodes_before_rollout": estimator.completed_episodes,
            "split_bonus_paid_total": float(paid.sum()),
            "split_bonus_advantage_mean_abs": float(np.abs(bonus).mean()),
            "split_bonus_rollout_bootstrap": 0.0 if last_context is None else estimator.predict(last_context, bonus_gamma),
        }
        # No context from the present rollout can change its own nuisance prediction.
        for contexts, payout in monitor.completed:
            estimator.fit_completed(contexts, payout)
        self.split_credit_state = estimator.snapshot()

    def train(self):
        super().train()
        for key, value in self._split_metrics.items():
            self.logger.record(f"train/{key}", value)
