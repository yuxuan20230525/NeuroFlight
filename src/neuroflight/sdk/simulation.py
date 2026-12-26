"""Custom-policy probes use the same Gymnasium tasks as the local workbench."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal import GoalConditionedEnv
from neuroflight.training.managed_config import new_v2_task


def make_env(*, goal_task: dict | None = None, goal_task_v2: dict | None = None,
             reference_observation_version: str | None = None,
             vehicle: dict | None = None, scene: dict | None = None) -> GoalConditionedEnv:
    """Create one isolated simulation. Use as a context manager or call close()."""
    if goal_task is not None and goal_task_v2 is not None:
        raise ValueError("请只指定一种任务。")
    if reference_observation_version is not None and (
        not isinstance(goal_task_v2, dict) or "unified" not in goal_task_v2
    ):
        raise ValueError("前视观测需要统一 Actor 任务。")
    configuration = resolve_pair(vehicle, scene)
    if goal_task_v2 is None:
        return GoalConditionedEnv(configuration=configuration, task=goal_task)

    task = new_v2_task(goal_task_v2, algo="ppo")
    if reference_observation_version is None:
        from neuroflight.envs.goal_v2 import PositionYawEnv

        return PositionYawEnv(configuration=configuration, task=task)

    from neuroflight.training.reference_ablation_env import make_position_yaw_environment

    return make_position_yaw_environment(
        configuration=configuration, task=task,
        config={"reference_observation_version": reference_observation_version},
    )


@dataclass(frozen=True, slots=True)
class Transition:
    """Detached inputs for a step metric or an alternative offline reward."""

    observation: np.ndarray
    action: np.ndarray
    next_observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict


def _score(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} 必须返回有限实数。")
    return float(value)


def run_episode(policy: Callable[[np.ndarray], np.ndarray], *, seed: int,
                options: dict | None = None, reward: Callable[[Transition], float] | None = None,
                metrics: Mapping[str, Callable[[Transition], float]] | None = None,
                **environment) -> dict:
    """Evaluate one episode, returning both scores and per-step metric means.

    The environment owns termination and success. Callbacks run only in the
    caller's process. No models, experiments or arbitrary scripts are loaded.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("评估种子必须为非负整数。")
    callbacks = {} if metrics is None else dict(metrics)
    if not callable(policy) or (reward is not None and not callable(reward)):
        raise TypeError("策略与奖励必须是可调用对象。")
    if any(not isinstance(k, str) or not k.strip() or not callable(v) for k, v in callbacks.items()):
        raise ValueError("自定义指标需要非空名称和可调用对象。")

    totals = dict.fromkeys(callbacks, 0.0)
    base_return = custom_return = 0.0
    with make_env(**environment) as env:
        observation, _ = env.reset(seed=seed, options=options)
        while True:
            action = policy(observation.copy())
            following, base, terminated, truncated, info = env.step(action)
            base_return += float(base)
            if reward is not None or callbacks:
                step = Transition(observation, np.array(action, copy=True), following.copy(),
                                  float(base), terminated, truncated, deepcopy(info))
                if reward is not None:
                    custom_return += _score(reward(step), "自定义奖励")
                for name, callback in callbacks.items():
                    totals[name] += _score(callback(step), name)
            if terminated or truncated:
                count = info["decision_step"]
                return {
                    "seed": seed, "steps": count, "terminated": terminated, "truncated": truncated,
                    "end_reason": info["end_reason"], "episode_return": base_return,
                    "custom_return": custom_return if reward is not None else None,
                    "metric_means": {name: value / count for name, value in totals.items()},
                    "episode_metrics": info["episode_metrics"],
                }
            observation = following
