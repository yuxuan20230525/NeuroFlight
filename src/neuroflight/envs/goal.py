"""Goal-conditioned position control in the existing PyBullet DIRECT world."""

from collections import deque
from math import dist, exp

import gymnasium as gym
import numpy as np
import pybullet as bullet

from neuroflight.configuration import ResolvedConfiguration
from .goal_metrics import PositionEpisode
from .goal_task import (
    DEFAULT_MAX_EPISODE_STEPS, HELDOUT_TARGETS_M, draw_initial_state, draw_target_position,
    freeze_goal_task, safe_initial_state,
)
from .hover import HoverEnv, _up_component, normalize_target_position, validate_target_position


ENVIRONMENT_VERSION = "goal-hover-v1"
OBSERVATION_CONTRACT_VERSION = "goal-hover-obs-v1"


class GoalConditionedEnv(HoverEnv):
    """Keep the hover-v1 state layout and reverse the sign of its first three observations."""

    def __init__(self, *, configuration: ResolvedConfiguration, task: dict | None = None):
        self.task = freeze_goal_task(
            configuration.airframe, task, initial_rpy_rad=configuration.scene["initial_rpy_rad"],
        )
        self._reward_weights = self.task["reward"]
        super().__init__(configuration=configuration, max_episode_steps=self.task["max_episode_steps"])
        self.control_dt_s = configuration.airframe.physics_dt * configuration.airframe.control_substeps
        self._kf = np.asarray([rotor.thrust_coefficient for rotor in configuration.airframe.rotors])
        self._curriculum_stage = self.task["stage"]
        self._recent_successes = deque(maxlen=self.task["curriculum"]["window_episodes"])
        self._episode: PositionEpisode | None = None
        self._evaluation = False

    def curriculum_state(self) -> dict:
        return {"stage": self._curriculum_stage, "recent_successes": list(self._recent_successes)}

    def restore_curriculum(self, state: dict) -> None:
        if not self._needs_reset:
            raise ValueError("只能在回合外恢复课程状态。")
        if not isinstance(state, dict) or state.keys() != {"stage", "recent_successes"}:
            raise ValueError("检查点的课程状态格式无效。")
        stage, recent = state["stage"], state["recent_successes"]
        if (type(stage) is not int or not self.task["stage"] <= stage <= self.task["max_stage"]
                or not isinstance(recent, list) or len(recent) > self._recent_successes.maxlen
                or any(type(outcome) is not bool for outcome in recent)):
            raise ValueError("检查点的课程阶段或成功率窗口无效。")
        self._curriculum_stage = stage
        self._recent_successes.clear()
        self._recent_successes.extend(recent)

    def _record_curriculum(self, success: bool) -> None:
        self._recent_successes.append(success)
        if self._curriculum_stage < self.task["max_stage"] and len(self._recent_successes) == self._recent_successes.maxlen:
            if sum(self._recent_successes) / len(self._recent_successes) >= self.task["curriculum"]["success_threshold"]:
                self._curriculum_stage += 1
                self._recent_successes.clear()

    def reset(self, *, seed: int | None = None, options: dict[str, object] | None = None):
        if not self._sim.is_open:
            raise RuntimeError("悬停仿真环境已关闭")
        options = {} if options is None else options
        if not isinstance(options, dict) or options.keys() - {
            "initial_position_m", "target_position_m", "perturb_initial_state", "max_episode_steps",
        }:
            raise ValueError("目标条件环境的重置选项无效。")
        exact_start = "initial_position_m" in options
        if exact_start != ("target_position_m" in options):
            raise ValueError("固定评估须同时提供初始位置和目标位置。")
        perturb = options.get("perturb_initial_state", False)
        if type(perturb) is not bool or (perturb and not exact_start):
            raise ValueError("固定评估的初始状态扰动选项须为布尔值。")
        horizon = options.get("max_episode_steps", self.task["max_episode_steps"])
        if type(horizon) is not int or not 1 <= horizon <= 100_000 or ("max_episode_steps" in options and not exact_start):
            raise ValueError("只有固定评估可覆盖单回合最大步数，且步数须为正整数。")

        gym.Env.reset(self, seed=seed)
        target_seed, initial_seed = self.np_random.integers(0, 2**32, size=2)
        initial_rng = np.random.default_rng(initial_seed)
        airframe = self._sim.airframe
        training_stage = self.task["stages"][self._curriculum_stage - 1]
        if exact_start:
            target = validate_target_position(airframe, options["target_position_m"])
            try:
                position = normalize_target_position(options["initial_position_m"])
            except ValueError as error:
                raise ValueError("评估初始位置须为仿真边界内的三个有限坐标。") from error
            rpy, linear, angular = self._initial_rpy, (0.0,) * 3, (0.0,) * 3
            if not safe_initial_state(airframe, position, rpy):
                raise ValueError("评估初始位置或姿态的边界、倾角或离地净空不合格。")
            if perturb:
                position, rpy, linear, angular = draw_initial_state(
                    airframe, initial_rng, self.task["stages"][0], target, rpy, position=position,
                )
        else:
            target = draw_target_position(airframe, np.random.default_rng(target_seed),
                                          training_stage, self.task["heldout_exclusion_radius_m"])
            position, rpy, linear, angular = draw_initial_state(airframe, initial_rng, training_stage, target,
                                                               self._initial_rpy)

        state = self._sim.reset(position=position, orientation=bullet.getQuaternionFromEuler(rpy),
                                linear_velocity_world=linear, angular_velocity_body=angular)
        self._decision, self._needs_reset = 0, False
        self._target_position = target
        self.max_episode_steps = horizon
        self._evaluation = exact_start
        self._elapsed_s = 0.0
        self._episode_stage = self._curriculum_stage
        self._episode = PositionEpisode(state.position_world, target, self.task["arrival"], horizon,
                                        self.control_dt_s, self._hover_thrust, self._thrusts(state))
        info = self._info(state, None, dist(state.position_world, target))
        info.update(self._telemetry(state, np.zeros(4), self._hover_thrust, self._thrusts(state)))
        return self._observation(state), info

    def _observation(self, state):
        observation = super()._observation(state)
        observation[:3] *= -1
        return observation

    def _thrusts(self, state):
        return self._kf * np.square(state.rotor_speeds_rad_s)

    def _telemetry(self, state, action, commands, thrusts):
        return {
            "position_error_world_m": tuple(np.subtract(self._target_position, state.position_world)),
            "orientation_xyzw": state.orientation_xyzw,
            "linear_velocity_world": state.linear_velocity_world,
            "angular_velocity_body": state.angular_velocity_body,
            "thrust_commands_n": tuple(commands),
            "actual_thrusts_n": tuple(thrusts),
            "action": tuple(action),
            "target_position_m": self._target_position,
            "curriculum_stage": self._episode_stage,
        }

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info, state, command, targets = self._advance(action)
        thrusts = self._thrusts(state)
        info.update(self._telemetry(state, command, targets, thrusts))
        action_delta2, arrival_event = self._episode.record(
            state, _up_component(state), command, targets, thrusts, info["position_error_m"],
            state.time_s - self._elapsed_s,
        )
        self._elapsed_s = state.time_s
        info["arrival_event"] = arrival_event
        info["arrival_time_s"] = self._episode.arrival_time_s
        if not terminated:
            reward *= exp(-self.task["reward"]["action_delta_weight"] * action_delta2)
        if terminated or truncated:
            metrics = self._episode.summarize(completed_horizon=truncated, stage=self._episode_stage)
            if not self._evaluation:
                self._record_curriculum(metrics["task_success"])
            info["episode_metrics"] = metrics
            info["next_curriculum_stage"] = self._curriculum_stage
        return observation, reward, terminated, truncated, info
