"""四旋翼定点悬停任务及其 Gymnasium 契约。"""

from math import cos, dist, exp, radians
from pathlib import Path
from types import MappingProxyType

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as bullet

from neuroflight.configuration import ResolvedConfiguration, ground_clearance
from neuroflight.sim.pybullet.airframe import Airframe, Vec3, load_airframe
from neuroflight.sim.pybullet.world import QuadrotorSimulation, Snapshot, finite_vector


ENVIRONMENT_VERSION = "hover-v1"
OBSERVATION_CONTRACT_VERSION = "hover-obs-v1"
ACTION_CONTRACT_VERSION = "normalized-thrust-v1"
HOVER_TARGET_M = (0.0, 0.0, 1.0)
DECISIONS_PER_EPISODE = 250
PHYSICS_SUBSTEPS = 5
HOVER_REWARD_WEIGHTS = MappingProxyType({
    "position_weight": 1.0, "linear_velocity_weight": 0.1, "tilt_weight": 0.1,
    "angular_velocity_weight": 0.01, "action_magnitude_weight": 0.01, "failure_reward": -1.0,
})
_INITIAL_POSITION_M = (0.0, 0.0, 1.0)
_LEVEL_RPY_RAD = (0.0, 0.0, 0.0)
_MAX_TILT_COSINE = cos(radians(75))
HORIZONTAL_LIMIT_M = 3.0


def _position_cost(position_error_m: float, position_weight: float) -> float:
    return position_weight * position_error_m ** 2


def _exponential_reward(cost: float) -> float:
    return exp(-cost)


def _up_component(state: Snapshot) -> float:
    x, y, _, _ = state.orientation_xyzw
    return max(-1.0, 1.0 - 2.0 * (x * x + y * y))


def _in_bounds(position: Vec3) -> bool:
    x, y, z = position
    return abs(x) <= HORIZONTAL_LIMIT_M and abs(y) <= HORIZONTAL_LIMIT_M and 0.0 <= z <= 3.0


def normalize_target_position(target_position_m: object) -> Vec3:
    position = np.asarray(target_position_m, dtype=object)
    if position.shape != (3,) or any(isinstance(value, (bool, np.bool_)) for value in position):
        raise ValueError("悬停目标必须包含三个有限数值 X、Y、Z，单位为米。")
    try:
        target = tuple(finite_vector(position.tolist(), 3, "target_position_m").tolist())
    except ValueError as error:
        raise ValueError("悬停目标必须包含三个有限数值 X、Y、Z，单位为米。") from error
    if not _in_bounds(target):
        raise ValueError("悬停目标超出仿真边界。X、Y 须在 -3 至 3 米之间，Z 须在 0 至 3 米之间。")
    return tuple(component if component else 0.0 for component in target)


def validate_target_position(airframe: Airframe, target_position_m: object) -> Vec3:
    target = normalize_target_position(target_position_m)
    if ground_clearance(airframe, target, _LEVEL_RPY_RAD) <= 0.001:
        raise ValueError("悬停目标的高度不足以让机体水平离地。")
    return target


def _failure(state: Snapshot) -> str | None:
    if state.ground_contact:
        return "ground_contact"
    if not _in_bounds(state.position_world):
        return "out_of_bounds"
    if _up_component(state) < _MAX_TILT_COSINE:
        return "excessive_tilt"
    return None


class HoverEnv(gym.Env[np.ndarray, np.ndarray]):
    """单个 PyBullet DIRECT 实例中的 CPU 训练环境。"""

    metadata = {"render_modes": [], "render_fps": 50}
    render_mode = None
    _reward_weights = HOVER_REWARD_WEIGHTS

    def __init__(self, profile: str | Path = "x500", *, configuration: ResolvedConfiguration | None = None,
                 target_position_m: Vec3 | list[float] | None = None,
                 max_episode_steps: int = DECISIONS_PER_EPISODE):
        if type(max_episode_steps) is not int or max_episode_steps < 1:
            raise ValueError("Episode 最大步数必须为正整数")
        self.max_episode_steps = max_episode_steps
        if configuration is None:
            try:
                airframe = load_airframe(profile)
            except ValueError as error:
                raise ValueError(f"无法加载悬停机型配置：{profile}") from error
            self._initial_position = _INITIAL_POSITION_M
            self._initial_rpy = _LEVEL_RPY_RAD
            trim = (airframe.hover_thrust,) * 4
        else:
            airframe = configuration.airframe
            self._initial_position = tuple(configuration.scene["initial_position_m"])
            self._initial_rpy = tuple(configuration.scene["initial_rpy_rad"])
            trim = configuration.trim_thrusts
        if airframe.physics_dt != 0.004 or airframe.control_substeps != PHYSICS_SUBSTEPS:
            raise ValueError("悬停环境需要 4 ms 物理步长和每次决策 5 个子步")
        self._target_position = (HOVER_TARGET_M if target_position_m is None else
                                 validate_target_position(airframe, target_position_m))

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        low = np.full(17, -np.inf, dtype=np.float32)
        high = np.full(17, np.inf, dtype=np.float32)
        low[3:7], high[3:7] = -1, 1
        low[13:17], high[13:17] = 0, 1
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        self._sim = QuadrotorSimulation(airframe, trim_thrusts=trim)
        self._hover_thrust = np.asarray(trim)
        self._max_thrust = np.asarray(self._sim.max_thrusts)
        self._max_rotor_speed = np.array([rotor.max_speed for rotor in airframe.rotors])
        self._decision = 0
        self._needs_reset = True

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None,
    ) -> tuple[np.ndarray, dict]:
        if not self._sim.is_open:
            raise RuntimeError("悬停仿真环境已关闭")
        nominal = (options or {}).get("nominal", False)
        if not isinstance(nominal, bool):
            raise ValueError("重置选项 nominal 必须为布尔值")
        super().reset(seed=seed)
        position, rpy = self._initial_position, self._initial_rpy
        if not nominal:
            candidate = np.add(position, self.np_random.uniform(-0.05, 0.05, size=3))
            roll, pitch = self.np_random.uniform(-0.05, 0.05, size=2)
            candidate_rpy = (rpy[0] + roll, rpy[1] + pitch, rpy[2])
            if _in_bounds(candidate) and ground_clearance(self._sim.airframe, candidate, candidate_rpy) > 0.001:
                position, rpy = candidate, candidate_rpy
        orientation = bullet.getQuaternionFromEuler(rpy)
        state = self._sim.reset(position=position, orientation=orientation)
        self._decision = 0
        self._needs_reset = False
        position_error = dist(state.position_world, self._target_position)
        return self._observation(state), self._info(state, None, position_error)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        observation, reward, terminated, truncated, info, _, _, _ = self._advance(action)
        return observation, reward, terminated, truncated, info

    def _update_reference(self):
        """Fixed-goal tasks have no time-varying reference."""

    def _velocity_cost(self, state):
        return self._reward_weights["linear_velocity_weight"] * sum(v**2 for v in state.linear_velocity_world)

    def _angular_error(self, state):
        return sum(v**2 for v in state.angular_velocity_body)

    def _advance(self, action: np.ndarray, *, score=True):
        if not self._sim.is_open:
            raise RuntimeError("悬停仿真环境已关闭")
        if self._needs_reset:
            raise gym.error.ResetNeeded("请先重置悬停环境，再执行动作")
        try:
            command = finite_vector(action, 4, "归一化动作")
        except ValueError as error:
            raise ValueError("动作必须包含四个有限数值") from error
        if np.any(np.abs(command) > 1):
            raise ValueError("归一化动作必须在 [-1, 1] 内")
        targets = self._hover_thrust + command * np.where(
            command < 0, self._hover_thrust, self._max_thrust - self._hover_thrust,
        )

        for _ in range(PHYSICS_SUBSTEPS):
            state = self._sim.step(targets)
            reason = _failure(state)
            if reason is not None:
                break
        self._decision += 1
        terminated = reason is not None
        truncated = not terminated and self._decision >= self.max_episode_steps
        if truncated:
            reason = "time_limit"
        self._needs_reset = terminated or truncated

        self._update_reference()
        position_error = dist(state.position_world, self._target_position)
        weights = self._reward_weights
        if terminated:
            reward = weights["failure_reward"]
        elif not score:
            # The unified task scores the same state once, after recording the action delta.
            reward = 0.
        else:
            cost = (
                _position_cost(position_error, weights["position_weight"])
                + self._velocity_cost(state)
                + weights["tilt_weight"] * (1 - _up_component(state))
                + weights["angular_velocity_weight"] * self._angular_error(state)
                + weights["action_magnitude_weight"] * float(np.mean(command**2))
            )
            reward = _exponential_reward(cost)
        return (self._observation(state), reward, terminated, truncated,
                self._info(state, reason, position_error), state, command, targets)

    def _observation(self, state: Snapshot) -> np.ndarray:
        observation = np.array((
            *np.subtract(state.position_world, self._target_position),
            *state.orientation_xyzw,
            *state.linear_velocity_world,
            *state.angular_velocity_body,
            *np.divide(state.rotor_speeds_rad_s, self._max_rotor_speed),
        ), dtype=np.float32)
        if not np.isfinite(observation).all():
            raise RuntimeError("悬停仿真产生了非有限观测值")
        return observation

    def _info(self, state: Snapshot, reason: str | None, position_error: float) -> dict:
        return {
            "profile": state.profile,
            "position_world": state.position_world,
            "position_error_m": position_error,
            "decision_step": self._decision,
            "physics_step": state.step,
            "time_s": state.time_s,
            "end_reason": reason,
        }

    def snapshot(self) -> Snapshot:
        """Immutable physics state for observers of this environment."""
        return self._sim.snapshot()

    def close(self) -> None:
        self._sim.close()
