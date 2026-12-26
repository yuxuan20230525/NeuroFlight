"""Versioned goal-task configuration and independent reset generators."""

from itertools import product
from math import cos, hypot, isfinite, radians, sqrt

import numpy as np

from neuroflight.configuration import ground_clearance
from neuroflight.envs.hover import HOVER_REWARD_WEIGHTS, _in_bounds, validate_target_position


DEFAULT_MAX_EPISODE_STEPS = 500
HELDOUT_TARGETS_M = ((1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (0.0, 0.0, 1.5), (0.8, -0.6, 1.2))
_LOCAL_TARGET = ((-0.3, 0.3), (-0.3, 0.3), (0.8, 1.2))
_WIDE_TARGET = ((-1.0, 1.0), (-1.0, 1.0), (0.8, 1.5))
_STILL = ((0.0, 0.0),) * 3
_DEFAULT_STAGES = (
    {
        "target_range_m": _LOCAL_TARGET,
        "initial_offset_range_m": ((-0.15, 0.15), (-0.15, 0.15), (-0.1, 0.1)),
        "initial_rpy_offset_range_rad": ((-0.05, 0.05), (-0.05, 0.05), (0.0, 0.0)),
        "initial_linear_velocity_range_m_s": ((-0.02, 0.02),) * 3,
        "initial_angular_velocity_range_rad_s": _STILL,
    },
    {
        "target_range_m": _WIDE_TARGET,
        "initial_offset_range_m": ((-0.55, 0.55), (-0.55, 0.55), (-0.2, 0.2)),
        "initial_rpy_offset_range_rad": ((-0.10, 0.10), (-0.10, 0.10), (0.0, 0.0)),
        "initial_linear_velocity_range_m_s": ((-0.06, 0.06),) * 3,
        "initial_angular_velocity_range_rad_s": ((-0.06, 0.06),) * 3,
    },
    {
        "target_range_m": _WIDE_TARGET,
        "initial_offset_range_m": ((-0.55, 0.55), (-0.55, 0.55), (-0.2, 0.2)),
        "initial_rpy_offset_range_rad": ((-0.30, 0.30), (-0.30, 0.30), (-0.35, 0.35)),
        "initial_linear_velocity_range_m_s": ((-0.35, 0.35),) * 3,
        "initial_angular_velocity_range_rad_s": ((-0.40, 0.40),) * 3,
    },
)
_RANGE_LIMITS = {
    "target_range_m": 3.0,
    "initial_offset_range_m": 6.0,
    "initial_rpy_offset_range_rad": radians(45),
    "initial_linear_velocity_range_m_s": 2.0,
    "initial_angular_velocity_range_rad_s": 3.0,
}
_DEFAULT_ARRIVAL = {
    "position_m": 0.10, "linear_speed_m_s": 0.10, "tilt_deg": 5.0, "angular_speed_rad_s": 0.75, "hold_s": 0.50,
}
_DEFAULT_CURRICULUM = {"success_threshold": 0.80, "window_episodes": 50}
_DEFAULT_REWARD = {**HOVER_REWARD_WEIGHTS, "action_delta_weight": 0.001}
_MAX_DRAWS = 128
_LEVEL_RPY = (0.0, 0.0, 0.0)
_MIN_CLEARANCE_M = 0.001


def _number(value, low, high, key) -> float:
    if type(value) not in (int, float) or not low <= value <= high or not isfinite(value):
        raise ValueError(f"{key} 须为 {low} 至 {high} 之间的有限数值。")
    return float(value) if value else 0.0


def _integer(value, low, high, key) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} 须为 {low} 至 {high} 之间的整数。")
    return value


def _fields(value, fields, label) -> dict:
    if not isinstance(value, dict) or value.keys() - fields:
        raise ValueError(f"{label} 包含未知字段或格式有误。")
    return value


def _range(value, limit, name) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} 须包含 X、Y、Z 三个区间。")
    result = []
    for span in value:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ValueError(f"{name} 每轴须包含最小值和最大值。")
        lower = _number(span[0], -limit, limit, name)
        result.append([lower, _number(span[1], lower, limit, name)])
    return result


def _outside_heldouts(position, radius: float) -> bool:
    return all(hypot(*(np.subtract(position, target))) > radius for target in HELDOUT_TARGETS_M)


def _unreserved_probes(target_range, radius: float):
    return [candidate for candidate in product(*(np.linspace(lower, upper, 3) for lower, upper in target_range))
            if _outside_heldouts(candidate, radius)]


def _safe_initial_ranges(airframe, stage: dict, initial_rpy_rad) -> None:
    targets = np.array(stage["target_range_m"])
    offsets = np.array(stage["initial_offset_range_m"])
    earliest = targets[:, 0] + offsets[:, 0]
    latest = targets[:, 1] + offsets[:, 1]
    if not (_in_bounds(earliest) and _in_bounds(latest)):
        raise ValueError("目标与初始位置偏移的组合超出仿真边界。")

    max_roll, max_pitch = np.max(np.abs(np.asarray(initial_rpy_rad)[:, None] +
                                          stage["initial_rpy_offset_range_rad"]), axis=1)[:2]
    level_clearance = ground_clearance(airframe, _LEVEL_RPY, _LEVEL_RPY)
    tilt_cos = cos(max_roll) * cos(max_pitch)
    if max(max_roll, max_pitch) >= radians(75) or tilt_cos <= cos(radians(75)):
        raise ValueError("场景姿态与初始扰动的组合超过 75° 倾角限制。")
    # This upper bound on every collision corner guarantees clearance at any sampled tilt.
    radius = max(np.linalg.norm(np.subtract(box.position, airframe.com)) + np.linalg.norm(np.asarray(box.size) / 2)
                 for box in airframe.collisions)
    if earliest[2] + level_clearance - radius * sqrt(max(0.0, 2 * (1 - tilt_cos))) <= _MIN_CLEARANCE_M:
        raise ValueError("初始位置和姿态的范围组合无法保证机体离地净空大于 1 mm。")


def freeze_goal_task(airframe, task: dict | None = None, *, initial_rpy_rad=_LEVEL_RPY) -> dict:
    """Normalize a task into JSON values suitable for hashing and checkpoint reload."""
    fields = {"max_episode_steps", "stage", "max_stage", "stages", "heldout_targets_m",
              "heldout_exclusion_radius_m", "arrival", "curriculum", "normalization", "reward"}
    task = {} if task is None else _fields(task, fields, "目标条件任务")
    horizon = _integer(task.get("max_episode_steps", DEFAULT_MAX_EPISODE_STEPS), 1, 100_000, "单回合最大步数")
    stage = _integer(task.get("stage", 1), 1, 3, "初始课程阶段")
    max_stage = _integer(task.get("max_stage", stage), stage, 3, "最高课程阶段")
    heldout_radius = _number(task.get("heldout_exclusion_radius_m", 0.05), 1e-6, 0.15, "评估目标排除半径")
    heldouts = [list(target) for target in HELDOUT_TARGETS_M]
    if task.get("heldout_targets_m", heldouts) != heldouts:
        raise ValueError("保留评估目标与任务契约不一致。")

    provided_stages = task.get("stages", [{}, {}, {}])
    if not isinstance(provided_stages, list) or len(provided_stages) != 3:
        raise ValueError("课程配置须包含三个阶段。")
    stages = []
    for index, provided in enumerate(provided_stages, 1):
        ranges = {**_DEFAULT_STAGES[index - 1], **_fields(provided, _RANGE_LIMITS.keys(), f"课程第 {index} 阶段")}
        resolved = {name: _range(value, _RANGE_LIMITS[name], name) for name, value in ranges.items()}
        target_range = np.array(resolved["target_range_m"])
        validate_target_position(airframe, target_range[:, 0])
        validate_target_position(airframe, target_range[:, 1])
        if stage <= index <= max_stage:
            if not _unreserved_probes(target_range, heldout_radius):
                raise ValueError("训练目标范围须保留至少一个固定评估范围外的目标。")
            _safe_initial_ranges(airframe, resolved, initial_rpy_rad)
        stages.append(resolved)

    arrival = {**_DEFAULT_ARRIVAL, **_fields(task.get("arrival", {}), _DEFAULT_ARRIVAL.keys(), "到达条件")}
    arrival_limits = {
        "position_m": (0.001, 3.0), "linear_speed_m_s": (0.001, 3.0), "tilt_deg": (0.1, 75.0),
        "angular_speed_rad_s": (0.001, 3.0), "hold_s": (0.001, 2000.0),
    }
    arrival = {name: _number(value, *arrival_limits[name], name) for name, value in arrival.items()}
    curriculum = {**_DEFAULT_CURRICULUM, **_fields(
        task.get("curriculum", {}), _DEFAULT_CURRICULUM.keys(), "课程推进条件")}
    curriculum = {
        "success_threshold": _number(curriculum["success_threshold"], 0.01, 1.0, "课程成功率阈值"),
        "window_episodes": _integer(curriculum["window_episodes"], 1, 10_000, "课程统计回合数"),
    }
    if max_stage > stage and arrival["hold_s"] > horizon * airframe.physics_dt * airframe.control_substeps:
        raise ValueError("悬停稳定时间超过单回合时长，无法推进课程。")

    normalization = {
        "scheme": "si-and-rotor-ratio-v1",
        "world_frame": "Z-up", "body_frame": "FLU",
        "position": "target-minus-current", "position_scale_m": 1.0,
        "linear_velocity_scale_m_s": 1.0, "angular_velocity_scale_rad_s": 1.0,
        "quaternion_order": "xyzw", "rotor_speed_max_rad_s": [rotor.max_speed for rotor in airframe.rotors],
    }
    if task.get("normalization", normalization) != normalization:
        raise ValueError("观测归一化与当前机型或任务契约不一致。")
    reward = {**_DEFAULT_REWARD, **_fields(task.get("reward", {}), _DEFAULT_REWARD.keys(), "奖励配置")}
    reward["action_delta_weight"] = _number(reward["action_delta_weight"], 0.0, 0.01, "动作变化代价权重")
    for name, value in _DEFAULT_REWARD.items():
        if name != "action_delta_weight" and (type(reward[name]) not in (float, int) or reward[name] != value):
            raise ValueError(f"{name} 与当前奖励契约不一致。")
    return {
        "max_episode_steps": horizon, "stage": stage, "max_stage": max_stage,
        "stages": stages, "heldout_targets_m": heldouts, "heldout_exclusion_radius_m": heldout_radius,
        "arrival": arrival, "curriculum": curriculum, "normalization": normalization,
        "reward": {**_DEFAULT_REWARD, "action_delta_weight": reward["action_delta_weight"]},
    }


def _draw_range(rng, ranges):
    low, high = np.asarray(ranges).T
    return rng.uniform(low, high)


def draw_target_position(airframe, rng, stage: dict, heldout_radius: float):
    # Drawing only along the configured axes preserves the specified distribution before rejection.
    for _ in range(_MAX_DRAWS):
        position = _draw_range(rng, stage["target_range_m"])
        if _outside_heldouts(position, heldout_radius):
            return validate_target_position(airframe, position)
    # Very narrow custom ranges may lie almost entirely inside an exclusion ball.
    # Use the same admissible probes checked at freeze time to keep resets bounded.
    candidates = _unreserved_probes(stage["target_range_m"], heldout_radius)
    return validate_target_position(airframe, candidates[rng.integers(len(candidates))])


def draw_initial_state(airframe, rng, stage: dict, target, initial_rpy_rad, *, position=None):
    """Sample near a goal, or disturb the attitude and velocities at an exact evaluation position."""
    for _ in range(_MAX_DRAWS):
        candidate = np.add(target, _draw_range(rng, stage["initial_offset_range_m"])) if position is None else position
        rpy = initial_rpy_rad + _draw_range(rng, stage["initial_rpy_offset_range_rad"])
        if safe_initial_state(airframe, candidate, rpy):
            return (candidate, rpy, _draw_range(rng, stage["initial_linear_velocity_range_m_s"]),
                    _draw_range(rng, stage["initial_angular_velocity_range_rad_s"]))
    raise ValueError("无法在配置范围内生成满足边界与机体净空要求的初始状态。")


def safe_initial_state(airframe, position, rpy) -> bool:
    return (_in_bounds(position) and cos(rpy[0]) * cos(rpy[1]) >= cos(radians(75))
            and ground_clearance(airframe, position, rpy) > _MIN_CLEARANCE_M)
