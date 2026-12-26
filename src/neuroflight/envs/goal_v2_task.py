"""Frozen task settings and physical sampling limits for position–yaw v2."""

from math import ceil, cos, hypot, nextafter, radians, sin, sqrt, tau
from sys import float_info

import numpy as np

from neuroflight.configuration import ground_clearance
from neuroflight.sim.pybullet.airframe import Airframe

from .goal_task import (
    DEFAULT_MAX_EPISODE_STEPS, _fields, _integer, _number, freeze_goal_task,
)
from .hover import validate_target_position
from .precision import freeze_precision
from .goal_v2_scoring import freeze_scoring, freeze_yaw_weight


COURSE_STAGES = ("A", "B", "C")
YAW_RANGE_RAD = tuple(map(radians, (30.0, 90.0, 180.0)))
SPEED_KEYS = ("max_speed_m_s", "max_horizontal_m_s", "max_vertical_m_s")
SCHEDULE_KEYS = ("stage_b_step", "stage_c_step")
_TASK_FIELDS = {"max_episode_steps", "position_task", "success", "yaw_weight", "speed_curriculum", "scoring", "precision"}
_LEGACY_TASK_FIELDS = {"yaw_curriculum", "initial_curriculum_stages"}
_POSITION_TASK_FIELDS = {"stages", "heldout_targets_m", "heldout_exclusion_radius_m", "normalization", "reward"}
_POSITION_RANGE_FIELDS = {
    "target_range_m", "initial_offset_range_m", "initial_rpy_offset_range_rad", "initial_angular_velocity_range_rad_s",
}
DEFAULT_COURSE = {"initial_stage": "A", "max_stage": "C", "window_episodes": 100, "success_threshold": 0.9}
DEFAULT_YAW_WEIGHT = 0.02
_INITIAL_STAGES = {"yaw": "A", "speed": "A"}
_SPEED_CAPS = (0.02, 0.06, 0.35)
DEFAULT_SUCCESS = {
    "position_m": 0.010, "linear_speed_m_s": 0.010, "tilt_deg": 0.5,
    "yaw_error_deg": 0.5, "angular_speed_rad_s": 0.001, "hold_s": 1.0,
}
_LEVEL_RPY = (0.0, 0.0, 0.0)


def goal_v2_defaults(airframe: Airframe) -> dict:
    """Load creation defaults, omitting normalization derived from the selected airframe."""
    defaults = freeze_goal_task_v2(airframe, {})
    defaults["position_task"].pop("normalization")
    return defaults


def _schedule(source: dict, label: str) -> dict:
    first = _integer(source.get("stage_b_step"), 1, 0xFFFFFFFE, f"{label} B 阶段步数")
    second = _integer(source.get("stage_c_step"), first + 1, 0xFFFFFFFF, f"{label} C 阶段步数")
    return {"stage_b_step": first, "stage_c_step": second}


def _unified_course(raw: dict) -> dict:
    course = {**DEFAULT_COURSE, **_fields(raw, DEFAULT_COURSE.keys(), "统一课程")}
    initial, maximum = course["initial_stage"], course["max_stage"]
    if initial not in COURSE_STAGES or maximum not in COURSE_STAGES[COURSE_STAGES.index(initial):]:
        raise ValueError("统一课程阶段须为 A、B 或 C，且最高阶段不可早于初始阶段。")
    return {
        "initial_stage": initial, "max_stage": maximum,
        "window_episodes": _integer(course["window_episodes"], 1, 10_000, "课程统计回合数"),
        "success_threshold": _number(course["success_threshold"], 0.0, nextafter(1.0, 0.0), "课程成功率门槛"),
    }


def position_task_for_v2(task: dict) -> dict:
    """Adapt a unified task for the inherited position machinery, whose course remains inactive."""
    position = task["position_task"]
    if "curriculum" not in task:
        return position
    course = task["curriculum"]
    return {
        **position, "max_episode_steps": task["max_episode_steps"],
        "stage": COURSE_STAGES.index(course["initial_stage"]) + 1,
        "max_stage": COURSE_STAGES.index(course["max_stage"]) + 1,
        "arrival": {"hold_s": max(0.001, task["success"]["hold_s"])},
    }


def validate_hold_seconds(value, *, horizon: int, control_dt_s: float) -> float:
    hold_s = _number(value, 0.0, horizon * control_dt_s, "末段连续保持时长（秒）")
    if hold_s == 0:
        raise ValueError("连续保持时长须大于零。")
    return hold_s


def freeze_goal_task_v2(airframe: Airframe, task: dict, *, initial_rpy_rad=_LEVEL_RPY) -> dict:
    """Validate the position/yaw settings and produce a stable JSON representation."""
    if isinstance(task, dict) and "unified" in task:
        from .unified_task import freeze_unified
        return freeze_unified(airframe, task, initial_rpy_rad)
    task = _fields(task, _TASK_FIELDS | _LEGACY_TASK_FIELDS | {"curriculum", "trajectory"}, "位置航向 v2 任务")
    horizon = _integer(task.get("max_episode_steps", DEFAULT_MAX_EPISODE_STEPS), 1, 100_000, "单回合最大步数")
    position = task.get("position_task", {})
    if not isinstance(position, dict):
        raise ValueError("位置课程配置须为对象。")
    success = {**DEFAULT_SUCCESS, **_fields(task.get("success", {}), DEFAULT_SUCCESS.keys(), "v2 成功条件")}
    period = airframe.physics_dt * airframe.control_substeps
    bounds = {
        "position_m": (0.0, float_info.max), "linear_speed_m_s": (0.0, float_info.max),
        "tilt_deg": (0.0, 75.0), "yaw_error_deg": (0.0, 180.0),
        "angular_speed_rad_s": (0.0, float_info.max),
    }
    success = {
        **{key: _number(success[key], *limit, key) for key, limit in bounds.items()},
        "hold_s": validate_hold_seconds(success["hold_s"], horizon=horizon, control_dt_s=period),
    }

    speed = _fields(task.get("speed_curriculum", {}), {*SCHEDULE_KEYS, "stages"}, "初始速度课程")
    legacy = bool(task.keys() & _LEGACY_TASK_FIELDS or speed.keys() & set(SCHEDULE_KEYS))
    if "trajectory" in task:
        from .trajectory import freeze_trajectory
        if legacy or "precision" not in task:
            raise ValueError("轨迹跟踪需要精度 PPO 和统一课程。")
        trajectory = freeze_trajectory(task["trajectory"], horizon, success["hold_s"], period)
    if legacy and "curriculum" in task:
        raise ValueError("统一课程与按步数切换的旧课程不能同时设置。")
    stages = speed.get("stages", [dict.fromkeys(SPEED_KEYS, cap) for cap in _SPEED_CAPS])
    if not isinstance(stages, list) or len(stages) != 3:
        raise ValueError("初始速度课程须包含三个阶段。")
    validated_stages = []
    minimum = dict.fromkeys(SPEED_KEYS, 0.0)
    for stage, raw, cap in zip(COURSE_STAGES, stages, _SPEED_CAPS, strict=True):
        values = _fields(raw, set(SPEED_KEYS), f"初始速度阶段 {stage}")
        radius = _number(values.get("max_speed_m_s", cap), minimum["max_speed_m_s"], 2 * sqrt(3),
                         f"{stage} 速度上限")
        current = {"max_speed_m_s": radius}
        for key in SPEED_KEYS[1:]:
            current[key] = _number(values.get(key, radius), minimum[key], radius, f"{stage} {key}")
        validated_stages.append(current)
        minimum = current

    resolved = {
        "max_episode_steps": horizon, "success": success, "position_task": position,
        "yaw_weight": freeze_yaw_weight(task.get("yaw_weight", None if legacy else DEFAULT_YAW_WEIGHT), horizon),
        "speed_curriculum": {"stages": validated_stages},
    }
    if "precision" in task:
        if legacy or "scoring" not in task or any(value <= 0 for value in success.values()):
            raise ValueError("精度训练需要统一课程、评分和正数成功门槛。")
        if any(value > np.finfo(np.float32).max for value in success.values()):
            raise ValueError("精度训练的成功门槛超出 float32 范围。")
        resolved["precision"] = freeze_precision(task["precision"])
    if "scoring" in task:
        resolved["scoring"] = freeze_scoring(task["scoring"])
    if legacy:
        yaw = _fields(task.get("yaw_curriculum", {}), set(SCHEDULE_KEYS), "航向课程")
        initial_stages = {**_INITIAL_STAGES, **_fields(task.get("initial_curriculum_stages", {}),
                                                      _INITIAL_STAGES.keys(), "初始课程阶段")}
        if any(value not in COURSE_STAGES for value in initial_stages.values()):
            raise ValueError("初始课程阶段须为 A、B 或 C。")
        resolved.update(yaw_curriculum=_schedule(yaw, "航向课程"), initial_curriculum_stages=initial_stages)
        resolved["speed_curriculum"].update(_schedule(speed, "初始速度课程"))
        resolved["position_task"] = freeze_goal_task(
            airframe, {**position, "max_episode_steps": horizon}, initial_rpy_rad=initial_rpy_rad,
        )
        return resolved

    if "trajectory" in task:
        if resolved["precision"].get("bonus_mode") == "segments":
            raise ValueError("轨迹任务只在综合成功后结算终点加分。")
        resolved["trajectory"] = trajectory
    resolved["curriculum"] = _unified_course(task.get("curriculum", {}))
    if "motion" in resolved.get("trajectory", {}):
        m = trajectory["motion"]
        window = resolved["curriculum"]["window_episodes"]
        if ceil(m["mode_min_fraction"]*window)*len(m["yaw_modes"]) > window:
            raise ValueError("课程窗口不足以覆盖各航向模式。")
    _fields(position, _POSITION_TASK_FIELDS, "统一课程位置配置")
    stages = position.get("stages", [{}, {}, {}])
    if not isinstance(stages, list) or len(stages) != 3:
        raise ValueError("位置课程须包含三个阶段。")
    for stage, ranges in zip(COURSE_STAGES, stages, strict=True):
        _fields(ranges, _POSITION_RANGE_FIELDS, f"位置阶段 {stage}")
    frozen_position = freeze_goal_task(airframe, position_task_for_v2(resolved), initial_rpy_rad=initial_rpy_rad)
    resolved["position_task"] = {key: value for key, value in frozen_position.items() if key in _POSITION_TASK_FIELDS}
    for ranges in resolved["position_task"]["stages"]:
        ranges.pop("initial_linear_velocity_range_m_s")
    if "motion" in resolved.get("trajectory", {}):
        for ranges, leg in zip(resolved["position_task"]["stages"], trajectory["stages"], strict=True):
            if amplitude := leg.get("height_amplitude_m"):
                low, high = ranges["target_range_m"][2]
                for height in (low-amplitude, high+amplitude):
                    validate_target_position(airframe, (0., 0., height))
    return resolved


def velocity_in_limits(velocity, limits: dict) -> bool:
    x, y, z = velocity
    return (hypot(x, y, z) <= limits["max_speed_m_s"] + 1e-12
            and hypot(x, y) <= limits["max_horizontal_m_s"] + 1e-12
            and abs(z) <= limits["max_vertical_m_s"] + 1e-12)


def _braking_clearance(airframe: Airframe, position, rpy, velocity) -> bool:
    # Reserve most of the nominal force for attitude correction and braking in other axes.
    # Use five motor time constants plus one decision as the response delay.
    gravity = airframe.gravity
    thrust_per_mass = sum(rotor.thrust_coefficient * rotor.max_speed**2
                          for rotor in airframe.rotors) / airframe.mass
    tilt = radians(15)
    horizontal_accel = 0.25 * min(gravity * sin(tilt), thrust_per_mass * sin(tilt))
    downward_vel_brake = 0.25 * max(0.0, thrust_per_mass * min(cos(tilt), cos(rpy[0]) * cos(rpy[1])) - gravity)
    upward_vel_brake = 0.25 * gravity
    delay = 5 * max(max(rotor.time_constant_up, rotor.time_constant_down) for rotor in airframe.rotors)
    delay += airframe.physics_dt * airframe.control_substeps
    horizontal_speed = hypot(velocity[0], velocity[1])
    if horizontal_speed:
        distance = horizontal_speed * delay + horizontal_speed**2 / (2 * horizontal_accel)
        end = np.asarray(position[:2]) + np.asarray(velocity[:2]) * (distance / horizontal_speed)
        if np.any(np.abs(end) > 3.0):
            return False
    z_speed = velocity[2]
    if z_speed:
        accel = upward_vel_brake if z_speed > 0 else downward_vel_brake
        if accel <= 0:
            return False
        distance = abs(z_speed) * delay + z_speed**2 / (2 * accel)
        if z_speed > 0:
            return position[2] + distance <= 3.0
        return ground_clearance(airframe, position, rpy) - distance > 0.001
    return True


def safe_velocity(airframe: Airframe, position, rpy, velocity, limits: dict) -> bool:
    return velocity_in_limits(velocity, limits) and _braking_clearance(airframe, position, rpy, velocity)


def draw_velocity(airframe: Airframe, rng, position, rpy, limits: dict):
    horizontal_cap, vertical_cap = (limits[key] for key in SPEED_KEYS[1:])
    radius = min(limits["max_speed_m_s"], hypot(horizontal_cap, vertical_cap))
    for _ in range(128):
        magnitude = rng.uniform(0.0, radius)
        if horizontal_cap == 0:
            z = rng.choice((-1.0, 1.0))
        elif vertical_cap == 0:
            z = 0.0
        else:
            z = rng.uniform(-1.0, 1.0)
        azimuth = rng.uniform(0.0, tau)
        horizontal = sqrt(1.0 - z**2)
        velocity = magnitude * np.array((horizontal * cos(azimuth), horizontal * sin(azimuth), z))
        if safe_velocity(airframe, position, rpy, velocity, limits):
            return velocity
    raise ValueError("初始速度经过 128 次采样仍不满足机型、场景净空及制动余量，请缩小范围。")
