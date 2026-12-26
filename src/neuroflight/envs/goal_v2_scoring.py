"""Frozen reward settings and bounds for position–yaw PPO scoring."""

from math import isfinite
from sys import float_info

import numpy as np

from .precision import REWARD_VERSION, SEGMENT_REWARD_VERSION, PROFILE, freeze_precision, penalty
from .goal_task import _DEFAULT_REWARD, _fields, _integer, _number
from .hover import HOVER_REWARD_WEIGHTS, _exponential_reward, _position_cost


LEGACY_REWARD_VERSION = "position-yaw-reward-v2"
SCORING_REWARD_VERSION = "position-yaw-stable-reward-v3"
DEFAULT_SCORING = {
    "position_weight": HOVER_REWARD_WEIGHTS["position_weight"],
    "early_arrival_max": 5.0,
    "sustained_hover_max": 10.0,
}

# PPO stores rewards and squared value errors in float32.
MAX_SCORING_WEIGHT = 1_000_000.0
_LABELS = {
    "position_weight": "逐步位置误差权重",
    "early_arrival_max": "早到分上限",
    "sustained_hover_max": "持续悬停分上限",
}


def freeze_scoring(raw: dict) -> dict:
    values = {**DEFAULT_SCORING, **_fields(raw, DEFAULT_SCORING.keys(), "奖励与评分")}
    return {key: _number(value, 0.0, MAX_SCORING_WEIGHT, _LABELS[key]) for key, value in values.items()}


def freeze_yaw_weight(value, horizon: int) -> float:
    upper = float(np.finfo(np.float32).max) / (4 * horizon)
    return _number(value, 0.0, upper, "航向奖励权重")


def draft_score_summary(*, scoring: dict, yaw_weight, max_episode_steps: int, control_dt_s: float,
                        precision_position_m: float | None = None, precision: dict | None = None,
                        trajectory: dict | None = None, hold_s: float | None = None,
                        action_delta_weight: float | None = None, example_position_error_m: float | None = None) -> dict:
    """Validate the editable fields without constraining the task's unrelated ranges."""
    horizon = _integer(max_episode_steps, 1, 100_000, "单回合最大步数")
    reward = dict(_DEFAULT_REWARD)
    if action_delta_weight is not None:
        reward["action_delta_weight"] = _number(action_delta_weight, 0.0, 0.01, "动作变化代价权重")
    profile = freeze_precision(precision) if precision is not None else PROFILE
    if precision is not None and precision_position_m is None:
        raise ValueError("精度评分预览需要提供位置成功门槛。")
    if trajectory is not None:
        from .trajectory import freeze_trajectory
        if precision is None or hold_s is None or profile.get("bonus_mode") == "segments":
            raise ValueError("轨迹任务需要精度 PPO、终点保持时间及严格成功结算。")
        trajectory = freeze_trajectory(trajectory, horizon, hold_s, control_dt_s)
    summary = score_summary({
        "max_episode_steps": horizon,
        "position_task": {"reward": reward},
        **({"trajectory": trajectory} if trajectory is not None else {}),
        "scoring": freeze_scoring(scoring),
        "yaw_weight": freeze_yaw_weight(yaw_weight, horizon),
        **({"precision": profile} if precision_position_m is not None else {}),
    }, control_dt_s)
    if precision is not None:
        # At a success limit error/tolerance is one for each of the five terms.
        weights = {"position": summary["weights"]["position_weight"], "yaw": summary["weights"]["yaw_weight"] / 0.2}
        summary["precision_at_limit"] = {
            key: penalty(key, 1., 1., weights.get(key, 1.), profile=profile) for key in profile["cost_caps"]
        }
    if example_position_error_m is not None:
        error_m = _number(example_position_error_m, 0.0, float_info.max, "位置误差示例（米）")
        try:
            cost = _position_cost(error_m, summary["weights"]["position_weight"])
        except OverflowError as error:
            raise ValueError("位置误差示例及其权重超出可计算范围。") from error
        if not isfinite(cost):
            raise ValueError("位置误差示例及其权重超出可计算范围。")
        if precision_position_m is not None:
            cost += penalty("position", error_m, precision_position_m, summary["weights"]["position_weight"], profile=profile)
        step_reward = _exponential_reward(cost)
        summary["position_error_example"] = {
            "position_error_m": error_m,
            "position_cost": cost,
            "base_step_reward": step_reward,
            # Example uses the stationary precision scale, outside movement and waypoint bonuses.
            "loss_from_full_score": _exponential_reward(0.) - step_reward,
        }
    return summary


def score_summary(task: dict, control_dt_s: float) -> dict:
    """Explain the recorded formula and bound an undiscounted return for the frozen task."""
    if "unified" in task:
        from .unified_reward import score_summary as unified_summary
        return unified_summary(task, control_dt_s)
    horizon = task["max_episode_steps"]
    scoring = task.get("scoring")
    weights = {**task["position_task"]["reward"], "yaw_weight": task["yaw_weight"],
               "early_arrival_max": 0.0, "sustained_hover_max": 0.0}
    if scoring is not None:
        weights.update(scoring)
    early_max, hover_max = weights["early_arrival_max"], weights["sustained_hover_max"]
    formulas = {
        "base_step": "exp(−Σ加权代价) − w_yaw × (1 − cos(航向误差))",
        "failure_step": "failure_reward − w_yaw × (1 − cos(航向误差))",
    }
    if scoring is not None:
        formulas.update(
            early_arrival="早到分上限 × (1 − 首次稳定区间起点步数 / 回合最大步数)",
            sustained_hover="持续悬停分上限 × 末尾连续稳定步数 / 回合最大步数",
            settlement="通过冻结最终成功判定时在末步发放两项加分，其余回合两项均为零。",
        )
    version = SCORING_REWARD_VERSION if scoring is not None else LEGACY_REWARD_VERSION
    if "precision" in task:
        version = REWARD_VERSION
        formulas["base_step"] = "exp(−Σ原代价 − Σ精度代价) − w_yaw × (1 − cos(航向误差))"
        profile = task["precision"]
        def ordered(field):
            return "、".join(str(profile[field][key]).removesuffix(".0") for key in PROFILE["cost_caps"])
        formulas["precision"] = ("精度代价 = 上限 × w × 误差² / (w × 误差² + (倍数 × 成功阈值)²)。"
                                 f"位置、线速度、倾角、航向、角速度上限依次为 {ordered('cost_caps')}，"
                                 f"倍数依次为 {ordered('half_cost_multiples')}。位置用位置权重，航向用航向权重 / 0.2，其余 w 为 1。")
        if profile.get("bonus_mode") == "segments":
            version = SEGMENT_REWARD_VERSION
            formulas["sustained_hover"] = "持续悬停分上限 × 所有连续达标片段的总步数 / 回合最大步数"
            formulas["settlement"] = ("跑满回合后按首次稳定时间和所有达到保持时长的片段计分。"
                                       "提前终止不加分。任务成功和晋级仍要求末段连续达标。")
    tracking_limits = {}
    if route := task.get("trajectory"):
        version = "trajectory-" + route["variant"] + "-v1"
        formulas["settlement"] = "跑满、途经点、途中 RMSE 与峰值、终点连续悬停全部达标后结算。"
        formulas["trajectory"] = "位置按同步参考点计算。仅终点阶段累计稳定时间。"
        if route["variant"] == "velocity":
            weights["tracking_velocity_weight"] = route["velocity_weight"]
            formulas["trajectory"] += "移动段速度代价与速度精度项均按实际速度减参考速度计算。"
        if m := route.get("motion"):
            version = "trajectory-rate-v2"
            if "yaw_peak_deg" in route:
                version = "trajectory-rate-v3"
                w = route["tracking_rewards"]
                weights.update({"tracking_"+key: weight for key,weight in w.items()})
                leg = route["stages"][0]
                # All stages share duration, but may have different numbers of waypoints.
                joint_max = leg["segment_steps"]*leg["repeats"]*w["joint"]
                waypoint_max = max(s["repeats"] for s in route["stages"])*w["waypoint"]
                tracking_limits = {"tracking_joint_max": joint_max, "tracking_waypoint_max": waypoint_max}
                formulas["tracking_rewards"] = (
                    f"只在正常移动步计分。取位置误差与航向误差各自除以 RMSE 门槛后的较大值 r，"
                    f"联合加分 {w['joint']:g} × max(0, 1 − r²)。每个定时航点取位置误差与容差之比 q，"
                    f"航点得分 {w['waypoint']:g} × (1 − q²)/(1 + q²)。"
                    f"位置误差 e 超过 P95 门槛 d 时扣 {w['tail']:g} × (1 − (d/e)²)。"
                    f"单步超过位置、航向峰值分别再扣 {w['position_peak']:g}、{w['yaw_peak']:g} 分。"
                    "P95 是否通过按完整移动段计算。")
                formulas["base_step"] += " + 移动段联合加分 + 航点得分 − 长尾与峰值扣分"
                if "yaw_mse" in w:
                    from .trajectory import MSE_CLIP_RATIO, MSE_WEIGHTS
                    version = "trajectory-rate-v4"
                    tracking_limits.update({"tracking_" + k + "_cap": w[k]*MSE_CLIP_RATIO**2
                                            for k in MSE_WEIGHTS})
                    formulas["base_step"] += " − 位置均方扣分 − 航向均方扣分"
                    formulas["tracking_mse"] = (
                        f"移动段逐步扣分。位置误差除以 {route['rmse_m']:g} m，航向绝对误差除以 "
                        f"{route['yaw_rmse_deg']:g}°，各自最多取 {MSE_CLIP_RATIO:g} 倍。"
                        f"比值平方分别乘 {w['position_mse']:g} 和 {w['yaw_mse']:g}。"
                        "两项独立累计，六项验收仍使用未截断的实际误差。")
                formulas["settlement"] = (
                    f"移动段三维位置 RMSE ≤ {route['rmse_m']:g} m、P95 ≤ {route['p95_m']:g} m、"
                    f"峰值 ≤ {route['peak_m']:g} m、每个定时航点误差 ≤ {route['waypoint_m']:g} m，"
                    f"航向 RMSE ≤ {route['yaw_rmse_deg']:g}°、峰值 ≤ {route['yaw_peak_deg']:g}°。"
                    "六项全部通过、正常跑满且终点连续悬停达标，才计综合成功并发放两项加分。")
            formulas.update(early_arrival="早到分上限 × (1 − 到站后首次稳定区间起点步数 / 到站可用步数)",
                            sustained_hover="持续悬停分上限 × 末尾连续稳定步数 / 到站可用步数")
            formulas["trajectory"] += (f" 途中位置、航向及角速度精度尺度分别为 {m['position_scale_m']} m、"
                f"{m['yaw_scale_deg']}°、{m['angular_scale_rad_s']} rad/s。角速度扣除期望绕世界竖轴的转动。"
                "终点按原有静止阈值计分。")
    # Penalty caps cannot increase the return ceiling.
    tracking_bonus_max = (tracking_limits.get("tracking_joint_max", 0.)
                          + tracking_limits.get("tracking_waypoint_max", 0.))
    return {
        "version": version,
        "max_episode_steps": horizon,
        "control_dt_s": control_dt_s,
        "control_hz": 1.0 / control_dt_s,
        "nominal_duration_s": horizon * control_dt_s,
        "weights": weights,
        "formulas": formulas,
        "limits": {
            **tracking_limits,
            "base_step_max": (1. + w["joint"] + w["waypoint"]) if tracking_limits else 1.0,
            "base_episode_max": float(horizon) + tracking_bonus_max,
            "early_arrival_max": early_max,
            "sustained_hover_max": hover_max,
            "yaw_penalty_max_per_step": 2 * weights["yaw_weight"],
            "episode_return_upper_bound": horizon + tracking_bonus_max + early_max + hover_max,
            "attainability": "这是可证明的上界。达到该数值要求全程每步代价与航向扣分均为零，"
                             "启用的加分同时达到各自上限。实际能否达到取决于初始状态与动力学。",
        },
    }


def terminal_bonuses(scoring: dict, *, first_start: int, tail_steps: int, horizon: int) -> tuple[float, float]:
    """Convert successful hold timing into scores in the two configured ranges."""
    return scoring["early_arrival_max"] * ((horizon - first_start) / horizon), (
        scoring["sustained_hover_max"] * (tail_steps / horizon)
    )
