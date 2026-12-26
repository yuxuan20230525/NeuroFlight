"""Versioned precision settings for new PPO position/yaw experiments only."""
from copy import deepcopy
from math import isfinite

from .goal_task import _fields, _number

NETWORK = (64, 32)
REWARD_VERSION = "position-yaw-precision-v4"
PROFILE = {
    "version": "precision-ppo-v1",
    "yaw_levels_deg": {"A": [30], "B": [45, 60, 90], "C": [120, 150, 180]},
    "policy_frame": "heading-level-trim-centered-v1",
    "noise": {"initial_std": 0.10, "near_std": 0.00001, "max_std": 0.15,
              "widths": [0.30, 0.30, 0.25, 0.60, 1.0]},
    "cost_caps": {"position": 0.18, "linear_velocity": 0.06, "tilt": 0.03,
                  "yaw": 0.08, "angular_velocity": 0.05},
    "half_cost_multiples": {"position": 3., "linear_velocity": 4., "tilt": 4.,
                            "yaw": 4., "angular_velocity": 8.},
}


REWARD_FIELDS = {"cost_caps", "half_cost_multiples", "bonus_mode"}
SEGMENT_REWARD_VERSION = "position-yaw-precision-segments-v5"


def freeze_precision(raw):
    """Only reward settings are user-editable. Preserve the original v4 frozen layout."""
    profile = deepcopy(PROFILE)
    if raw is True:
        return profile
    values = _fields(raw, PROFILE.keys() | REWARD_FIELDS, "精度训练")
    for field in values.keys() - REWARD_FIELDS:
        if values[field] != PROFILE[field]:
            raise ValueError("精度训练方案与当前版本不一致。")
    for field, label in (("cost_caps", "代价上限"), ("half_cost_multiples", "灵敏度倍数")):
        edits = _fields(values.get(field, {}), profile[field].keys(), label)
        for name, value in edits.items():
            magnitude = _number(value, 0., 1_000_000., f"{name} {label}")
            if field == "half_cost_multiples" and magnitude <= 0.:
                raise ValueError("精度代价的灵敏度倍数必须大于零。")
            profile[field][name] = magnitude
    mode = values.get("bonus_mode", "strict")
    if mode not in ("strict", "segments"):
        raise ValueError("加分结算方式无效。")
    if mode == "segments":
        profile["bonus_mode"] = mode
    return profile


def policy_profile(task):
    """Reward-only Fork edits do not change policy weight compatibility."""
    profile = task.get("precision")
    return {k: v for k, v in profile.items() if k not in REWARD_FIELDS} if profile else None


def penalty(name, error, tolerance, weight=1.0, *, profile=PROFILE):
    """Bounded near-field loss, with zero penalty at exactly zero error."""
    scale = profile["half_cost_multiples"][name] * tolerance
    if not error or not weight:
        return 0.0
    ratio = scale / error
    squared = ratio * ratio
    return profile["cost_caps"][name] * weight / (weight + squared) if isfinite(squared) else 0.0
