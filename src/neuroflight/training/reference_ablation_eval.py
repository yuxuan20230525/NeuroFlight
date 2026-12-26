"""Deterministic paired validation for experimental reference observations."""

from collections import Counter
from contextlib import closing
from math import degrees, sqrt
from statistics import NormalDist, fmean

import numpy as np
import torch

from neuroflight.envs.unified_course import MODES, TASKS, evaluation_missions

from .goal_evaluation import _validate_seeds
from .goal_v2_evaluation import _rollout


TRACKING_METRICS = {
    "position_rmse_cm": ("tracking_rmse_m", 100.0),
    "position_p95_cm": ("tracking_p95_m", 100.0),
    "position_peak_cm": ("tracking_peak_m", 100.0),
    "waypoint_peak_cm": ("tracking_waypoint_peak_m", 100.0),
    "height_rmse_cm": ("tracking_height_rmse_m", 100.0),
    "along_rmse_cm": ("tracking_along_rmse_m", 100.0),
    "lateral_rmse_cm": ("tracking_lateral_rmse_m", 100.0),
    "yaw_rmse_deg": ("tracking_yaw_rmse_rad", degrees(1.0)),
    "yaw_peak_deg": ("tracking_yaw_peak_rad", degrees(1.0)),
    "action_saturation_pct": ("action_saturation_rate", 100.0),
    "speed_rmse_m_s": ("tracking_speed_rmse_m_s", 1.0),
}

PAIR_KEYS = (
    "seed", "task_kind", "course_stage", "speed_level", "speed_limit_m_s", "yaw_mode",
    "route_seed", "route_angle_rad", "route_spec", "stop_interval", "sample_seeds",
    "initial_position_m", "initial_rpy_rad", "initial_linear_velocity_world_m_s",
    "initial_angular_velocity_body_rad_s", "target_position_m", "target_yaw_rad",
)


def _describe(values):
    return fmean(values) if values else None


def _full_tracking(row):
    # All moving reference steps must be accounted for. A missed timed waypoint
    # still has a complete tracking window if the policy flew that entire window.
    return row.get("tracking_gate_results") is not None


def _summary(rows):
    full = [row for row in rows if _full_tracking(row)]
    complete = [row for row in rows if row["completed_horizon"]]
    effective_speeds = [row["effective_speed_m_s"] for row in full
                        if row["effective_speed_m_s"] is not None]
    return {
        "episodes": len(rows),
        "successes": sum(row["task_success"] for row in rows),
        "completed": len(complete),
        "hover_successes": sum(row["hover_success"] for row in rows),
        "full_tracking_windows": len(full),
        "passed_tracking_windows": sum(row["tracking_precision_success"] for row in full),
        "tracking_passes_3cm": sum(row["tracking_rmse_pass_cm"]["3"] for row in full),
        "tracking_gate_failures": dict(Counter(
            name for row in full for name, passed in row["tracking_gate_results"].items() if not passed
        )),
        "space_gates_total": sum(row["space_gates"] for row in rows),
        "space_gates_passed": sum(row["passed_space_gates"] for row in rows),
        "effective_speed_episodes": len(effective_speeds),
        "mean_effective_speed_m_s": _describe(effective_speeds),
        "end_reasons": dict(Counter(row["end_reason"] for row in rows)),
        "mean_endpoint_error_cm": _describe([100 * row["steady_state_error_m"] for row in complete]),
        "mean_endpoint_yaw_deg": _describe([row["steady_state_yaw_error_deg"] for row in complete]),
        "mean_tail_stable_s": _describe([row["tail_stable_s"] for row in complete]),
        **{name: _describe([row[key] * scale for row in full if row.get(key) is not None])
           for name, (key, scale) in TRACKING_METRICS.items()},
    }


def _groups(rows):
    return {
        "all": rows,
        **{task: [row for row in rows if row["task_kind"] == task] for task in TASKS},
        **{f"{task}/{mode}": [
            row for row in rows if row["task_kind"] == task and row["yaw_mode"] == mode
        ] for task in ("track", "race") for mode in MODES},
    }


def evaluate_reference_policy(model, env_factory, seeds, *, levels=(0, 1)):
    """Run the same mixed stage-C missions at each requested fixed speed tier."""
    selected = _validate_seeds(seeds)
    panels = {}
    with closing(env_factory("C")) as env, torch.inference_mode():
        task = env.unwrapped.v2_task
        settings = task["unified"]
        if set(levels) - set(range(len(settings["speeds_m_s"]["C"]))) or not levels:
            raise ValueError("需要有效的 C 阶段速度档。")
        missions = evaluation_missions(settings, "C", selected)
        yaw_limit = task["precision"]["yaw_levels_deg"]["C"][-1]
        for level in levels:
            rows = []
            for seed, (kind, mode, _) in zip(selected, missions, strict=True):
                obs, _ = env.reset(seed=seed, evaluation_yaw_deg=yaw_limit, mission=(kind, mode, level))
                rows.append(_rollout(model, env, seed, obs))
            panels[f"C{level + 1}"] = {
                "speed_level": level,
                "track_limit_m_s": settings["speeds_m_s"]["C"][level],
                "race_limit_m_s": settings["speeds_m_s"]["C"][level] * settings["race_multiplier"],
                "rows": rows,
                "summary": {name: _summary(group) for name, group in _groups(rows).items()},
            }
        if env.unwrapped.environment_steps or env.unwrapped.curriculum_state()["course_results"]:
            raise RuntimeError("独立评估推进了训练或课程计数。")
    return {
        "simulation": "PyBullet DIRECT",
        "policy": "deterministic",
        "seeds": list(selected),
        "dimensions": int(env.observation_space.shape[0]),
        "panels": panels,
    }


def _paired_estimate(values):
    """Intervals resample routes, conditional on the tested weights and seed panel."""
    changes = np.asarray(values, dtype=np.float64)
    result = {"n": len(changes), "delta": _describe(changes.tolist()), "ci95": None}
    if len(changes) >= 2:
        rng = np.random.default_rng(2718)
        sample_means = rng.choice(changes, size=(4000, len(changes)), replace=True).mean(axis=1)
        result["ci95"] = np.quantile(sample_means, [0.025, 0.975]).tolist()
    return result


def _paired_success_estimate(pairs):
    count = len(pairs)
    if not count:
        return {"n": 0, "delta": None, "ci95": None}
    recovered = sum(not a["task_success"] and b["task_success"] for a, b in pairs)
    lost = sum(a["task_success"] and not b["task_success"] for a, b in pairs)
    z = NormalDist().inv_cdf(0.9875)

    def score_interval(events):
        rate = events / count
        denominator = 1 + z * z / count
        center = (rate + z * z / (2 * count)) / denominator
        margin = z * sqrt((rate * (1 - rate) + z * z / (4 * count)) / count) / denominator
        return max(0.0, center - margin), min(1.0, center + margin)

    # Bound the difference of the two discordant probabilities. This retains
    # sampling uncertainty when a small panel happens to have no discordances.
    recovered_low, recovered_high = score_interval(recovered)
    lost_low, lost_high = score_interval(lost)
    return {"n": count, "delta": 100.0 * (recovered - lost) / count,
            "ci95": [100.0 * (recovered_low - lost_high), 100.0 * (recovered_high - lost_low)]}


def compare_reference_policies(baseline_evaluation, candidate_evaluation):
    """Compare against 23D using identical routes and initial states."""
    baseline = baseline_evaluation["panels"]
    candidate = candidate_evaluation["panels"]
    if baseline.keys() != candidate.keys() or baseline_evaluation["seeds"] != candidate_evaluation["seeds"]:
        raise ValueError("评估档位或种子不一致。")
    paired = {}
    for panel in baseline:
        first, second = baseline[panel]["rows"], candidate[panel]["rows"]
        if len(first) != len(second) or any(
            a.get(key) != b.get(key) for a, b in zip(first, second, strict=True) for key in PAIR_KEYS
        ):
            raise ValueError(f"{panel} 的航线、档位或初始状态不一致。")
        groups = _groups(second)
        paired[panel] = {}
        for name, rows in _groups(first).items():
            pairs = list(zip(rows, groups[name], strict=True))
            full = [(a, b) for a, b in pairs if _full_tracking(a) and _full_tracking(b)]
            paired[panel][name] = {
                "episodes": len(pairs),
                "matched_complete_tracking_windows": len(full),
                "baseline_only_complete_tracking_windows": sum(
                    _full_tracking(a) and not _full_tracking(b) for a, b in pairs
                ),
                "candidate_only_complete_tracking_windows": sum(
                    not _full_tracking(a) and _full_tracking(b) for a, b in pairs
                ),
                "new_failures": [a["seed"] for a, b in pairs if a["task_success"] and not b["task_success"]],
                "recovered": [a["seed"] for a, b in pairs if not a["task_success"] and b["task_success"]],
                "success_delta_pp": _paired_success_estimate(pairs),
                **{metric: _paired_estimate([
                    (b[key] - a[key]) * scale for a, b in full if a.get(key) is not None and b.get(key) is not None
                ]) for metric, (key, scale) in TRACKING_METRICS.items()},
            }
    return paired


def render_reference_report(evaluations, comparisons):
    """Return compact Markdown after all candidate and baseline records are available."""

    def formatted(value):
        return "—" if value is None else f"{value:.2f}"

    def count(summary, name):
        return f"{summary[name]}/{summary['episodes']}"

    lines = ["## 关闭探索的配对仿真", ""]
    baseline = next(iter(evaluations.values()))
    for panel, settings in baseline["panels"].items():
        lines.extend([
            f"### {panel} · 高速参考速度上限 {settings['race_limit_m_s']:.4f} m/s",
            "",
            "| 观测维数 | 高速成功 | 高速跑满 | 完整跟踪 | 位置 RMSE cm | 位置 P95 cm | "
            "位置峰值 cm | 航向 RMSE ° | 航向峰值 ° | 固定 | 切向 | 独立 | 普通跟踪 | 悬停 | 航向调整 | 位置转移 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for dimensions, result in evaluations.items():
            groups = result["panels"][panel]["summary"]
            race = groups["race"]
            row = [str(dimensions), count(race, "successes"), count(race, "completed"),
                   count(race, "full_tracking_windows")]
            row.extend(formatted(race[name]) for name in (
                "position_rmse_cm", "position_p95_cm", "position_peak_cm", "yaw_rmse_deg", "yaw_peak_deg"
            ))
            row.extend(count(groups[f"race/{mode}"], "successes") for mode in MODES)
            row.extend(count(groups[task], "successes") for task in ("track", "hover", "yaw", "transfer"))
            lines.append("| " + " | ".join(row) + " |")
        lines.extend([
            "",
            "| 观测维数 | 高速完整配对数 | 成功率变化（百分点） | 位置 RMSE 差 cm（95% 区间） | "
            "航向 RMSE 差 °（95% 区间） |",
            "|---:|---:|---:|---:|---:|",
        ])
        for dimensions, result in comparisons.items():
            race = result[panel]["race"]

            def interval(key):
                item = race[key]
                center = formatted(item["delta"])
                bounds = item["ci95"]
                return center if bounds is None else f"{center} [{bounds[0]:.2f}, {bounds[1]:.2f}]"

            lines.append(
                f"| {dimensions} | {race['matched_complete_tracking_windows']} | "
                f"{interval('success_delta_pp')} | {interval('position_rmse_cm')} | {interval('yaw_rmse_deg')} |"
            )
        lines.extend([
            "",
            "| 观测维数 | 高速航向 | 成功 | 完整跟踪 | 位置 RMSE cm | 航向 RMSE ° | 航向峰值 ° |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ])
        for dimensions, result in evaluations.items():
            groups = result["panels"][panel]["summary"]
            for mode, label in zip(MODES, ("固定", "切向", "独立"), strict=True):
                heading = groups[f"race/{mode}"]
                row = [str(dimensions), label, count(heading, "successes"),
                       count(heading, "full_tracking_windows")]
                row.extend(formatted(heading[name]) for name in (
                    "position_rmse_cm", "yaw_rmse_deg", "yaw_peak_deg"
                ))
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.append("配对差值为各组减去 23 维基准，误差差值为负表示更准。"
                 "误差均值使用完整跟踪段，配对误差要求同一航线两组都完成跟踪段。"
                 "成功率包含提前终止，区间使用配对结果不一致的比例估计。"
                 "误差区间按测试航线配对重采样，衡量当前这批权重的路线差异。")
    return "\n".join(lines) + "\n"
