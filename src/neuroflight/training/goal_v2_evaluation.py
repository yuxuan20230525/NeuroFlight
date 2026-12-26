"""Evaluate frozen v2 policies across the final speed and yaw ranges."""

from collections import Counter
from contextlib import closing
from functools import partial
from hashlib import sha256
import json
from math import dist, hypot, pi, sqrt
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from neuroflight.envs.goal_v2 import PositionYawEnv

from .artifacts import MANIFEST_LIMIT_BYTES, read_local
from .checkpoints import config_sha256, restore_latest
from .goal_evaluation import CASES, _validate_seeds
from .managed import _model, _training_threads
from .managed_config import STABLE_ARRIVAL_PPO_RECIPE, resolve_frozen_configuration


DISTANCE_BANDS_M = ((0.0, 0.25), (0.25, 0.75), (0.75, None))
REFERENCE_SENSITIVITY_INTERVAL = 25
REFERENCE_INPUT_GROUPS = {
    "linear_acceleration": slice(23, 26),
    "yaw_acceleration": slice(26, 27),
    "future_position": slice(27, 30),
    "future_yaw": slice(30, 32),
    "all": slice(23, None),
}


def _directions(caps):
    horizontal = caps["max_horizontal_m_s"] / sqrt(2)
    vertical = caps["max_vertical_m_s"]
    diagonal = np.array([horizontal, horizontal, vertical])
    length = np.linalg.norm(diagonal)
    diagonal = diagonal / length if length else np.ones(3) / sqrt(3)
    return (
        ("east", (1, 0, 0)), ("west", (-1, 0, 0)), ("north", (0, 1, 0)),
        ("south", (0, -1, 0)), ("up", (0, 0, 1)), ("down", (0, 0, -1)),
        ("diagonal_up", tuple(diagonal)), ("diagonal_down", (*diagonal[:2], -diagonal[2])),
    )


def _velocity(direction, fraction, caps):
    horizontal = hypot(*direction[:2])
    vertical = abs(direction[2])
    max_speed = min(caps["max_speed_m_s"],
                    caps["max_horizontal_m_s"] / horizontal if horizontal else float("inf"),
                    caps["max_vertical_m_s"] / vertical if vertical else float("inf"))
    return tuple(map(float, np.asarray(direction) * (fraction * max_speed)))


def _reset_for_probe(env, seed, *, initial, target, yaw, velocity):
    candidates = dict.fromkeys((initial, (0.0, 0.0, 1.5), (0.0, 0.0, 2.5), (0.0, 0.0, 0.7)))
    for candidate in candidates:
        try:
            observation, _ = env.reset(seed=seed, options={
                "initial_position_m": candidate, "target_position_m": target, "target_yaw_rad": yaw,
                "initial_linear_velocity_world_m_s": velocity, "perturb_initial_state": True,
            })
        except ValueError as error:
            reason = str(error)
        else:
            return observation, candidate, None
    return None, None, reason


def _reference_control_changes(model, observation):
    """Measure action sensitivity at one held state without stepping any altered action."""
    groups = {k: v for k, v in REFERENCE_INPUT_GROUPS.items() if v.start < observation.size}
    batch = np.repeat(observation[None, :], 1 + len(groups), axis=0)
    for candidate, indices in zip(batch[1:], groups.values(), strict=True):
        candidate[indices] = 0.
    commands, _ = model.predict(batch, deterministic=True)
    return {group: float(delta) for group, delta in zip(
        groups, np.max(np.abs(commands[1:] - commands[0]), axis=1), strict=True,
    )}


def reference_sensitivity_summary(rows):
    """Summarize only sampled states with nonzero planned reference inputs."""
    summary = {}
    for group in REFERENCE_INPUT_GROUPS:
        items = [row["reference_input_sensitivity"][group] for row in rows
                 if group in row.get("reference_input_sensitivity", {})]
        samples = sum(item["samples"] for item in items)
        if samples:
            summary[group] = {
                "samples": samples,
                "mean_max_abs_action_delta": sum(
                    item["samples"] * item["mean_max_abs_action_delta"] for item in items
                ) / samples,
                "max_abs_action_delta": max(item["max_abs_action_delta"] for item in items),
            }
    return summary


def _rollout(model, env, seed, observation, *, observation_adapter=None, measure_reference=False):
    total_reward = 0.0
    sensitivity = {group: [] for group in REFERENCE_INPUT_GROUPS}
    for length in range(1, env.max_episode_steps + 1):
        policy_input = observation if observation_adapter is None else observation_adapter(observation)
        if measure_reference and (length - 1) % REFERENCE_SENSITIVITY_INTERVAL == 0:
            if policy_input.shape not in ((30,), (32,)):
                raise ValueError("预判诊断需要 30 或 32 维观测。")
            if np.any(policy_input[23:]):
                for group, change in _reference_control_changes(model, policy_input).items():
                    if np.any(policy_input[REFERENCE_INPUT_GROUPS[group]]):
                        sensitivity[group].append(change)
        observation, reward, terminated, truncated, info = env.step(model.predict(policy_input, deterministic=True)[0])
        total_reward += reward
        if terminated or truncated:
            return {
                **info["episode_metrics"],
                **({"reference_input_sensitivity": {
                    group: {"samples": len(values), "mean_max_abs_action_delta": fmean(values),
                            "max_abs_action_delta": max(values)}
                    for group, values in sensitivity.items() if values
                }} if measure_reference else {}),
                "seed": seed, "return": total_reward, "mean_reward_per_step": total_reward / length,
                "length": length, "end_reason": info["end_reason"], "simulated_seconds": info["time_s"],
                "initial_distance_m": dist(info["episode_metrics"]["initial_position_m"],
                                           info["episode_metrics"]["target_position_m"]),
                "terminated": terminated, "truncated": truncated,
            }
    raise RuntimeError("v2 评估回合未在冻结时限内结束。")


def _stable_arrival_input(observation, *, target_yaw):
    from .stable_reward_taper_monitor import taper_policy_observation
    from .stable_reward_target_frame import transform_observation

    return taper_policy_observation(transform_observation(observation, target_yaw))


def _distance_bands(episodes):
    means = {
        "mean_stable_confirmation_s": "stable_confirmation_s", "mean_tail_stable_s": "tail_stable_s",
        "task_success_rate": "task_success", "mean_position_rmse_m": "position_rmse_m",
        "mean_overshoot_m": "overshoot_m",
    }
    bands = []
    for low, high in DISTANCE_BANDS_M:
        group = [episode for episode in episodes if low <= episode["initial_distance_m"]
                 and (high is None or episode["initial_distance_m"] < high)]
        reported = {name: [e[field] for e in group if e.get(field) is not None] for name, field in means.items()}
        bands.append({
            "initial_distance_min_m": low, "initial_distance_max_exclusive_m": high, "episodes": len(group),
            "confirmed_episodes": len(reported["mean_stable_confirmation_s"]),
            "stability_metric_episodes": len(reported["mean_tail_stable_s"]),
            "overshoot_metric_episodes": len(reported["mean_overshoot_m"]),
            **{name: fmean(values) if values else None for name, values in reported.items()},
        })
    return bands


def evaluate_goal_v2_run(run_dir: Path, config: dict, *, seeds=None, checkpoint_id=None) -> dict:
    selected_seeds = _validate_seeds(seeds)
    resolved = resolve_frozen_configuration(config)
    task = config["goal_task_v2"]
    if "trajectory" in task:
        from .precision_review import review_course
        return review_course(run_dir, config, seeds=selected_seeds, checkpoint_id=checkpoint_id)
    recipe = config.get("ppo_training_recipe")
    use_stable_arrival = recipe == STABLE_ARRIVAL_PPO_RECIPE
    caps = task["speed_curriculum"]["stages"][2]
    failures = []
    episodes = []
    rejected = []
    fractions = (0.0, 1 / 3, 2 / 3, 1.0)
    headings = np.linspace(-pi, pi, 8, endpoint=False)
    directions = _directions(caps)
    with _training_threads(1), closing(PositionYawEnv(configuration=resolved, task=task)) as env:
        model = _model(config, env, selected_seeds[0], inference=True)
        restored = restore_latest(run_dir, config, model, lambda path, message: failures.append({
            "path": path, "message": message,
        }), checkpoint_id=checkpoint_id)
        manifest = read_local(run_dir / restored["path"] / "manifest.json", MANIFEST_LIMIT_BYTES)
        with torch.inference_mode():
            for seed in selected_seeds:
                for band, fraction in enumerate(fractions):
                    for index, (direction_name, direction) in enumerate(directions):
                        case, initial, target = CASES[(band + index + seed) % len(CASES)]
                        yaw = float(headings[(index + 3 * band + seed) % len(headings)])
                        velocity = _velocity(direction, fraction, caps)
                        spec = {
                            "seed": seed, "position_case": case, "speed_band": band, "speed_fraction": fraction,
                            "velocity_direction": direction_name, "target_yaw_rad": yaw,
                            "requested_initial_position_m": initial, "target_position_m": target,
                            "initial_linear_velocity_world_m_s": list(velocity),
                            "initial_speed_m_s": float(np.linalg.norm(velocity)),
                        }
                        if fraction and not spec["initial_speed_m_s"]:
                            rejected.append({**spec, "reason": "该方向的速度上限为零。"})
                            continue
                        observation, actual, reason = _reset_for_probe(
                            env, seed, initial=initial, target=target, yaw=yaw, velocity=velocity,
                        )
                        if reason is not None:
                            rejected.append({**spec, "reason": reason})
                            continue
                        adapter = partial(_stable_arrival_input, target_yaw=yaw) if use_stable_arrival else None
                        episode = _rollout(model, env, seed, observation, observation_adapter=adapter)
                        episodes.append({**spec, **episode, "relocated_start": actual != initial})
    bands = []
    for index, fraction in enumerate(fractions):
        group = [episode for episode in episodes if episode["speed_band"] == index]
        field_means = {
            "task_success_rate": "task_success", "position_success_rate": "position_success",
            "position_precision_success_rate": "position_precision_success", "yaw_success_rate": "yaw_success",
            "yaw_precision_success_rate": "yaw_precision_success", "mean_return": "return",
            "mean_position_rmse_m": "position_rmse_m",
        }
        bands.append({
            "speed_fraction": fraction, "episodes": len(group),
            "speed_norm_range_m_s": [min(e["initial_speed_m_s"] for e in group),
                                     max(e["initial_speed_m_s"] for e in group)] if group else None,
            **{name: fmean(e[field] for e in group) if group else None for name, field in field_means.items()},
            "end_reasons": dict(Counter(e["end_reason"] for e in group)),
        })
    return {
        "format_version": 1, "suite": "heldout-position-yaw-v2", "run_id": run_dir.name,
        "algo": config["algo"], "contract": config["contract"], "seeds": list(selected_seeds),
        "config_sha256": config_sha256(config), "vehicle_sha256": config["vehicle_sha256"],
        "scene_sha256": config["scene_sha256"], "runtime_versions": config["runtime_versions"],
        "checkpoint": {**restored, "manifest_sha256": sha256(manifest).hexdigest(),
                       "model_sha256": json.loads(manifest)["files"]["model.zip"]["sha256"]},
        "skipped_checkpoints": failures, "policy": "deterministic", "simulation": "PyBullet DIRECT",
        "max_episode_steps": task["max_episode_steps"], "episode_timing": config["episode_timing"],
        "success": task["success"], "full_speed_constraints": caps, "speed_bands": bands, "episodes": episodes,
        "initial_distance_bands": _distance_bands(episodes),
        **({"reward_scoring": config["reward_scoring"]} if "reward_scoring" in config else {}),
        **({"ppo_training_recipe": recipe} if use_stable_arrival else {}),
        "rejected_probes": rejected,
    }
