"""独立运行固定目标评估，以只读方式载入正式 PPO 检查点。"""

from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from stable_baselines3 import PPO
import torch

from neuroflight.envs.goal import GoalConditionedEnv
from neuroflight.sim.pybullet.airframe import Vec3

from .artifacts import MANIFEST_LIMIT_BYTES, read_local
from .checkpoints import config_sha256, restore_latest
from .managed import _model, _training_threads
from .managed_config import resolve_frozen_configuration


EVALUATION_MAX_EPISODE_STEPS = 500
EVALUATION_SEEDS = (1001, 1002, 1003, 1004, 1005)
ORIGIN_M = (0.0, 0.0, 1.0)
CASES = (
    ("A", (1.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
    ("B", ORIGIN_M, (1.0, 1.0, 1.0)),
    ("C", ORIGIN_M, (-1.0, 1.0, 1.0)),
    ("D", ORIGIN_M, (0.0, 0.0, 1.5)),
    ("E", ORIGIN_M, (0.8, -0.6, 1.2)),
)
METRIC_FIELDS = (
    "position_rmse_m", "first_100_position_rmse_m", "middle_100_position_rmse_m",
    "last_100_position_rmse_m", "steady_state_error_m", "tilt_rms_deg",
    "linear_speed_rms_m_s", "angular_speed_rms_rad_s", "thrust_command_rate_rms_n_s", "thrust_rate_rms_n_s",
    "action_rate_rms_per_s", "arrival_time_s", "overshoot_m",
)
SUCCESS_FIELDS = {
    "task_success_rate": "task_success",
    "position_precision_success_rate": "position_precision_success",
    "hover_success_rate": "hover_success",
    "completed_horizon_rate": "completed_horizon",
    "full_500_step_success_rate": "full_500_step_success",
}


def _validate_seeds(seeds: list[int] | None) -> tuple[int, ...]:
    if seeds is None:
        return EVALUATION_SEEDS
    if not seeds or any(type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF for seed in seeds):
        raise ValueError("评估种子必须是 0 至 4294967295 之间的整数。")
    if len(set(seeds)) != len(seeds):
        raise ValueError("评估种子不能重复。")
    return tuple(seeds)


def _episode(model: PPO, env: GoalConditionedEnv, seed: int, initial: Vec3, target: Vec3) -> dict:
    options = {
        "initial_position_m": initial,
        "target_position_m": target,
        "perturb_initial_state": True,
        "max_episode_steps": EVALUATION_MAX_EPISODE_STEPS,
    }
    observation, reset_info = env.reset(seed=seed, options=options)
    rewards = []
    terminated = truncated = False
    while not (terminated or truncated):
        action = model.predict(observation, deterministic=True)[0]
        observation, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
    return {
        **info["episode_metrics"],
        "seed": seed,
        "return": sum(rewards),
        "mean_reward_per_step": fmean(rewards),
        "length": len(rewards),
        "simulated_seconds": info["time_s"],
        "terminated": terminated,
        "truncated": truncated,
        "end_reason": info["end_reason"],
        "initial_orientation_xyzw": reset_info["orientation_xyzw"],
        "initial_linear_velocity_world_m_s": reset_info["linear_velocity_world"],
        "initial_angular_velocity_body_rad_s": reset_info["angular_velocity_body"],
    }


def _summary(episodes: list[dict]) -> dict:
    summary = {
        "episode_count": len(episodes),
        "mean_return": fmean(episode["return"] for episode in episodes),
        "mean_reward_per_step": fmean(episode["mean_reward_per_step"] for episode in episodes),
        "mean_episode_length": fmean(episode["length"] for episode in episodes),
        "end_reasons": dict(Counter(episode["end_reason"] for episode in episodes)),
        "arrival_rate": fmean(episode["arrival_time_s"] is not None for episode in episodes),
        **{name: fmean(episode[field] for episode in episodes) for name, field in SUCCESS_FIELDS.items()},
    }
    for field in METRIC_FIELDS:
        values = [episode[field] for episode in episodes if episode[field] is not None]
        summary[f"mean_{field}"] = fmean(values) if values else None
        summary[f"{field}_sample_count"] = len(values)
    return summary


def evaluate_goal_run(
    run_dir: Path, config: dict, *, seeds: list[int] | None = None, checkpoint_id: str | None = None,
) -> dict:
    """按固定 A–E 场景评估，始终运行最多 500 个决策步，返回报告供调用方保存。"""
    goal_task = config.get("goal_task")
    if config.get("algo") != "ppo" or not isinstance(goal_task, dict):
        raise ValueError("请选择使用目标条件环境进行训练的 PPO 实验。")
    selected_seeds = _validate_seeds(seeds)
    run_dir = Path(run_dir).expanduser().resolve()
    resolved = resolve_frozen_configuration(config)
    failures = []
    cases = []
    with _training_threads(1), closing(GoalConditionedEnv(configuration=resolved, task=goal_task)) as env:
        model = _model(config, env, selected_seeds[0])
        restored = restore_latest(
            run_dir, config, model, lambda path, message: failures.append({"path": path, "message": message}),
            checkpoint_id=checkpoint_id,
        )
        manifest_bytes = read_local(run_dir / restored["path"] / "manifest.json", MANIFEST_LIMIT_BYTES)
        model_hash = json.loads(manifest_bytes)["files"]["model.zip"]["sha256"]
        with torch.inference_mode():
            for case_id, initial, target in CASES:
                episodes = [_episode(model, env, seed, initial, target) for seed in selected_seeds]
                cases.append({
                    "id": case_id,
                    "initial_position_m": initial,
                    "target_position_m": target,
                    "episodes": episodes,
                    "summary": _summary(episodes),
                })

    control_period_s = resolved.airframe.physics_dt * resolved.airframe.control_substeps
    return {
        "format_version": 1,
        "suite": "heldout-position-control-v1",
        "priority_case": "B",
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "checkpoint": {
            **restored, "model_sha256": model_hash, "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        },
        "skipped_checkpoints": failures,
        "config_sha256": config_sha256(config),
        "contract": config["contract"],
        "runtime_versions": config["runtime_versions"],
        "vehicle_sha256": config["vehicle_sha256"],
        "scene_sha256": config["scene_sha256"],
        "training_task": goal_task,
        "evaluation_max_episode_steps": EVALUATION_MAX_EPISODE_STEPS,
        "control_hz": 1 / control_period_s,
        "episode_limit_simulated_seconds": EVALUATION_MAX_EPISODE_STEPS * control_period_s,
        "physics_dt_s": resolved.airframe.physics_dt,
        "physics_substeps_per_action": resolved.airframe.control_substeps,
        "simulation": "PyBullet DIRECT",
        "policy": "deterministic",
        "seeds": list(selected_seeds),
        "reset": {"fixed_initial_position": True, "fixed_target_position": True, "perturb_initial_state": True},
        "metric_definitions": {
            "arrival_time_s": "第一次连续满足到达阈值和稳定时长的时刻。",
            "steady_state_error_m": "回合最后至多 100 步的平均位置误差。",
            "tilt_rms_deg": "机体上轴与世界上轴所成角度的均方根。",
            "overshoot_m": "沿起点到目标方向超过目标的最大距离。初始位置等于目标时记为空值。",
            "task_success_rate": "到达目标、跑满时限且在回合结束前持续满足全部悬停条件的比例。",
            "position_precision_success_rate": "跑满时限且末段平均位置误差在阈值内的比例。",
            "full_500_step_success_rate": "任务成功且完成 500 步的比例。",
        },
        "cases": cases,
    }
