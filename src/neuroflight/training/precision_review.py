"""Deterministic, fixed-seed testing of full course ranges in disposable DIRECT clients."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import torch

from neuroflight.envs.goal_v2_task import COURSE_STAGES
from .artifacts import MANIFEST_LIMIT_BYTES, read_local
from .checkpoints import config_sha256, restore_latest
from .goal_evaluation import _validate_seeds
from .goal_v2_evaluation import _rollout, reference_sensitivity_summary
from .managed import _model, _training_threads
from .managed_config import resolve_frozen_configuration
from .reference_ablation_env import make_position_yaw_environment
from .review_selection import summarize_modes


def load_review_model(run_dir, config, resolved, seed, checkpoint_id):
    """Restore into a disposable loader, never into the evaluation environment."""
    skipped = []
    with closing(make_position_yaw_environment(configuration=resolved, task=config["goal_task_v2"],
                                              config=config)) as loader:
        model = _model(config, loader, seed, inference=True)
        saved = restore_latest(run_dir, config, model, lambda p, e: skipped.append([p, e]),
                               checkpoint_id=checkpoint_id)
        model.policy.set_training_mode(False)
    return model, saved, skipped


def panel_environment(resolved, task, stage, *, config=None):
    panel_task = {**task, "curriculum": {**task["curriculum"], "initial_stage": stage, "max_stage": stage}}
    return make_position_yaw_environment(configuration=resolved, task=panel_task, config=config or {})


def review_course(run_dir: Path, config: dict, *, seeds=None, checkpoint_id=None, stages=COURSE_STAGES, trajectory=None,
                  diagnostic_level=None):
    selected = _validate_seeds(seeds)
    task = config.get("goal_task_v2", {})
    if not task.get("precision") or not stages or any(s not in COURSE_STAGES for s in stages):
        raise ValueError("请为精度 PPO 选择 A、B 或 C 课程。")
    resolved = resolve_frozen_configuration(config)
    if trajectory is not None:
        from neuroflight.envs.trajectory import evaluation_task
        task = evaluation_task(task, resolved, trajectory)
    if diagnostic_level is not None:
        if (not task.get("unified") or len(stages) != 1 or type(diagnostic_level) is not int
                or not 0 <= diagnostic_level < len(task["unified"]["speeds_m_s"][stages[0]])):
            raise ValueError("同档诊断需要一个统一 Actor 阶段和有效的速度档。")
    measure_reference = config["contract"].get("observation_dimensions") in (30, 32)
    results = {}
    with _training_threads(1), torch.inference_mode():
        model, saved, skipped = load_review_model(run_dir, config, resolved, selected[0], checkpoint_id)
        raw = read_local(run_dir / saved["path"] / "manifest.json", MANIFEST_LIMIT_BYTES)
        manifest = json.loads(raw)
        state = manifest["curriculum_state"]
        for stage in stages:
            # Independent sampler, no restored episode or promotion history.
            rows = []
            mixed = task.get("unified")
            if mixed:
                from neuroflight.envs.unified_course import evaluation_missions
                missions = evaluation_missions(mixed, stage, selected)
                if diagnostic_level is not None:
                    # Keep the exact seed-to-mission assignment of the qualification panel.
                    missions = [(kind, mode, diagnostic_level) for kind, mode, _ in missions]
            with closing(panel_environment(resolved, task, stage, config=config)) as env:
                limit = task["precision"]["yaw_levels_deg"][stage][-1]
                for i, seed in enumerate(selected):
                    probe = {"mission": missions[i]} if mixed else {}
                    obs, _ = env.reset(seed=seed, evaluation_yaw_deg=limit, **probe)
                    rows.append(_rollout(model, env, seed, obs, measure_reference=measure_reference))
                if env.environment_steps or env.curriculum_state()["course_results"]:
                    raise RuntimeError("独立评估不得推进训练计数。")
            full = [r for r in rows if r["completed_horizon"]]
            results[stage] = {
                "yaw_limit_deg": limit, "episodes": len(rows), "completed": len(full),
                "successes": sum(r["task_success"] for r in rows),
                "gates": {k: sum(r[k+"_success"] for r in rows) for k in (
                    "position", "linear_speed", "tilt", "yaw", "angular_speed")},
                "mean_return": fmean(r["return"] for r in rows),
                "mean_hold_s": fmean(r["tail_stable_s"] for r in rows),
                "mean_steady_m_full": fmean(r["steady_state_error_m"] for r in full) if full else None,
                "mean_yaw_deg_full": fmean(r["steady_state_yaw_error_deg"] for r in full) if full else None,
                "rows": rows,
            }
            if measure_reference:
                results[stage]["reference_input_sensitivity"] = reference_sensitivity_summary(rows)
            if mixed:
                from neuroflight.envs.unified_course import summary
                stats = summary(mixed, stage, [r["task_success"] for r in rows],
                                [r["task_kind"] for r in rows], [r["yaw_mode"] for r in rows])
                results[stage].update(stats, speed_level=missions[0][-1],
                                      hover_passes=sum(r["hover_success"] for r in rows))
                # Keep all rollouts for joint success. Inapplicable stationary
                # probes must not distort trajectory accuracy or heading quotas.
                rows = [r for r in rows if r["route_completed"] is not None]
            if "trajectory" in task:
                complete = [r for r in rows if r["route_completed"]]
                if "yaw_peak_deg" in task["trajectory"]:
                    # Do not discard the very flights that missed a timed waypoint.
                    complete = [r for r in rows if r["tracking_gate_results"] is not None]
                    results[stage].update(
                        heading_modes=stats["heading_modes"] if mixed else summarize_modes(rows, task["trajectory"]["motion"]),
                        tracking_windows=len(complete),
                        tracking_gate_passes={name: sum(r["tracking_gate_results"][name] for r in complete)
                                              for name in ("rmse_m", "p95_m", "peak_m", "waypoint_m",
                                                           "yaw_rmse_deg", "yaw_peak_deg")},
                        **{"mean_"+key: fmean(r[key] for r in complete) if complete else None
                           for key in ("tracking_p95_m", "tracking_yaw_rmse_rad", "tracking_yaw_peak_rad",
                                       "tracking_waypoint_peak_m")},
                    )
                moved = [r for r in rows if r["tracking_rmse_m"] is not None]
                results[stage].update(
                    routes_completed=sum(r["route_completed"] for r in rows),
                    **{f"mean_tracking_{axis}_rmse_m": (
                        fmean(r[f"tracking_{axis}_rmse_m"] for r in complete)
                        if complete and complete[0][f"tracking_{axis}_rmse_m"] is not None else None
                    ) for axis in ("along", "lateral", "height")},
                    movement_samples=len(moved),
                    mean_observed_tracking_rmse_m=fmean(r["tracking_rmse_m"] for r in moved) if moved else None,
                    tracking_passes=sum(r["tracking_precision_success"] for r in rows),
                    hover_passes=sum(r["hover_success"] for r in results[stage]["rows"]),
                    mean_tracking_rmse_m=fmean(r["tracking_rmse_m"] for r in complete) if complete else None,
                    max_tracking_peak_m=max((r["tracking_peak_m"] for r in complete), default=None),
                    mean_speed_rmse_m_s=fmean(r["tracking_speed_rmse_m_s"] for r in complete) if complete else None,
                )
    return {
        **({"evaluation_task": task, "evaluation_task_sha256": config_sha256(task),
            "contract": config["contract"]} if "trajectory" in task else {}),
        **({"diagnostic_level": diagnostic_level} if diagnostic_level is not None else {}),
        "run_id": run_dir.name, "config_sha256": config_sha256(config), "seeds": selected,
        "policy": "deterministic", "simulation": "PyBullet DIRECT", "checkpoint": saved["path"],
        "step": saved["step"], "manifest_sha256": sha256(raw).hexdigest(),
        "model_sha256": manifest["files"]["model.zip"]["sha256"], "skipped": skipped,
        "course_stage": state["course_stage"], "yaw_limit_deg": state["yaw_limit_deg"],
        "training_successes": sum(state["course_results"]), "training_window": len(state["course_results"]),
        "stages": results,
    }
