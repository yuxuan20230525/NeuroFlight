"""只读仿真目录。每次只在同一实验的完整独立评估中选优。"""

from contextlib import closing
import json
import re
import sqlite3

from neuroflight.training.task_catalog import identify
from neuroflight.training.artifacts import training_data_directory
from neuroflight.training.managed_config import resolve_frozen_configuration
from neuroflight.training.review_selection import panel_passes
from .policy_preview import STAGES, _best_in_run, best_candidate, empty_registry, trajectory_candidate


_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
_INVALID_RECORD = (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError)


def _review(db, folder, config):
    task = config.get("goal_task_v2") or {}
    if config.get("algo") != "ppo" or not task.get("precision") or folder.is_symlink():
        return None
    # Same frozen-task screening panel and ranking as /training/runs/{id}/reviewed-model.
    return _best_in_run(db, folder, config, frozen_task=True)


def reviewed_candidate(data_dir, run_id):
    """Revalidate the selected winner at launch. Never substitute a newer checkpoint."""
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("无效的实验编号。")
    root = training_data_directory(data_dir)
    database = root / "experiments.sqlite3"
    if database.is_file() and not (root / "experiments").is_symlink():
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("""SELECT r.config FROM runs r LEFT JOIN run_metadata m ON m.run_id=r.id
                                WHERE r.id=? AND m.deleted_at IS NULL""", (run_id,)).fetchone()
            if row:
                try:
                    candidate = _review(db, root / "experiments" / run_id, json.loads(row[0]))
                    if candidate:
                        resolve_frozen_configuration(candidate.config)
                        return candidate
                except _INVALID_RECORD as exc:
                    raise ValueError("无法校验该实验的独立评估记录。") from exc
    raise ValueError("该实验没有通过完整性校验的三阶段独立评估。")


def _checkpoint(candidate):
    return {key: candidate.review[key] for key in ("checkpoint", "step", "model_sha256")}


def _screening(candidate):
    if not candidate:
        return None
    review = candidate.review
    return {
        **_checkpoint(candidate),
        "screening_passed": panel_passes(review, STAGES, candidate.config["goal_task_v2"]),
        "stages": {stage: {key: item[key] for key in ("successes", "episodes")}
                   for stage, item in review["stages"].items()},
    }


def catalog(data_dir=None):
    """Oldest visible model is #001. A newly created run never renumbers older models."""
    from .preview_routes import preview_presets

    root = training_data_directory(data_dir)
    database = root / "experiments.sqlite3"
    if not database.is_file() or (root / "experiments").is_symlink():
        return {"models": []}

    hover = best_candidate(root)
    models = []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        if empty_registry(db):
            return {"models": []}
        rows = db.execute("""SELECT r.id, r.config, r.created_at, m.display_name, r.status
                             FROM runs r LEFT JOIN run_metadata m ON m.run_id=r.id
                             WHERE m.deleted_at IS NULL ORDER BY r.created_at, r.id""").fetchall()
        for run_id, raw, created_at, name, status in rows:
            if not _RUN_ID.fullmatch(run_id):
                continue
            try:
                config = json.loads(raw)
                task = config.get("goal_task_v2") or {}
                trajectory = task.get("trajectory")
                if hover and run_id == hover.folder.name:
                    latest = None  # The hover baseline is only offered via independent review.
                    best = _screening(hover)
                elif trajectory and config.get("algo") == "ppo":
                    latest = _checkpoint(trajectory_candidate(root, run_id))
                    try:
                        best = _screening(_review(db, root / "experiments" / run_id, config))
                    except _INVALID_RECORD:
                        best = None  # A broken review must not hide a verified latest checkpoint.
                else:
                    continue
                models.append({
                    "number": len(models) + 1, "run_id": run_id,
                    "display_name": name or run_id, "created_at": created_at, "status": status,
                    "kind": "trajectory" if trajectory else "hover",
                    "dimensions": config["contract"]["observation_dimensions"], "task_version": identify(config),
                    "unified": bool(task.get("unified")), "motion": bool(trajectory and trajectory.get("motion")),
                    "best": best, "latest": latest,
                    "presets": {stage: preview_presets(config, stage) for stage in STAGES},
                })
            except _INVALID_RECORD:
                continue
    return {"models": models[::-1]}
