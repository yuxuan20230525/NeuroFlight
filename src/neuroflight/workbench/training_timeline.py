"""Read-only course history and compact workstation status."""
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from shutil import disk_usage
from time import monotonic
import json

from fastapi import APIRouter, Request

from .training_api import _registry, _translate

router = APIRouter()


def _record_courses(db, run_id, stages, control_dt, restored):
    groups = {(s, i): {"stage": s, "level": i, "speed_m_s": speed,
                       "episodes": 0, "successes": 0, "sim_seconds": 0.,
                       "first_step": None, "last_step": None, "tasks": {}}
              for s, speeds in stages.items() for i, speed in enumerate(speeds)}
    current = None
    with closing(db.execute(
            """SELECT attempt_id,start_step,
                      json_extract(sample,'$.course_stage'), json_extract(sample,'$.speed_level'),
                      json_extract(sample,'$.task_kind'), json_extract(metrics,'$.task_success'),
                      json_extract(metrics,'$.step'), json_extract(metrics,'$.length')
               FROM episodes WHERE run_id=? AND metrics IS NOT NULL ORDER BY id""", (run_id,))) as rows:
        for attempt, start, stage, level, task, success, end, length in rows:
            key = (stage, level)
            if key not in groups or type(end) is not int or end > restored.get(attempt, end):
                continue
            row = groups[key]
            row["first_step"] = start if row["first_step"] is None else min(start, row["first_step"])
            row["last_step"] = end if row["last_step"] is None else max(end, row["last_step"])
            row["episodes"] += 1
            row["successes"] += success == 1
            row["sim_seconds"] += (length if isinstance(length, int) else end - start) * control_dt
            if isinstance(task, str):
                values = row["tasks"].setdefault(task, {"episodes": 0, "successes": 0})
                values["episodes"] += 1
                values["successes"] += success == 1
            current = key
    return list(groups.values()), current


@lru_cache(maxsize=32)
def _timeline(registry_root, run_id, ttl_bucket):
    from neuroflight.training.registry import Registry

    registry = Registry(registry_root)
    with registry.connect() as db:
        row = registry._row(db, run_id)
        config = json.loads(row["config"] or "{}")
        task = config.get("goal_task_v2") or {}
        flight = task.get("unified")
        if not flight:
            return {"available": False, "gears": []}
        course = task["curriculum"]
        physics = config["resolved_physics"]
        attempts = db.execute("SELECT attempt_id,start_step FROM attempts WHERE run_id=? ORDER BY attempt_id",
                              (run_id,)).fetchall()
        cutoffs = {}
        for i, (attempt, _) in enumerate(attempts[:-1]):
            cutoffs[attempt] = min(r["start_step"] for r in attempts[i + 1:])
        stages = {s: flight["speeds_m_s"][s] for s in ("A", "B", "C")
                  if course["initial_stage"] <= s <= course["max_stage"]}
        gears, current = _record_courses(db, run_id, stages,
                                         physics["physics_dt_s"] * physics["control_substeps"], cutoffs)
        progress = next((p for (p,) in db.execute(
            """SELECT json_extract(payload,'$.curriculum_progress') FROM metrics
               WHERE run_id=? ORDER BY id DESC LIMIT 50""", (run_id,)) if p), None)
        if progress:
            summary = json.loads(progress)
            current = (summary["stage"], summary.get("speed_level", 0))
        if current not in {(g["stage"], g["level"]) for g in gears}:
            current = (course["initial_stage"], 0)
        active_status = row["status"]
    for gear in gears:
        key = (gear["stage"], gear["level"])
        gear["state"] = ("current" if key == current and active_status != "completed" else
                         "final" if key == current else "passed" if key < current and gear["episodes"]
                         else "future")
        gear["race_speed_m_s"] = (gear["speed_m_s"] * flight["race_multiplier"]
                                  if flight["mix_percent"][gear["stage"]]["race"] else None)
        gear["yaw_limit_deg"] = task["precision"]["yaw_levels_deg"][gear["stage"]][-1]
        gear["sim_seconds"] = round(gear["sim_seconds"], 2)
    return {"available": True, "gears": gears, "through_step": row["step"]}


@router.get("/api/training/runs/{run_id}/timeline")
def course_timeline(run_id: str, request: Request):
    return _translate(lambda: _timeline(_registry(request).root, run_id, int(monotonic() / 30)))


def _manifest_time(folder: Path, checkpoint: str):
    path = folder / checkpoint / "manifest.json"
    if not path.is_relative_to(folder / "checkpoints") or path.resolve() != path:
        return None
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _status(registry):
    with registry.connect() as db:
        row = db.execute("""SELECT r.*,m.display_name FROM runs r LEFT JOIN run_metadata m ON m.run_id=r.id
                            WHERE r.status IN ('running','starting','pausing','stopping')
                            AND m.deleted_at IS NULL ORDER BY r.updated_at DESC LIMIT 1""").fetchone()
        usage = disk_usage(registry.root)
        result = {"run": None, "storage": {"free_bytes": usage.free, "total_bytes": usage.total}}
        if row is None:
            return result
        config = json.loads(row["config"])
        points = db.execute(
            """SELECT c.path,c.step,c.attempt_id FROM checkpoints c
               WHERE c.run_id=? AND NOT EXISTS (
                 SELECT 1 FROM invalid_checkpoints b WHERE b.run_id=c.run_id AND b.path=c.path)
               ORDER BY c.attempt_id DESC,c.step DESC LIMIT 12""", (row["id"],)).fetchall()
        speed = None
        if len(points) >= 2 and row["status"] == "running":
            folder = registry.run_path(row["id"])
            recent = points[0]
            now = _manifest_time(folder, recent["path"])
            if recent["attempt_id"] == row["attempt_id"] and now is not None:
                for earlier in reversed(points[1:]):
                    if earlier["attempt_id"] != recent["attempt_id"]:
                        continue
                    then = _manifest_time(folder, earlier["path"])
                    if then is not None and 15 <= now - then <= 600 and recent["step"] > earlier["step"]:
                        speed = (recent["step"] - earlier["step"]) / (now - then)
                        break
        result["run"] = {
            "id": row["id"], "name": row["display_name"], "status": row["status"],
            "step": row["step"], "target_steps": config.get("steps"), "steps_per_second": speed,
            "eta_s": max(0, config["steps"] - row["step"]) / speed if speed else None,
            "cpu_percent": row["cpu_percent"], "rss_bytes": row["rss_bytes"],
            "checkpoint": dict(points[0]) if points else None,
        }
        return result


@router.get("/api/workstation/status")
def workstation_status(request: Request):
    return _translate(lambda: _status(_registry(request)))


@router.get("/api/training/runs/{run_id}/reviewed-model")
def reviewed_model(run_id: str, request: Request):
    """Rank complete, comparable panels without selecting a preview or starting evaluation."""
    from neuroflight.training.review_selection import panel_passes
    from .policy_preview import _best_in_run

    def read():
        registry = _registry(request)
        with registry.connect() as db:
            row = registry._row(db, run_id)
            config = json.loads(row["config"] or "{}")
            task = config.get("goal_task_v2") or {}
            folder = registry.run_path(run_id)
            if not task.get("precision") or folder.is_symlink():
                return {"model": None}
            choice = _best_in_run(db, folder, config, frozen_task=True)
            if choice is None:
                return {"model": None}
            return {"model": {"step": choice.review["step"], "checkpoint": choice.review["checkpoint"],
                              "stages": {stage: {"successes": record["successes"], "episodes": record["episodes"]}
                                         for stage, record in choice.review["stages"].items()},
                              "screening_passed": panel_passes(choice.review, "ABC", task),
                              "unified": bool(task.get("unified"))}}

    return _translate(read)
