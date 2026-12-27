"""Read only indexed, independently reviewed precision PPO checkpoints."""

from contextlib import closing
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import secrets
import sqlite3

from neuroflight.configuration import config_sha256
from neuroflight.training.artifacts import MANIFEST_LIMIT_BYTES, MODEL_LIMIT_BYTES, read_local, training_data_directory
from neuroflight.training.managed_config import resolve_frozen_configuration
from neuroflight.training.review_selection import PANEL_SIZE, SCREENING_SEED, review_rank

STAGES = ("A", "B", "C")
PHASES = ("settle", "track", "hold")
GUIDE_POINTS = 321
TRACK_WIDTH = 11 + 3 * GUIDE_POINTS
FLIGHT_WIDTH = 6  # horizon, speed cap, heading mode, completed gates, gate count, gate radius
GATE_WIDTH = 6  # center and plane normal
# Non-negative episode metrics. Negative sentinels represent unavailable measurements.
FINAL_FIELDS = ("tracking_p95_m", "tracking_peak_m", "tracking_yaw_rmse_rad", "tracking_yaw_peak_rad",
                "tracking_waypoint_peak_m", "effective_speed_m_s", "first_peak_breach_step")
END_REASONS = (None, "time_limit", "ground_contact", "excessive_tilt", "out_of_bounds")


def gate_slots(task, stage):
    return task["trajectory"]["stages"][STAGES.index(stage)]["repeats"] - 1


@dataclass(frozen=True)
class Candidate:
    folder: Path
    config: dict
    review: dict
    selection: str = "best"
    preset: str | None = None
    fixed_seed: int | None = None

    def describe(self):
        r = self.review
        task = r.get("preview_task", self.config["goal_task_v2"])
        selection = {"selection": self.selection, "preset": self.preset, "fixed_seed": self.fixed_seed}
        if "trajectory" in task:
            return {
                **selection,
                "run_id": self.folder.name, "step": r["step"], "checkpoint": r["checkpoint"],
                "config_sha256": r["config_sha256"], "model_sha256": r["model_sha256"],
                "max_episode_steps": task["max_episode_steps"], "success": task["success"],
                "trajectory": task["trajectory"], "evaluation_task_sha256": config_sha256(task),
                "baseline": "trajectory" not in self.config["goal_task_v2"],
                **({
                    "observation_dimensions": self.config["contract"]["observation_dimensions"],
                    "reference_observation_version": self.config["reference_observation_version"],
                    "reference_lookahead_s": self.config["contract"]["reference_lookahead_s"],
                    **({"yaw_lookahead_s": self.config["contract"]["yaw_lookahead_s"]}
                       if "yaw_lookahead_s" in self.config["contract"] else {}),
                    "reference_transfer": self.config.get("reference_transfer"),
                } if self.config.get("reference_observation_version") else {}),
            }
        return {
            **selection,
            "run_id": self.folder.name, "step": r["step"], "checkpoint": r["checkpoint"],
            "config_sha256": r["config_sha256"], "model_sha256": r["model_sha256"],
            "episodes": PANEL_SIZE, "successes": {k: r["stages"][k]["successes"] for k in STAGES},
            "max_episode_steps": self.config["goal_task_v2"]["max_episode_steps"],
            "success": self.config["goal_task_v2"]["success"],
        }


@lru_cache(maxsize=512)
def _summary(path: Path, inode, modified, size):
    # Cache only small summaries. Atomic replacement invalidates the entry.
    review = json.loads(read_local(path, 16 * 1024 * 1024))
    if (review["policy"] != "deterministic" or review["simulation"] != "PyBullet DIRECT"
            or review["seeds"] != list(range(SCREENING_SEED, SCREENING_SEED + PANEL_SIZE))
            or set(review["stages"]) != set(STAGES)):
        raise ValueError("评估样本不匹配。")
    for stage in STAGES:
        item = review["stages"][stage]
        rows = item.pop("rows")
        if (item["episodes"] != PANEL_SIZE or [x["seed"] for x in rows] != review["seeds"]
                or item["completed"] != sum(x["completed_horizon"] for x in rows)
                or item["successes"] != sum(x["task_success"] for x in rows)
                or not 0 <= item["successes"] <= item["completed"] <= PANEL_SIZE
                or not isfinite(item["mean_hold_s"]) or not isfinite(item["mean_return"])
                or (item["completed"] and not isfinite(item["mean_steady_m_full"]))):
            raise ValueError("评估统计不完整。")
    return review


def _best_in_run(db, folder, config, *, frozen_task=False):
    digest = config_sha256(config)
    levels = config["goal_task_v2"]["precision"]["yaw_levels_deg"]
    directory = folder / "precision-review"
    if directory.is_symlink() or (folder / "checkpoints").is_symlink():
        return None
    candidates = []
    for file in sorted(directory.glob(f"{SCREENING_SEED}-*.json")):
        name = file.stem.split("-", 1)[1]
        if not re.fullmatch(r"[0-9]{8,}-[0-9]{12,}", name):
            continue
        try:
            stat = file.lstat()
            item = _summary(file, stat.st_ino, stat.st_mtime_ns, stat.st_size)
            task = config["goal_task_v2"]
            if frozen_task and task.get("trajectory") and (
                    item.get("evaluation_task_sha256") != config_sha256(task) or "diagnostic_level" in item):
                continue
            if frozen_task and task.get("unified") and any(
                    item["stages"][s].get("speed_level") != len(task["unified"]["speeds_m_s"][s]) - 1
                    for s in STAGES):
                continue  # Never rank a lower-speed diagnostic as a full evaluation.
            if (item["run_id"] == folder.name and item["config_sha256"] == digest
                    and item["checkpoint"] == f"checkpoints/{name}" and item["step"] == int(name.split("-")[1])
                    and all(item["stages"][s]["yaw_limit_deg"] == levels[s][-1] for s in STAGES)):
                candidates.append(item)
        except (OSError, KeyError, TypeError, ValueError, OverflowError, AttributeError):
            continue
    for review in sorted(candidates, key=review_rank, reverse=True):
        checkpoint = folder / review["checkpoint"]
        indexed = db.execute("""SELECT 1 FROM checkpoints c WHERE run_id=? AND path=? AND step=?
            AND NOT EXISTS (SELECT 1 FROM invalid_checkpoints b WHERE b.run_id=c.run_id AND b.path=c.path)""",
            (folder.name, review["checkpoint"], review["step"])).fetchone()
        if not indexed or checkpoint.is_symlink():
            continue
        try:
            raw = read_local(checkpoint / "manifest.json", MANIFEST_LIMIT_BYTES)
            manifest = json.loads(raw)
            if (sha256(raw).hexdigest() == review["manifest_sha256"]
                    and manifest["config_sha256"] == digest and manifest["config"] == config
                    and manifest["step"] == review["step"]
                    and sha256(read_local(checkpoint / "model.zip", MODEL_LIMIT_BYTES)).hexdigest()
                    == review["model_sha256"] == manifest["files"]["model.zip"]["sha256"]):
                return Candidate(folder, config, review)
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return None


def empty_registry(db):
    # SQLite creates its file before the first transaction publishes the schema.
    # A read-only preview must neither start a migration nor hide a damaged schema.
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone() is None


def best_candidate(data_dir=None):
    """Never reconcile a worker, migrate a DB or accept a client-supplied file path."""
    root = training_data_directory(data_dir)
    database = root / "experiments.sqlite3"
    if not database.is_file():
        return None
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        if empty_registry(db):
            return None
        runs = db.execute("""SELECT r.id, r.config FROM runs r
            LEFT JOIN run_metadata m ON r.id=m.run_id WHERE m.deleted_at IS NULL
            ORDER BY r.status IN ('running','starting','pausing','stopping') DESC, r.created_at DESC""").fetchall()
        for run_id, raw in runs:
            folder = root / "experiments" / run_id
            if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id) or folder.is_symlink():
                continue
            try:
                config = json.loads(raw)
                if config["algo"] != "ppo" or not config.get("goal_task_v2", {}).get("precision"):
                    continue
                if "trajectory" in config["goal_task_v2"]:
                    continue  # Never rank different route contracts against fixed-goal reviews.
                picked = _best_in_run(db, folder, config)
                if picked:
                    resolve_frozen_configuration(config)
                    return picked
            except (KeyError, ValueError, TypeError, AttributeError, IndexError, OSError):
                continue
    return None


def policy_frames(candidate, configuration, stage):
    """A frozen run stops on its final sample. Ordinary previews draw a fresh seed each episode."""
    from .preview_routes import reset_preview
    import torch
    from neuroflight.training.precision_review import load_review_model, panel_environment

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    task = candidate.review.get("preview_task", candidate.config["goal_task_v2"])
    yaw_limit = task["precision"]["yaw_levels_deg"][stage][-1]
    name = Path(candidate.review["checkpoint"]).name
    with torch.inference_mode():
        model, restored, skipped = load_review_model(candidate.folder, candidate.config, configuration, 0, name)
        if skipped or restored["path"] != candidate.review["checkpoint"]:
            raise ValueError("无法加载已选检查点，仿真不会自动换用其他权重。")
        manifest = read_local(candidate.folder / restored["path"] / "manifest.json", MANIFEST_LIMIT_BYTES)
        if sha256(manifest).hexdigest() != candidate.review["manifest_sha256"]:
            raise ValueError("复核之后检查点已发生变化。")
        actor = None
        if "unified" in task:
            from neuroflight.envs.motion import MODES
            actor = model.policy.export_actor()
            del model
        with closing(panel_environment(configuration, task, stage, config=candidate.config)) as env:
            episode = 0
            offset = 0
            while True:
                episode += 1
                seed = candidate.fixed_seed if candidate.fixed_seed is not None else secrets.randbits(32)
                obs, info = reset_preview(env, seed=seed, yaw_limit=yaw_limit, preset=candidate.preset)
                if env.tracking:
                    track = env.tracking
                    guide = [v for point in track.route.polyline(GUIDE_POINTS) for v in point]
                    if actor is not None:
                        # The preview publishes the same planes and tolerance used for passage checks.
                        gates = [v for center, normal, _ in track.gates for v in (*center, *normal)]
                        gates += [0.] * (GATE_WIDTH * gate_slots(task, stage) - len(gates))
                while True:
                    state = env.snapshot()
                    result = info.get("episode_metrics")
                    extra = [episode, seed, info["decision_step"], *info["target_position_m"],
                             info["target_yaw_rad"], info["position_error_m"], info["yaw_error_rad"],
                             env.continuous_hold_s, END_REASONS.index(info["end_reason"]),
                             float(result["task_success"]) if result else -1]
                    if env.tracking:
                        track = env.tracking
                        rmse = info["tracking_rmse_m"]
                        extra.extend([PHASES.index(track.phase), *track.velocity, -1 if rmse is None else rmse,
                                      track.passed, track.markers, *track.aim, int(track.limited), *guide])
                        if actor is not None:
                            extra.extend([env.max_episode_steps, track.route.speed_limit, MODES.index(track.route.mode),
                                          len(track.crossings), len(track.gates), track.radius, *gates])
                    if candidate.fixed_seed is not None:
                        extra.extend(result[key] if result and result.get(key) is not None else -1
                                     for key in FINAL_FIELDS)
                    # None tells the worker to retain the final frame until reset or stop.
                    delay = 1.0 if result else env.control_dt_s
                    if result and candidate.fixed_seed is not None:
                        delay = None
                    yield offset + state.step, state, extra, delay
                    if result:
                        offset += state.step
                        break
                    command = (actor(torch.from_numpy(obs).unsqueeze(0))[0].numpy() if actor is not None
                               else model.predict(obs, deterministic=True)[0])
                    obs, _, _, _, info = env.step(command)


def trajectory_candidate(data_dir, run_id=None, settings=None):
    """A frozen hover baseline, or the newest valid indexed checkpoint of a user-selected route run."""
    from neuroflight.envs.trajectory import DEFAULT_HORIZON, WORKBENCH_DEFAULTS, evaluation_task

    if run_id is None:
        source = best_candidate(data_dir)
        if not source:
            raise ValueError("没有可用的悬停基线。")
        settings = settings if settings is not None else {"trajectory": WORKBENCH_DEFAULTS, "max_episode_steps": DEFAULT_HORIZON}
        task = evaluation_task(source.config["goal_task_v2"], resolve_frozen_configuration(source.config), settings)
        return Candidate(source.folder, source.config, {**source.review, "preview_task": task})

    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", run_id):
        raise ValueError("无效的轨迹实验编号。")
    root = training_data_directory(data_dir)
    folder = root / "experiments" / run_id
    if (folder.parent.is_symlink() or folder.is_symlink() or (folder / "checkpoints").is_symlink()
            or not (root / "experiments.sqlite3").is_file()):
        raise ValueError("轨迹实验目录不可用。")
    with closing(sqlite3.connect((root / "experiments.sqlite3").as_uri()+"?mode=ro", uri=True)) as db:
        row = db.execute("""SELECT r.config FROM runs r LEFT JOIN run_metadata m ON m.run_id=r.id
                         WHERE r.id=? AND m.deleted_at IS NULL""", (run_id,)).fetchone()
        config = json.loads(row[0]) if row else {}
        if not config.get("goal_task_v2", {}).get("trajectory"):
            raise ValueError("请选择已有的轨迹实验。")
        resolved = resolve_frozen_configuration(config)
        task = config["goal_task_v2"] if settings is None else evaluation_task(config["goal_task_v2"], resolved, settings)
        for path, step in db.execute("""SELECT c.path,c.step FROM checkpoints c
                LEFT JOIN invalid_checkpoints b ON c.run_id=b.run_id AND c.path=b.path
                WHERE c.run_id=? AND b.path IS NULL ORDER BY c.attempt_id DESC,c.step DESC""", (run_id,)):
            if not re.fullmatch(r"checkpoints/[0-9]{8,}-[0-9]{12,}", path) or (folder/path).is_symlink():
                continue
            try:
                raw = read_local(folder/path/"manifest.json", MANIFEST_LIMIT_BYTES)
                m = json.loads(raw)
                if (m["config"] != config or m["config_sha256"] != config_sha256(config)
                        or m["step"] != step or m["checkpoint_id"] != Path(path).name):
                    continue
                digest = sha256(read_local(folder/path/"model.zip", MODEL_LIMIT_BYTES)).hexdigest()
                if digest != m["files"]["model.zip"]["sha256"]:
                    continue
                return Candidate(folder, config, {"step": step, "checkpoint": path, "model_sha256": digest,
                    "manifest_sha256": sha256(raw).hexdigest(), "config_sha256": m["config_sha256"],
                    "preview_task": task}, selection="latest")
            except (OSError, KeyError, ValueError, TypeError):
                continue
    raise ValueError("该轨迹实验尚无通过校验的检查点。")

def _verify_selected(candidate):
    """Never silently replace a frozen model, even when a newer review is available."""
    folder, review = candidate.folder, candidate.review
    path = folder / review["checkpoint"]
    database = folder.parent.parent / "experiments.sqlite3"
    with closing(sqlite3.connect(database.as_uri()+"?mode=ro", uri=True)) as db:
        row = db.execute("""SELECT r.config FROM runs r JOIN checkpoints c ON c.run_id=r.id
             LEFT JOIN run_metadata m ON r.id=m.run_id
             LEFT JOIN invalid_checkpoints b ON c.run_id=b.run_id AND c.path=b.path
             WHERE r.id=? AND c.path=? AND c.step=? AND m.deleted_at IS NULL AND b.path IS NULL""",
             (folder.name, review["checkpoint"], review["step"])).fetchone()
    if (not row or json.loads(row[0]) != candidate.config
            or any(p.is_symlink() for p in (folder.parent, folder, path.parent, path))
            or sha256(read_local(path/"manifest.json", MANIFEST_LIMIT_BYTES)).hexdigest() != review["manifest_sha256"]
            or sha256(read_local(path/"model.zip", MODEL_LIMIT_BYTES)).hexdigest() != review["model_sha256"]):
        raise ValueError("原检查点已失效，请重新选择模型。")


def select_preview(data_dir, source, stage, run_id=None, route=None, selection=None,
                   preset=None, seed=None, reuse=None):
    """Resolve only server-indexed weights, independently of the preview scenario."""
    from .preview_catalog import reviewed_candidate
    from .preview_routes import preview_presets
    from neuroflight.envs.trajectory import DEFAULT_HORIZON, WORKBENCH_DEFAULTS, evaluation_task

    hover = source == "best" or run_id is None
    selection = selection or ("best" if hover else "latest")
    if hover and selection != "best":
        raise ValueError("悬停基线仅支持独立评估最佳模型。")
    if reuse is not None:
        if (selection != reuse.selection or (not hover and run_id != reuse.folder.name)
                or hover != ("trajectory" not in reuse.config["goal_task_v2"])):
            raise ValueError("切换模型时不能沿用原检查点。")
        try:
            _verify_selected(reuse)
        except OSError as exc:
            raise ValueError("原检查点已不可用，请重新选择模型。") from exc
        candidate = reuse
    elif hover:
        candidate = best_candidate(data_dir)
        if not candidate:
            return None
    elif selection == "best":
        candidate = reviewed_candidate(data_dir, run_id)
        if "trajectory" not in candidate.config["goal_task_v2"]:
            raise ValueError("请选择轨迹实验。")
    else:
        candidate = trajectory_candidate(data_dir, run_id)

    if preset is not None and (route is not None or preset not in {
            item["id"] for item in preview_presets(candidate.config, stage)}):
        raise ValueError("测试航线与所选模型或课程不匹配。")
    # Rebuild from frozen training settings. Never mutate a cached screening report.
    review = dict(candidate.review)
    review.pop("preview_task", None)
    if source == "trajectory" and (hover or route is not None):
        settings = route if route is not None else {
            "trajectory": WORKBENCH_DEFAULTS, "max_episode_steps": DEFAULT_HORIZON}
        review["preview_task"] = evaluation_task(candidate.config["goal_task_v2"],
            resolve_frozen_configuration(candidate.config), settings)
    return replace(candidate, review=review, selection=selection, preset=preset, fixed_seed=seed)
