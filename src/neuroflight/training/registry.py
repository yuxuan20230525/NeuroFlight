"""SQLite index for independent live training workers and their published files."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from time import time
from uuid import uuid4

from .registry_schema import migrate
from .run_purge import erase_isolated_run, inspect_owned_run, isolate_owned_run, locked_experiments


ACTIVE = ("starting", "running", "pausing", "stopping")
RESUMABLE = ("paused", "stopped", "interrupted", "failed")
METADATA_FIELDS = ("display_name", "category_id", "group_id")
CREATION_METADATA_FIELDS = (*METADATA_FIELDS, "category_name", "group_name")
CREATION_METADATA_FILENAME = "creation-metadata.json"
COLLECTIONS = {"categories": "categories", "groups": "experiment_groups"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, config TEXT NOT NULL, status TEXT NOT NULL, request TEXT,
    attempt_id INTEGER NOT NULL, step INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL, updated_at REAL NOT NULL,
    pid INTEGER, process_identity TEXT,
    cpu_percent REAL, rss_bytes INTEGER, peak_rss_bytes INTEGER,
    error TEXT, warning TEXT
);
CREATE TABLE IF NOT EXISTS attempts (
    run_id TEXT NOT NULL REFERENCES runs(id), attempt_id INTEGER NOT NULL,
    status TEXT NOT NULL, started_at REAL NOT NULL, finished_at REAL,
    start_step INTEGER NOT NULL DEFAULT 0, end_step INTEGER,
    PRIMARY KEY (run_id, attempt_id)
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
    attempt_id INTEGER NOT NULL, step INTEGER NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS metrics_by_run ON metrics(run_id, id);
CREATE TABLE IF NOT EXISTS resource_samples (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
    attempt_id INTEGER NOT NULL, measured_at REAL NOT NULL,
    cpu_percent REAL NOT NULL, rss_bytes INTEGER NOT NULL, peak_rss_bytes INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS resource_samples_by_run ON resource_samples(run_id, id);
CREATE TABLE IF NOT EXISTS checkpoints (
    run_id TEXT NOT NULL REFERENCES runs(id), path TEXT NOT NULL,
    attempt_id INTEGER NOT NULL, step INTEGER NOT NULL, bytes INTEGER NOT NULL,
    PRIMARY KEY (run_id, path)
);
CREATE TABLE IF NOT EXISTS invalid_checkpoints (
    run_id TEXT NOT NULL REFERENCES runs(id), path TEXT NOT NULL, error TEXT NOT NULL,
    PRIMARY KEY (run_id, path)
);
CREATE TABLE IF NOT EXISTS restorations (
    run_id TEXT NOT NULL, attempt_id INTEGER NOT NULL, path TEXT NOT NULL, step INTEGER NOT NULL,
    PRIMARY KEY (run_id, attempt_id), FOREIGN KEY (run_id, attempt_id) REFERENCES attempts(run_id, attempt_id)
);
CREATE TABLE IF NOT EXISTS continuations (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), source_run_id TEXT NOT NULL REFERENCES runs(id),
    additional_steps INTEGER NOT NULL, estimated_checkpoint TEXT NOT NULL, estimated_step INTEGER NOT NULL,
    source_checkpoint TEXT, source_step INTEGER
);
CREATE TABLE IF NOT EXISTS retargets (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), source_run_id TEXT NOT NULL REFERENCES runs(id),
    source_target_position_m TEXT NOT NULL, target_position_m TEXT NOT NULL,
    estimated_checkpoint TEXT NOT NULL, estimated_step INTEGER NOT NULL,
    source_checkpoint TEXT, source_step INTEGER
);
"""


class ExperimentConflict(RuntimeError):
    pass


class ExperimentMissing(ValueError):
    pass


def encode(value) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True)


def timestamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat() if value is not None else None


def _stored_configuration(row):
    try:
        config = json.loads(row["config"])
    except (TypeError, ValueError):
        return None
    return config if isinstance(config, dict) and config else None


def process_identity(pid: int) -> str | None:
    try:
        tail = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if tail[0] in ("Z", "X"):
            return None
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot_id}:{tail[19]}"
    except (OSError, IndexError):
        return None


def latest_gear_review(folder, config, checkpoints):
    """Read a published pair without opening a simulator or selecting a best model."""
    from .artifacts import MODEL_LIMIT_BYTES, read_local
    from .review_selection import PANEL_SIZE, SCREENING_SEED

    directory = folder/"precision-review"/"gear"
    if not directory.is_dir() or directory.resolve()!=directory:
        return None
    valid = {cp["path"]:cp["step"] for cp in checkpoints if not cp["error"]}
    digest = sha256(json.dumps(config, ensure_ascii=False, sort_keys=True, allow_nan=False,
                               separators=(",",":")).encode()).hexdigest()
    paths = sorted(directory.glob("*-pair.json"), key=lambda p:p.name.rsplit("-",3)[-3:], reverse=True)
    latest = None
    for path in paths:
        if latest is not None and not path.name.startswith(f"{latest['stage']}-{latest['level']}-"):
            continue
        try:
            pair = json.loads(read_local(path,65536))
            zero, current = pair["checkpoints"]
            stage, level = pair["stage"], pair["diagnostic_level"]
            if (pair["config_sha256"] != digest or zero["step"] != 0
                    or pair["seeds"] != list(range(SCREENING_SEED,SCREENING_SEED+PANEL_SIZE))
                    or type(level) is not int or level < 0 or stage not in ("A","B","C")
                    or any(valid.get(cp["checkpoint"]) != cp["step"] for cp in (zero,current))):
                continue
            settings = config["goal_task_v2"]["unified"]
            speed = settings["speeds_m_s"][stage][level]
            if any(sha256(read_local(folder/cp["checkpoint"]/"model.zip",MODEL_LIMIT_BYTES)).hexdigest()
                   != cp["model_sha256"] for cp in (zero,current)):
                continue
            for arm in ("zero","current"):
                total = pair[arm]["total"]
                if not (total["episodes"]==PANEL_SIZE and 0<=total["tracking_passes"]<=total["moving"]<=PANEL_SIZE
                        and 0<=total["successes"]<=total["hover_passes"]<=total["completed"]<=PANEL_SIZE):
                    raise ValueError("同档样本数异常")
            summary = pair["current"]
            if latest is None:
                latest = dict(stage=stage, level=level, step=current["step"], speed_m_s=speed,
                              race_speed_m_s=speed * settings["race_multiplier"] if "race" in summary["tasks"] else None,
                              zero=pair["zero"]["total"], current=summary["total"],
                              tasks=summary["tasks"], headings=summary.get("headings", {}),
                              recovered=len(pair["recovered"]), new_failures=len(pair["new_failures"]))
            elif (stage, level) == (latest["stage"], latest["level"]) and current["step"] < latest["step"]:
                latest["previous"] = {"step": current["step"], "total": summary["total"], "race": summary["tasks"].get("race")}
                break
        except (OSError,ValueError,TypeError,KeyError,IndexError):
            continue
    return latest


class Registry:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / "experiments.sqlite3"
        with self.connect() as db:
            migrate(db, self.path, SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def run_path(self, run_id: str) -> Path:
        return self.root / "experiments" / run_id

    def _row(self, db, run_id):
        row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise ExperimentMissing("找不到该训练实验。")
        return row

    def create(self, run_id: str, config: dict, *, continuation=None, retarget=None, fork=None, metadata=None,
               snapshot_metadata=False):
        sources = [origin for origin in (continuation, retarget, fork) if origin is not None]
        if len(sources) > 1:
            raise ValueError("同一实验只能选择一种来源加载方式。")
        now = time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if sources:
                self._usable(db, sources[0]["source_run_id"])
            db.execute("INSERT INTO runs(id,config,status,attempt_id,created_at,updated_at) VALUES(?,?,'starting',1,?,?)",
                       (run_id, encode(config), now, now))
            db.execute("INSERT INTO attempts VALUES(?,1,'starting',?,NULL,0,NULL)", (run_id, now))
            if metadata:
                self._write_metadata(db, run_id, metadata)
            if continuation is not None:
                db.execute("""INSERT INTO continuations
                           (run_id,source_run_id,additional_steps,estimated_checkpoint,estimated_step)
                           VALUES(?,?,?,?,?)""", (run_id, continuation["source_run_id"], continuation["additional_steps"],
                                                   continuation["source_checkpoint"], continuation["source_step"]))
            if retarget is not None:
                db.execute("""INSERT INTO retargets
                           (run_id,source_run_id,source_target_position_m,target_position_m,estimated_checkpoint,estimated_step)
                           VALUES(?,?,?,?,?,?)""", (run_id, retarget["source_run_id"],
                                                     encode(retarget["source_target_position_m"]),
                                                     encode(retarget["target_position_m"]),
                                                     retarget["estimated_checkpoint"], retarget["estimated_step"]))
            if fork is not None:
                db.execute("INSERT INTO forks(run_id,source_run_id,payload) VALUES(?,?,?)",
                           (run_id, fork["source_run_id"], encode(fork)))
            if snapshot_metadata:
                original = self._metadata(db, run_id)
                run_path = self.run_path(run_id)
                with (run_path / CREATION_METADATA_FILENAME).open("x", encoding="utf-8") as file:
                    file.write(encode({key: original[key] for key in CREATION_METADATA_FIELDS}) + "\n")
                    file.flush()
                    os.fsync(file.fileno())
                directory = os.open(run_path, os.O_DIRECTORY | os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)

    def _usable(self, db, run_id):
        row = self._row(db, run_id)
        if db.execute("SELECT 1 FROM run_metadata WHERE run_id=? AND deleted_at IS NOT NULL", (run_id,)).fetchone():
            raise ExperimentConflict("实验在回收站，请先还原。")
        return row

    def _candidate(self, db, row, config):
        if row["status"] != "completed" or not config.get("algo"):
            return None
        filenames = ["manifest.json", "model.zip"]
        if config["algo"] == "sac":
            filenames.append("replay.npz")
        paths = db.execute("""SELECT c.path,c.step FROM checkpoints c
                            LEFT JOIN invalid_checkpoints b ON c.run_id=b.run_id AND c.path=b.path
                            WHERE c.run_id=? AND b.path IS NULL ORDER BY c.attempt_id DESC,c.step DESC""", (row["id"],))
        for item in paths:
            candidate = self.run_path(row["id"]) / item["path"]
            if not candidate.is_symlink() and all(
                (candidate / name).is_file() and not (candidate / name).is_symlink() for name in filenames
            ):
                return dict(item)
        return None

    def continuation_source(self, run_id, *, action="续训"):
        with self.connect() as db:
            row = self._usable(db, run_id)
            config = json.loads(row["config"])
            candidate = self._candidate(db, row, config)
            if candidate is None:
                raise ExperimentConflict(f"只有已完成且有可用检查点的实验可以{action}。")
            return config, candidate

    def run_config(self, run_id):
        with self.connect() as db:
            return json.loads(self._usable(db, run_id)["config"])

    def configuration_snapshot(self, run_id):
        with self.connect() as db:
            config = _stored_configuration(self._row(db, run_id))
        canonical = json.dumps(config, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
        return {"configuration": config, "history_available": config is not None,
                "sha256": sha256(canonical.encode("utf-8")).hexdigest() if config is not None else None,
                "creation_metadata": self._creation_metadata(run_id)}

    def _creation_metadata(self, run_id):
        from .artifacts import read_local

        path = self.run_path(run_id) / CREATION_METADATA_FILENAME
        try:
            metadata = json.loads(read_local(path, 4_096))
        except (OSError, ValueError):
            return None
        if not isinstance(metadata, dict) or metadata.keys() != set(CREATION_METADATA_FIELDS):
            return None
        return metadata

    def fork_source(self, run_id):
        with self.connect() as db:
            row = self._usable(db, run_id)
            self._require_exited(db, row)
            config = _stored_configuration(row)
            if config is None:
                raise ExperimentConflict("历史配置缺失，无法创建 Fork。")
            return config, self._metadata(db, run_id)

    def _fork(self, db, run_id):
        row = db.execute("SELECT payload,ready FROM forks WHERE run_id=?", (run_id,)).fetchone()
        return {**json.loads(row["payload"]), "ready": bool(row["ready"])} if row is not None else None

    def fork(self, run_id):
        with self.connect() as db:
            return self._fork(db, run_id)

    def _continuation(self, db, run_id):
        row = db.execute("""SELECT source_run_id,additional_steps,estimated_checkpoint,estimated_step,
                         source_checkpoint,source_step FROM continuations WHERE run_id=?""", (run_id,)).fetchone()
        return dict(row) if row is not None else None

    def continuation(self, run_id):
        with self.connect() as db:
            return self._continuation(db, run_id)

    def _retarget(self, db, run_id):
        row = db.execute("""SELECT source_run_id,source_target_position_m,target_position_m,
                         estimated_checkpoint,estimated_step,source_checkpoint,source_step
                         FROM retargets WHERE run_id=?""", (run_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        for name in ("source_target_position_m", "target_position_m"):
            result[name] = json.loads(result[name])
        return result

    def retarget(self, run_id):
        with self.connect() as db:
            return self._retarget(db, run_id)

    def finalize_continuation(self, run_id, attempt, config, checkpoint, origin, warning=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, run_id)
            lineage = self._continuation(db, run_id)
            if (row["attempt_id"] != attempt or row["status"] not in ACTIVE or lineage is None
                    or lineage["source_checkpoint"] is not None):
                raise ExperimentConflict("当前续训记录已变更。")
            if (origin["source_run_id"] != lineage["source_run_id"]
                    or origin["additional_steps"] != lineage["additional_steps"]
                    or checkpoint["step"] != origin["source_step"]
                    or config["steps"] != checkpoint["step"] + lineage["additional_steps"]):
                raise ValueError("续训基准与已提交的来源或累计目标不一致。")
            db.execute("""UPDATE continuations SET source_checkpoint=?,source_step=? WHERE run_id=?""",
                       (origin["source_checkpoint"], origin["source_step"], run_id))
            self._index_baseline(db, run_id, attempt, config, checkpoint, warning)

    def finalize_retarget(self, run_id, attempt, config, checkpoint, origin, warning=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, run_id)
            lineage = self._retarget(db, run_id)
            if (row["attempt_id"] != attempt or row["status"] not in ACTIVE or lineage is None
                    or lineage["source_checkpoint"] is not None):
                raise ExperimentConflict("当前新目标训练记录已变更。")
            if (any(origin[key] != lineage[key] for key in ("source_run_id", "source_target_position_m", "target_position_m"))
                    or row["config"] != encode(config) or checkpoint["step"] != 0):
                raise ValueError("新目标训练基准与已提交的来源或训练配置不一致。")
            db.execute("""UPDATE retargets SET source_checkpoint=?,source_step=? WHERE run_id=?""",
                       (origin["source_checkpoint"], origin["source_step"], run_id))
            self._index_baseline(db, run_id, attempt, config, checkpoint, warning)

    def finalize_fork(self, run_id, attempt, config, checkpoint, origin, warning=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._usable(db, run_id)
            lineage = self._fork(db, run_id)
            if row["attempt_id"] != attempt or row["status"] not in ACTIVE or not lineage or lineage["ready"]:
                raise ExperimentConflict("当前 Fork 记录已变更。")
            if (row["config"] != encode(config) or checkpoint["step"] != 0
                    or any(origin.get(key) != lineage[key] for key in (
                        "source_run_id", "source_checkpoint_id", "source_step", "source_model_sha256",
                        "source_configuration_sha256", "weight_initialization", "inherit_curriculum_stage",
                    ))):
                raise ValueError("Fork 基准与已提交的来源或训练配置不一致。")
            db.execute("UPDATE forks SET ready=1 WHERE run_id=?", (run_id,))
            self._index_baseline(db, run_id, attempt, config, checkpoint, warning)

    def _index_baseline(self, db, run_id, attempt, config, checkpoint, warning):
        path, step = checkpoint["path"], checkpoint["step"]
        db.execute("UPDATE runs SET config=?,step=?,warning=?,updated_at=? WHERE id=?",
                   (encode(config), step, warning, time(), run_id))
        db.execute("UPDATE attempts SET start_step=? WHERE run_id=? AND attempt_id=?", (step, run_id, attempt))
        db.execute("INSERT INTO restorations VALUES(?,?,?,?)", (run_id, attempt, path, step))
        db.execute("INSERT OR IGNORE INTO checkpoints VALUES(?,?,?,?,?)",
                   (run_id, path, checkpoint["attempt_id"], step, checkpoint["bytes"]))

    def record_process(self, run_id, attempt, pid):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._usable(db, run_id)
            if row["attempt_id"] != attempt or row["status"] not in ACTIVE:
                raise ExperimentConflict("训练恢复段已失效。")
            identity = process_identity(pid)
            if identity is None:
                raise RuntimeError("无法确认训练进程身份。")
            status = {"pause": "pausing", "stop": "stopping"}.get(row["request"], "running")
            db.execute("UPDATE runs SET status=?, pid=?, process_identity=?, updated_at=? WHERE id=?",
                       (status, pid, identity, time(), run_id))
            db.execute("UPDATE attempts SET status='running' WHERE run_id=? AND attempt_id=?", (run_id, attempt))
            db.execute("INSERT OR REPLACE INTO worker_leases VALUES(?,?,?)", (run_id, pid, identity))
            return json.loads(row["config"])

    def finishing_worker(self, run_id: str) -> bool:
        """Only the worker for this finalized attempt may delay immediate resume."""
        with self.connect() as db:
            lease = db.execute("""SELECT w.pid,w.process_identity,r.status FROM worker_leases w
                                  JOIN runs r ON r.id=w.run_id WHERE w.run_id=?""", (run_id,)).fetchone()
        return bool(lease and lease["status"] in RESUMABLE
                    and process_identity(lease["pid"]) == lease["process_identity"])

    def resume(self, run_id: str) -> tuple[int, dict]:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._usable(db, run_id)
            if row["status"] not in RESUMABLE:
                raise ExperimentConflict("只有已暂停、停止或中断的训练可以恢复。")
            attempt = row["attempt_id"] + 1
            now = time()
            db.execute("""UPDATE runs SET status='starting', request=NULL, attempt_id=?, error=NULL,
                       warning=CASE WHEN EXISTS(SELECT 1 FROM continuations c WHERE c.run_id=runs.id
                                    AND c.source_step IS NOT NULL) OR EXISTS(SELECT 1 FROM retargets r
                                    WHERE r.run_id=runs.id AND r.source_step IS NOT NULL) THEN warning END,
                       pid=NULL, process_identity=NULL, cpu_percent=NULL,
                       rss_bytes=NULL, updated_at=? WHERE id=?""", (attempt, now, run_id))
            db.execute("INSERT INTO attempts VALUES(?,?,'starting',?,?,?,NULL)",
                       (run_id, attempt, now, None, row["step"]))
            return attempt, json.loads(row["config"])

    def command(self, run_id, request):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._usable(db, run_id)
            if request == "stop" and row["status"] == "paused":
                self._finish(db, row, "stopped", row["step"], None)
            else:
                if row["status"] not in ACTIVE:
                    raise ExperimentConflict("当前实验没有可操作的训练进程。")
                if row["request"] == "stop" and request == "pause":
                    raise ExperimentConflict("正在停止训练。")
                status = "pausing" if request == "pause" else "stopping"
                db.execute("UPDATE runs SET request=?, status=?, updated_at=? WHERE id=?",
                           (request, status, time(), run_id))

    def requested(self, run_id, attempt):
        with self.connect() as db:
            row = self._row(db, run_id)
            if row["attempt_id"] != attempt:
                raise ExperimentConflict("训练恢复段已失效。")
            return row["request"]

    def event(self, run_id, attempt, event):
        kind = event["type"]
        now = time()
        with self.connect() as db:
            if kind == "progress":
                db.execute("""UPDATE runs SET step=?, peak_rss_bytes=max(coalesce(peak_rss_bytes,0),?),
                           updated_at=? WHERE id=? AND attempt_id=?""",
                           (event["step"], event.get("peak_rss_bytes", 0), now, run_id, attempt))
                db.execute("INSERT INTO metrics(run_id,attempt_id,step,payload) VALUES(?,?,?,?)",
                           (run_id, attempt, event["step"], encode(event)))
                for episode in event.get("episodes", ()):
                    if type(episode.get("episode_index")) is int:
                        self._upsert_episode(db, run_id, attempt, episode.get("episode_sample", episode), episode)
                if event.get("current_episode"):
                    self._upsert_episode(db, run_id, attempt, event["current_episode"])
            elif kind == "episode_open":
                self._upsert_episode(db, run_id, attempt, event["sample"])
            elif kind in ("checkpoint", "restored"):
                if event.get("path") and event.get("bytes") is not None:
                    db.execute("INSERT OR IGNORE INTO checkpoints VALUES(?,?,?,?,?)",
                               (run_id, event["path"], event.get("attempt_id", attempt), event["step"], event["bytes"]))
                if kind == "restored":
                    db.execute("UPDATE runs SET step=?, updated_at=? WHERE id=? AND attempt_id=?",
                               (event["step"], now, run_id, attempt))
                    db.execute("UPDATE attempts SET start_step=? WHERE run_id=? AND attempt_id=?",
                               (event["step"], run_id, attempt))
                    db.execute("INSERT INTO restorations VALUES(?,?,?,?)",
                               (run_id, attempt, event["path"], event["step"]))
            elif kind == "invalid_checkpoint":
                db.execute("INSERT OR REPLACE INTO invalid_checkpoints VALUES(?,?,?)",
                           (run_id, event["path"], event["message"]))
            elif kind == "warning":
                db.execute("UPDATE runs SET warning=?, updated_at=? WHERE id=? AND attempt_id=?",
                           (event["message"], now, run_id, attempt))

    def resources(self, run_id, attempt, cpu, rss, peak):
        with self.connect() as db:
            now = time()
            changed = db.execute("""UPDATE runs SET cpu_percent=?, rss_bytes=?,
                       peak_rss_bytes=max(coalesce(peak_rss_bytes,0),?), updated_at=?
                       WHERE id=? AND attempt_id=? AND status IN ('running','pausing','stopping')""",
                       (cpu, rss, peak, now, run_id, attempt))
            if changed.rowcount:
                db.execute("""INSERT INTO resource_samples(run_id,attempt_id,measured_at,cpu_percent,rss_bytes,peak_rss_bytes)
                           VALUES(?,?,?,?,?,?)""", (run_id, attempt, now, cpu, rss, peak))

    def finish(self, run_id, attempt, status, step=None, error=None, peak=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, run_id)
            if row["attempt_id"] == attempt and row["status"] in ACTIVE:
                self._finish(db, row, status, row["step"] if step is None else step, error, peak)

    def _finish(self, db, row, status, step, error, peak=None):
        now = time()
        db.execute("""UPDATE runs SET status=?, step=?, error=?, request=NULL,
                   pid=NULL, process_identity=NULL, cpu_percent=NULL, rss_bytes=NULL,
                   peak_rss_bytes=nullif(max(coalesce(peak_rss_bytes,0),coalesce(?,0)),0),
                   updated_at=? WHERE id=?""", (status, step, error, peak, now, row["id"]))
        db.execute("UPDATE attempts SET status=?, finished_at=?, end_step=? WHERE run_id=? AND attempt_id=?",
                   (status, now, step, row["id"], row["attempt_id"]))

    def reconcile(self):
        with self.connect() as db:
            rows = db.execute("SELECT * FROM runs WHERE status IN ('starting','running','pausing','stopping')").fetchall()
        for row in rows:
            if row["pid"] is None:
                if time() - row["updated_at"] < 12:
                    continue
            elif process_identity(row["pid"]) == row["process_identity"]:
                continue
            # Recheck identity inside a write transaction in case startup completed concurrently.
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                current = self._row(db, row["id"])
                if (current["status"] in ACTIVE and current["attempt_id"] == row["attempt_id"]
                        and current["pid"] == row["pid"]):
                    self._finish(db, current, "interrupted", current["step"], "训练进程已退出，可从已提交的检查点恢复。")

    def _require_exited(self, db, row):
        lease = db.execute("SELECT pid,process_identity FROM worker_leases WHERE run_id=?", (row["id"],)).fetchone()
        if row["status"] in ACTIVE or (lease is not None and process_identity(lease["pid"]) == lease["process_identity"]):
            raise ExperimentConflict("请先停止实验并等待训练进程退出。")

    def _metadata(self, db, run_id):
        row = db.execute("""SELECT m.display_name,m.category_id,c.name AS category_name,m.group_id,
                            g.name AS group_name,m.deleted_at FROM run_metadata m
                            LEFT JOIN categories c ON m.category_id=c.id
                            LEFT JOIN experiment_groups g ON m.group_id=g.id WHERE m.run_id=?""", (run_id,)).fetchone()
        return dict(row) if row is not None else dict.fromkeys((*METADATA_FIELDS, "category_name", "group_name", "deleted_at"))

    def _write_metadata(self, db, run_id, changes):
        if not isinstance(changes, dict) or changes.keys() - set(METADATA_FIELDS):
            raise ValueError("实验资料含未知字段。")
        values = dict(changes)
        if values.get("display_name") is not None:
            values["display_name"] = self._name(values["display_name"])
        for key, kind in (("category_id", "categories"), ("group_id", "groups")):
            value = values.get(key)
            if value is not None and (type(value) is not int or not db.execute(
                f"SELECT 1 FROM {COLLECTIONS[kind]} WHERE id=?", (value,)
            ).fetchone()):
                raise ValueError("实验分类或系列不存在。")
        db.execute("INSERT OR IGNORE INTO run_metadata(run_id) VALUES(?)", (run_id,))
        for key, value in values.items():
            db.execute(f"UPDATE run_metadata SET {key}=? WHERE run_id=?", (value, run_id))

    def edit_metadata(self, run_id, changes):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._row(db, run_id)
            self._require_no_purge(db, run_id)
            self._write_metadata(db, run_id, changes)
        return self.detail(run_id)

    @staticmethod
    def _name(value):
        if not isinstance(value, str) or not 1 <= len(value.strip()) <= 128 or any(ord(c) < 32 for c in value):
            raise ValueError("名称必须包含 1 至 128 个字符，且不能包含控制字符。")
        return value.strip()

    def collections(self, kind):
        table = COLLECTIONS[kind]
        with self.connect() as db:
            return {kind: [dict(row) for row in db.execute(f"SELECT id,name FROM {table} ORDER BY name,id")]}

    def save_collection(self, kind, name, item_id=None):
        table = COLLECTIONS[kind]
        name = self._name(name)
        with self.connect() as db:
            try:
                if item_id is None:
                    item_id = db.execute(f"INSERT INTO {table}(name) VALUES(?)", (name,)).lastrowid
                elif not db.execute(f"UPDATE {table} SET name=? WHERE id=?", (name, item_id)).rowcount:
                    raise ExperimentMissing("找不到指定分类或系列。")
            except sqlite3.IntegrityError as error:
                raise ExperimentConflict("名称已存在。") from error
        return {"id": item_id, "name": name}

    def delete_category(self, item_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM run_metadata WHERE category_id=?", (item_id,)).fetchone():
                raise ExperimentConflict("分类仍包含实验。")
            if not db.execute("DELETE FROM categories WHERE id=?", (item_id,)).rowcount:
                raise ExperimentMissing("找不到指定分类。")
        return {"id": item_id, "deleted": True}

    def _require_no_purge(self, db, run_id):
        if db.execute("SELECT 1 FROM purge_journal WHERE run_id=?", (run_id,)).fetchone():
            raise ExperimentConflict("实验正等待永久清理，无法更改。")

    def _child_count(self, db, run_id):
        return db.execute("""SELECT count(*) FROM (
            SELECT run_id FROM continuations WHERE source_run_id=?
            UNION SELECT run_id FROM retargets WHERE source_run_id=?
            UNION SELECT run_id FROM forks WHERE source_run_id=?
        )""", (run_id, run_id, run_id)).fetchone()[0]

    def trash(self, run_id):
        self.reconcile()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, run_id)
            self._require_exited(db, row)
            self._require_no_purge(db, run_id)
            db.execute("""INSERT INTO run_metadata(run_id,deleted_at) VALUES(?,?)
                       ON CONFLICT(run_id) DO UPDATE SET deleted_at=coalesce(run_metadata.deleted_at,excluded.deleted_at)""",
                       (run_id, time()))
        return self.detail(run_id)

    def restore_trashed(self, run_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._row(db, run_id)
            self._require_no_purge(db, run_id)
            if not db.execute("""UPDATE run_metadata SET deleted_at=NULL
                               WHERE run_id=? AND deleted_at IS NOT NULL""", (run_id,)).rowcount:
                raise ExperimentConflict("实验不在回收站。")
        return self.detail(run_id)

    def _purge_candidate(self, db, run_id):
        row = self._row(db, run_id)
        self._require_exited(db, row)
        if self._metadata(db, run_id)["deleted_at"] is None:
            raise ExperimentConflict("只能永久删除回收站中的实验。")
        if self._child_count(db, run_id):
            raise ExperimentConflict("仍有子实验引用，无法永久删除父实验。")
        return db.execute("SELECT * FROM purge_journal WHERE run_id=?", (run_id,)).fetchone()

    def purge(self, run_id, confirmation):
        if confirmation != run_id:
            raise ValueError("永久删除确认与实验编号不一致。")
        self.reconcile()
        with self.connect() as db:
            self._purge_candidate(db, run_id)
        with locked_experiments(self.root, run_id) as (directory, device, mount):
            # Scan outside the database write transaction. A large checkpoint tree must
            # not delay other workers updating unrelated records.
            with self.connect() as db:
                existing = self._purge_candidate(db, run_id)
            inode = inspect_owned_run(directory, device, mount, run_id) if existing is None else None
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                journal = self._purge_candidate(db, run_id)
                if journal is None:
                    name = f".purge-{run_id}-{uuid4().hex}"
                    db.execute("INSERT INTO purge_journal(run_id,quarantine_name,device,inode) VALUES(?,?,?,?)",
                               (run_id, name, device, inode))
                    isolated = False
                else:
                    if journal["device"] != device:
                        raise ExperimentConflict("清理记录与当前实验盘不一致。")
                    name, inode, isolated = journal["quarantine_name"], journal["inode"], journal["isolated"]
                    if not re.fullmatch(rf"\.purge-{re.escape(run_id)}-[0-9a-f]{{32}}", name):
                        raise ExperimentConflict("隔离目录标识无效。")
            try:
                if not isolated:
                    isolate_owned_run(directory, device, mount, run_id, name, inode)
                    with self.connect() as db:
                        db.execute("UPDATE purge_journal SET isolated=1,error=NULL WHERE run_id=?", (run_id,))
                erase_isolated_run(directory, device, mount, run_id, name, inode)
                self._remove_indexes(run_id)
            except (OSError, ValueError, sqlite3.Error) as error:
                with self.connect() as db:
                    db.execute("UPDATE purge_journal SET error=? WHERE run_id=?", (str(error), run_id))
                raise RuntimeError(f"实验清理未完成，可在回收站重试。{error}") from error
        return {"id": run_id, "purged": True}

    def _remove_indexes(self, run_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for table in ("episodes", "restorations", "attempts", "metrics", "resource_samples", "invalid_checkpoints",
                          "checkpoints", "continuations", "retargets", "forks", "worker_leases", "run_metadata",
                          "purge_journal"):
                db.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
            db.execute("DELETE FROM runs WHERE id=?", (run_id,))

    def _upsert_episode(self, db, run_id, attempt, sample, metrics=None):
        index = sample["episode_index"]
        if type(index) is not int or index < 0:
            raise ValueError("回合编号无效。")
        db.execute("""INSERT INTO episodes(run_id,attempt_id,episode_index,start_step,sample,metrics)
                       VALUES(?,?,?,?,?,?) ON CONFLICT(run_id,attempt_id,episode_index) DO UPDATE
                       SET metrics=coalesce(excluded.metrics,episodes.metrics)""",
                   (run_id, attempt, index, sample.get("start_step", 0), encode(sample),
                    encode(metrics) if metrics is not None else None))

    @staticmethod
    def _episode_row(row):
        completed = row["metrics"] is not None
        abandoned = "finished_at" in row.keys() and row["finished_at"] is not None
        return {**json.loads(row["sample"]), "id": row["id"], "attempt_id": row["attempt_id"],
                "episode_index": row["episode_index"], "start_step": row["start_step"],
                "completed": completed, "state": "completed" if completed else "interrupted" if abandoned else "open",
                "metrics": json.loads(row["metrics"]) if row["metrics"] is not None else None}

    def episodes(self, run_id, *, cursor=None, limit=50):
        with self.connect() as db:
            row = self._row(db, run_id)
            config = _stored_configuration(row) or {}
            if config.get("goal_task_v2") is None:
                return self._legacy_episodes(db, run_id, cursor, limit)
            records = db.execute("""SELECT e.*,a.finished_at FROM episodes e JOIN attempts a
                                 ON a.run_id=e.run_id AND a.attempt_id=e.attempt_id
                                 WHERE e.run_id=? AND (? IS NULL OR e.id < ?)
                                 ORDER BY e.id DESC LIMIT ?""", (run_id, cursor, cursor, limit + 1)).fetchall()
            return {"episodes": [self._episode_row(item) for item in records[:limit]],
                    "next_cursor": records[limit - 1]["id"] if len(records) > limit else None}

    @staticmethod
    def _legacy_episodes(db, run_id, cursor, limit):
        # A selectable PPO rollout can contain up to 65,536 one-step episodes.
        stride = 1 << 17
        before = cursor // stride if cursor is not None else None
        rows = db.execute("""SELECT id,attempt_id,payload FROM metrics WHERE run_id=?
                          AND (? IS NULL OR id<=?) AND json_array_length(json_extract(payload,'$.episodes'))>0
                          ORDER BY id DESC LIMIT ?""", (run_id, before, before, limit + 1))
        items = []
        for row in rows:
            episodes = json.loads(row["payload"])["episodes"]
            for index in range(len(episodes) - 1, -1, -1):
                item_id = row["id"] * stride + index
                if cursor is None or item_id < cursor:
                    episode = episodes[index]
                    items.append({**episode, "id": item_id, "attempt_id": row["attempt_id"],
                                  "episode_index": None, "start_step": episode["step"] - episode["length"],
                                  "completed": True, "state": "completed", "metrics": episode})
            if len(items) > limit:
                break
        return {"episodes": items[:limit], "next_cursor": items[limit - 1]["id"] if len(items) > limit else None}

    def list(self, *, trash=False, q=None, algo=None, status=None, category_id=None, group_id=None, sort="created_at"):
        self.reconcile()
        with self.connect() as db:
            sort_column = {"created_at": "r.created_at", "step": "r.step"}[sort]
            rows = db.execute(f"""SELECT r.* FROM runs r LEFT JOIN run_metadata m ON r.id=m.run_id
                WHERE (m.deleted_at IS NOT NULL)=?
                AND (? IS NULL OR instr(lower(m.display_name),lower(?))>0 OR instr(lower(r.id),lower(?))>0)
                AND (? IS NULL OR CASE WHEN json_valid(r.config) THEN json_extract(r.config,'$.algo') END=?)
                AND (? IS NULL OR r.status=?) AND (? IS NULL OR m.category_id=?) AND (? IS NULL OR m.group_id=?)
                ORDER BY {sort_column} DESC,r.id DESC""",
                (trash, q, q, q, algo, algo, status, status, category_id, category_id, group_id, group_id)).fetchall()
            summaries = [self._summary(db, row) for row in rows]
            active = db.execute("SELECT id FROM runs WHERE status IN ('starting','running','pausing','stopping') LIMIT 1").fetchone()
        return {"runs": summaries, "active": active["id"] if active is not None else None}

    def detail(self, run_id):
        self.reconcile()
        with self.connect() as db:
            run_row = self._row(db, run_id)
            result = self._summary(db, run_row)
            if (result["goal_task_v2"] or {}).get("precision"):
                from .artifacts import read_local
                path = self.run_path(run_id) / "precision-review" / "latest.json"
                try:
                    summary = json.loads(read_local(path, 65536))
                    if (summary["run_id"] == run_id and 0 <= summary["step"] <= result["step"]
                            and summary["policy"] == "deterministic" and isinstance(summary["stages"], dict)):
                        result["precision_review"] = summary
                except (ValueError, TypeError, KeyError):
                    pass  # A missing or incomplete diagnostic must not block training controls.
            result["metrics"] = list(reversed([
                {**json.loads(row["payload"]), "attempt_id": row["attempt_id"]}
                for row in db.execute("SELECT payload,attempt_id FROM metrics WHERE run_id=? ORDER BY id DESC LIMIT 600", (run_id,))
            ]))
            result["checkpoints"] = [dict(row) for row in db.execute(
                """SELECT c.attempt_id,c.step,c.path,c.bytes,b.error FROM checkpoints c
                   LEFT JOIN invalid_checkpoints b ON c.run_id=b.run_id AND c.path=b.path
                   WHERE c.run_id=? ORDER BY c.attempt_id DESC,c.step DESC""", (run_id,))]
            if (result["goal_task_v2"] or {}).get("unified"):
                result["gear_review"] = latest_gear_review(
                    self.run_path(run_id), _stored_configuration(run_row), result["checkpoints"])
            result["invalid_checkpoints"] = [dict(row) for row in db.execute(
                "SELECT path,error FROM invalid_checkpoints WHERE run_id=? ORDER BY path", (run_id,))]
            result["resources"] = list(reversed([dict(row) for row in db.execute(
                """SELECT attempt_id,measured_at,cpu_percent,rss_bytes,peak_rss_bytes FROM resource_samples
                   WHERE run_id=? ORDER BY id DESC LIMIT 600""", (run_id,))]))
            result["attempts"] = [dict(row) for row in db.execute(
                """SELECT a.*,r.path as restored_from FROM attempts a
                   LEFT JOIN restorations r ON a.run_id=r.run_id AND a.attempt_id=r.attempt_id
                   WHERE a.run_id=? ORDER BY a.attempt_id""", (run_id,))]
            return result

    def _summary(self, db, row):
        from .task_catalog import identify
        config = _stored_configuration(row) or {}
        goal_task = config.get("goal_task")
        goal_task_v2 = config.get("goal_task_v2")
        physics = config.get("resolved_physics") or {}
        period = physics.get("physics_dt_s", 0) * physics.get("control_substeps", 0)
        hyperparameters = config.get("hyperparameters") or {}
        continuation = self._continuation(db, row["id"])
        metadata = self._metadata(db, row["id"])
        purge = db.execute("SELECT error FROM purge_journal WHERE run_id=?", (row["id"],)).fetchone()
        bytes_used = db.execute("SELECT coalesce(sum(bytes),0) FROM checkpoints WHERE run_id=?", (row["id"],)).fetchone()[0]
        current_episode = db.execute("""SELECT * FROM episodes WHERE run_id=? AND attempt_id=?
                                    AND metrics IS NULL ORDER BY id DESC LIMIT 1""",
                                     (row["id"], row["attempt_id"])).fetchone() if row["status"] in ACTIVE else None
        return {
            **{key: row[key] for key in ("id", "status", "step", "attempt_id", "cpu_percent", "rss_bytes", "peak_rss_bytes", "error", "warning")},
            **{key: config.get(key) for key in ("algo", "seed", "cpu_threads", "buffer_size", "checkpoint_interval")},
            **{key: value for key, value in metadata.items() if key != "deleted_at"},
            **self._latest_episode_statistics(db, row),
            "target_steps": (continuation["estimated_step"] + continuation["additional_steps"]
                             if continuation is not None and continuation["source_step"] is None else config.get("steps")),
            "target_position_m": (config.get("target_position_m", [0.0, 0.0, 1.0] if config.get("format_version") == 1 else None)
                                  if goal_task is None and goal_task_v2 is None else None),
            "goal_task": goal_task, "goal_task_v2": goal_task_v2,
            "actor_initialization": config.get("actor_initialization"),
            "max_episode_steps": (goal_task_v2 or goal_task or config).get("max_episode_steps", 250),
            "control_hz": 1 / period if period > 0 else None,
            "ppo_n_steps": hyperparameters.get("n_steps"),
            "batch_size": hyperparameters.get("batch_size"),
            "continuation_candidate": self._candidate(db, row, config) if metadata["deleted_at"] is None else None,
            "continuation": continuation,
            "retarget": self._retarget(db, row["id"]),
            "fork": self._fork(db, row["id"]),
            "run_dir": str(self.run_path(row["id"])),
            "deleted_at": timestamp(metadata["deleted_at"]),
            "child_count": self._child_count(db, row["id"]),
            "purge_pending": purge is not None, "purge_error": purge["error"] if purge is not None else None,
            "current_episode": self._episode_row(current_episode) if current_episode is not None else None,
            "contract": config.get("contract"), "task_version": identify(config), "net_arch": config.get("net_arch"),
            "custom_hook": ({k: v for k, v in config["custom_hook"].items() if k != "files"}
                            if "custom_hook" in config else None),
            **({"reference_transfer": config["reference_transfer"]} if "reference_transfer" in config else {}),
            "artifact_bytes": bytes_used,
            "created_at": timestamp(row["created_at"]), "updated_at": timestamp(row["updated_at"]),
        }

    @staticmethod
    def _latest_episode_statistics(db, row):
        points = db.execute("""SELECT payload FROM metrics WHERE run_id=? AND attempt_id=?
                              AND json_array_length(json_extract(payload,'$.episodes'))>0
                              ORDER BY id DESC LIMIT 20""", (row["id"], row["attempt_id"]))
        episodes = [episode for point in points for episode in reversed(json.loads(point["payload"])["episodes"])][:20]

        def rate(key):
            values = [episode[key] for episode in episodes if type(episode.get(key)) is bool]
            return 100.0 * sum(values) / len(values) if values else None

        return {"latest_return": episodes[0].get("return") if episodes else None,
                "task_success_rate": rate("task_success"),
                "position_success_rate": rate("position_precision_success"),
                "yaw_success_rate": rate("yaw_precision_success")}
