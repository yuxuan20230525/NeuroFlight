"""Additive workbench schema updates with a verified pre-migration backup."""

from contextlib import closing
import fcntl
from pathlib import Path
import os
import sqlite3
from tempfile import NamedTemporaryFile
from time import time_ns

from .slots import training_slot


SCHEMA_VERSION = 6
SCHEMA_V6 = """
CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY, name TEXT COLLATE NOCASE UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS experiment_groups (
    id INTEGER PRIMARY KEY, name TEXT COLLATE NOCASE UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS run_metadata (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), display_name TEXT,
    category_id INTEGER REFERENCES categories(id),
    group_id INTEGER REFERENCES experiment_groups(id), deleted_at REAL
);
CREATE INDEX IF NOT EXISTS run_metadata_category ON run_metadata(category_id);
CREATE INDEX IF NOT EXISTS run_metadata_group ON run_metadata(group_id);
CREATE TABLE IF NOT EXISTS forks (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), source_run_id TEXT NOT NULL REFERENCES runs(id),
    payload TEXT NOT NULL, ready INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS forks_by_source ON forks(source_run_id);
CREATE INDEX IF NOT EXISTS continuations_by_source ON continuations(source_run_id);
CREATE INDEX IF NOT EXISTS retargets_by_source ON retargets(source_run_id);
CREATE TABLE IF NOT EXISTS worker_leases (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), pid INTEGER NOT NULL, process_identity TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, attempt_id INTEGER NOT NULL, episode_index INTEGER NOT NULL,
    start_step INTEGER NOT NULL, sample TEXT NOT NULL, metrics TEXT,
    UNIQUE(run_id, attempt_id, episode_index),
    FOREIGN KEY (run_id, attempt_id) REFERENCES attempts(run_id, attempt_id)
);
CREATE INDEX IF NOT EXISTS episodes_by_run ON episodes(run_id, id);
CREATE TABLE IF NOT EXISTS purge_journal (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), quarantine_name TEXT NOT NULL,
    device INTEGER NOT NULL, inode INTEGER NOT NULL,
    isolated INTEGER NOT NULL DEFAULT 0, error TEXT
);
"""


def _backup(db: sqlite3.Connection, path: Path, version: int) -> Path:
    final = path.with_name(f"{path.stem}.v{version}-{time_ns()}.backup.sqlite3")
    with NamedTemporaryFile(prefix=".registry-backup-", dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        with closing(sqlite3.connect(staged)) as backup:
            db.backup(backup)
            if backup.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError("实验数据库备份未通过一致性检查。")
        with staged.open("rb") as stored:
            os.fsync(stored.fileno())
        staged.rename(final)
        directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        staged.unlink(missing_ok=True)
    return final


def migrate(db: sqlite3.Connection, path: Path, legacy_schema: str) -> None:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == SCHEMA_VERSION:
        return
    # First launch can concurrently open the same empty file from the home,
    # monitor and preview services. Serialise only schema installation per
    # data directory, including the WAL switch before BEGIN IMMEDIATE.
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version > SCHEMA_VERSION:
            raise RuntimeError("实验数据库版本高于当前程序支持的版本。")
        known_tables = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone()
        if version == 0 and known_tables is None:
            # A fresh root can be created while a different root owns the training slot.
            _install(db, legacy_schema)
            return
        with training_slot():
            _backup(db, path, version)
            _install(db, legacy_schema)
    finally:
        os.close(directory)


def _install(db: sqlite3.Connection, legacy_schema: str) -> None:
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("BEGIN IMMEDIATE;\n" + legacy_schema + SCHEMA_V6
                     + f"PRAGMA user_version={SCHEMA_VERSION};\nCOMMIT;")
