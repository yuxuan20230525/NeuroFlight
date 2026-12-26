import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "review-reward-episode.py"
RUN = "test-ppo"


def _database(root):
    config = {"goal_task_v2": {"max_episode_steps": 500}}
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    digest = sha256(payload.encode()).hexdigest()
    database = root / "experiments.sqlite3"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE runs (id TEXT, config TEXT, step INTEGER, attempt_id INTEGER);
            CREATE TABLE attempts (run_id TEXT, attempt_id INTEGER, status TEXT, end_step INTEGER);
            CREATE TABLE episodes (
                run_id TEXT, attempt_id INTEGER, episode_index INTEGER,
                start_step INTEGER, sample TEXT, metrics TEXT
            );
            CREATE TABLE checkpoints (run_id TEXT, path TEXT, attempt_id INTEGER, step INTEGER);
            CREATE TABLE invalid_checkpoints (run_id TEXT, path TEXT, error TEXT);
        """)
        db.execute("INSERT INTO runs VALUES (?, ?, 130, 2)", (RUN, payload))
        db.executemany("INSERT INTO attempts VALUES (?, ?, ?, ?)", (
            (RUN, 1, "interrupted", 117), (RUN, 2, "running", None),
        ))
        db.executemany("INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?)", (
            (RUN, 1, 9, 100, '{"seed":1}', '{"length":10,"step":110}'),
            (RUN, 2, 9, 100, '{"seed":2}', '{"length":10,"step":110}'),
            (RUN, 2, 10, 110, '{"seed":3}', None),
        ))
        db.executemany("INSERT INTO checkpoints VALUES (?, ?, ?, ?)", (
            (RUN, "checkpoints/00000001-000000000098", 1, 98),
            (RUN, "checkpoints/00000002-000000000109", 2, 109),
        ))
    return config, digest, database


def _write_shard(root, attempt, first, last, rows):
    path = root / f"{attempt:08d}-{first:012d}-{last:012d}.jsonl.gz"
    path.write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))


def _export(root, index):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--data-dir", str(root), "--run-id", RUN,
         "--attempt-id", "2", "--episode-index", str(index)],
        capture_output=True, check=True, text=True,
    )
    return json.loads(result.stdout)


def test_export_keeps_real_rows_and_distinguishes_attempts(tmp_path):
    config, digest, database = _database(tmp_path)
    run_dir = tmp_path / "experiments" / RUN
    sparse = run_dir / "reward-samples"
    dense = run_dir / "reward-trace"
    checkpoint = run_dir / "checkpoints" / "00000001-000000000098"
    for path in (sparse, dense, checkpoint):
        path.mkdir(parents=True)
    (checkpoint / "manifest.json").write_text(json.dumps({
        "checkpoint_id": checkpoint.name, "step": 98, "attempt_id": 1,
        "config": config, "config_sha256": digest,
        "files": {"model.zip": {"sha256": "a" * 64}},
    }))
    (sparse / "attempt-00000002.json").write_text(json.dumps({
        "attempt_id": 2, "configuration_sha256": digest, "coverage": "sparse",
    }))
    _write_shard(dense, 2, 101, 102, [
        {"step": step, "decision_step": step - 100, "episode_index": 9} for step in (101, 102)
    ])
    _write_shard(sparse, 2, 107, 111, [
        {"step": 107, "decision_step": 7, "episode_index": 9, "attempt_id": 2},
        {"step": 110, "decision_step": 10, "episode_index": 9, "attempt_id": 2},
        {"step": 111, "decision_step": 1, "episode_index": 10, "attempt_id": 2},
    ])
    for ignored_or_damaged in (
        "00000001-000000000101-000000000110.jsonl.gz",
        "00000002-000000000201-000000000210.jsonl.gz",
        "00000002-000000000104-000000000105.jsonl.gz",
    ):
        (dense / ignored_or_damaged).write_bytes(b"not a gzip stream")
    original_database = database.read_bytes()

    result = _export(tmp_path, 9)

    assert result["sample"] == {"seed": 2}
    assert result["configuration_sha256"] == digest
    assert result["checkpoint_at_or_before_episode"]["step"] == 98
    assert result["checkpoint_at_or_before_episode"]["declared_model_sha256"] == "a" * 64
    assert result["logging_metadata"]["reward-samples"]["coverage"] == "sparse"
    assert result["coverage"] == {
        "expected_decisions": 10, "observed_decisions": 4, "duplicate_rows": 0,
        "missing_step_intervals_inclusive": [[103, 106], [108, 109]],
    }
    assert [row["data"]["step"] for row in result["records"]] == [101, 102, 107, 110]
    assert len(result["shards"]) == 2
    assert len(result["errors"]) == 1
    assert "000000000104" in result["errors"][0]["path"]
    assert database.read_bytes() == original_database


def test_incomplete_episode_uses_only_indexed_progress(tmp_path):
    _database(tmp_path)

    result = _export(tmp_path, 10)

    assert not result["episode_complete"]
    assert result["metrics"] is None
    assert result["last_step_source"] == "indexed_attempt_progress"
    assert (result["first_step"], result["last_step"]) == (111, 130)
    assert result["coverage"]["missing_step_intervals_inclusive"] == [[111, 130]]
    assert not result["records"]
