#!/usr/bin/env python3
"""Export one training episode and the decision rows actually retained for it."""

import argparse
from contextlib import closing
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import zlib


SHARD = re.compile(r"([0-9]{8,})-([0-9]{12,})-([0-9]{12,})\.jsonl\.gz")
CHECKPOINT = re.compile(r"checkpoints/([0-9]{8,})-([0-9]{12,})")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-_.]*")
TRACE_DIRECTORIES = ("reward-samples", "reward-trace")


def _indexed_episode(data_dir, run_id, attempt_id, episode_index):
    uri = (data_dir / "experiments.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN")
        episode = connection.execute(
            """SELECT e.start_step, e.sample, e.metrics, r.config, r.step AS run_step,
                      r.attempt_id AS active_attempt, a.status, a.end_step
               FROM episodes AS e
               JOIN runs AS r ON r.id = e.run_id
               JOIN attempts AS a ON a.run_id = e.run_id AND a.attempt_id = e.attempt_id
               WHERE e.run_id = ? AND e.attempt_id = ? AND e.episode_index = ?""",
            (run_id, attempt_id, episode_index),
        ).fetchone()
        if episode is None:
            raise ValueError("未找到指定实验、训练段和回合。")
        checkpoint = connection.execute(
            """SELECT c.path, c.attempt_id, c.step, i.error
               FROM checkpoints AS c
               LEFT JOIN invalid_checkpoints AS i ON i.run_id = c.run_id AND i.path = c.path
               WHERE c.run_id = ? AND c.attempt_id <= ? AND c.step <= ?
               ORDER BY c.step DESC, c.attempt_id DESC, c.path DESC LIMIT 1""",
            (run_id, attempt_id, episode["start_step"]),
        ).fetchone()
    return episode, checkpoint


def _config_hash(config):
    canonical = json.dumps(config, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def _checkpoint_reference(run_dir, indexed, config_hash):
    if indexed is None:
        return None
    result = dict(indexed)
    try:
        match = CHECKPOINT.fullmatch(result["path"])
        if match is None or tuple(map(int, match.groups())) != (result["attempt_id"], result["step"]):
            raise ValueError("检查点索引路径与训练段或步号不符。")
        manifest = (run_dir / result["path"] / "manifest.json").read_bytes()
        payload = json.loads(manifest)
        if (payload["checkpoint_id"], payload["attempt_id"], payload["step"]) != (
                Path(result["path"]).name, result["attempt_id"], result["step"]):
            raise ValueError("检查点清单与索引不符。")
        if payload["config_sha256"] != config_hash or _config_hash(payload["config"]) != config_hash:
            raise ValueError("检查点清单配置哈希与实验冻结配置不符。")
        result.update(manifest_sha256=sha256(manifest).hexdigest(),
                      declared_model_sha256=payload["files"]["model.zip"]["sha256"])
    except (OSError, ValueError, TypeError, KeyError) as error:
        result["manifest_error"] = str(error)
    return result


def _metadata(directory, attempt_id, config_hash):
    path = directory / f"attempt-{attempt_id:08d}.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["attempt_id"] != attempt_id or meta["configuration_sha256"] != config_hash:
        raise ValueError("日志元数据与训练段或实验冻结配置不符。")
    return meta


def _rows_in_shard(path, first, last, begin, end, attempt_id, episode_index):
    observed = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            step = row["step"]
            if type(step) is not int or not first <= step <= last:
                raise ValueError("日志步号超出文件名声明的范围。")
            if row.get("attempt_id", attempt_id) != attempt_id:
                raise ValueError("日志行和文件名中的训练段不符。")
            if begin < step <= end and row["episode_index"] == episode_index:
                if row["decision_step"] != step - begin:
                    raise ValueError("决策步与回合的全局起始步不一致。")
                observed.append(row)
    return observed


def _trace_rows(run_dir, config_hash, attempt_id, episode_index, begin, end):
    records, shards, metadata, errors = [], [], {}, []
    for name in TRACE_DIRECTORIES:
        root = run_dir / name
        try:
            meta = _metadata(root, attempt_id, config_hash)
            if meta is not None:
                metadata[name] = meta
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append({"path": f"{name}/attempt-{attempt_id:08d}.json", "error": str(error)})
        for path in sorted(root.glob("*.jsonl.gz")):
            match = SHARD.fullmatch(path.name)
            if match is None:
                continue
            attempt, first, last = map(int, match.groups())
            if attempt != attempt_id or first > last or end <= begin or last <= begin or first > end:
                continue
            source = f"{name}/{path.name}"
            try:
                rows = _rows_in_shard(path, first, last, begin, end, attempt_id, episode_index)
            except (OSError, EOFError, ValueError, TypeError, KeyError, zlib.error) as error:
                errors.append({"path": source, "error": str(error)})
                continue
            shards.append({"path": source, "first_step": first, "last_step": last, "observed_rows": len(rows)})
            records.extend({"source": source, "data": row} for row in rows)
    records.sort(key=lambda item: item["data"]["step"])
    return records, shards, metadata, errors


def _coverage(begin, end, records):
    observed = sorted({item["data"]["step"] for item in records})
    missing = []
    previous = begin
    for step in observed + [end + 1]:
        if step > previous + 1:
            missing.append([previous + 1, step - 1])
        previous = step
    return {
        "expected_decisions": end - begin,
        "observed_decisions": len(observed),
        "duplicate_rows": len(records) - len(observed),
        "missing_step_intervals_inclusive": missing,
    }


def export_episode(data_dir, run_id, attempt_id, episode_index):
    if RUN_ID.fullmatch(run_id) is None:
        raise ValueError("实验编号包含不允许的字符。")
    indexed, checkpoint = _indexed_episode(data_dir, run_id, attempt_id, episode_index)
    config = json.loads(indexed["config"])
    config_hash = _config_hash(config)
    horizon = config["goal_task_v2"]["max_episode_steps"]
    sample = json.loads(indexed["sample"])
    metrics = json.loads(indexed["metrics"]) if indexed["metrics"] is not None else None
    begin = indexed["start_step"]
    if metrics is not None:
        length = metrics["length"]
        if type(length) is not int or not 1 <= length <= horizon:
            raise ValueError("回合持续步数超出冻结配置范围。")
        end = begin + length
        if "step" in metrics and metrics["step"] != end:
            raise ValueError("回合终点与数据库保存的步号不符。")
    else:
        observed_end = indexed["end_step"]
        if observed_end is None and indexed["active_attempt"] == attempt_id:
            observed_end = indexed["run_step"]
        end = max(begin, min(begin + horizon, observed_end if observed_end is not None else begin))

    run_dir = data_dir / "experiments" / run_id
    records, shards, metadata, errors = _trace_rows(run_dir, config_hash, attempt_id, episode_index, begin, end)
    return {
        "format_version": 1,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "episode_index": episode_index,
        "attempt_status": indexed["status"],
        "episode_complete": metrics is not None,
        "first_step": begin + 1,
        "last_step": end,
        "last_step_source": "episode_metrics" if metrics is not None else "indexed_attempt_progress",
        "configuration_sha256": config_hash,
        "checkpoint_at_or_before_episode": _checkpoint_reference(run_dir, checkpoint, config_hash),
        "sample": sample,
        "metrics": metrics,
        "coverage": _coverage(begin, end, records),
        "logging_metadata": metadata,
        "shards": shards,
        "errors": errors,
        "records": records,
    }


def _positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("须为正整数。")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="/mnt/neuroflight-data", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--attempt-id", required=True, type=_positive)
    parser.add_argument("--episode-index", required=True, type=_positive)
    args = parser.parse_args()
    try:
        result = export_episode(args.data_dir, args.run_id, args.attempt_id, args.episode_index)
        output = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"无法导出回合：{error}\n")
    print(output)


if __name__ == "__main__":
    main()
