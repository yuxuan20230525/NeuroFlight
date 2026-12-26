"""Reward-review storage must preserve the underlying DIRECT training results."""

import gzip
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from neuroflight.training import managed, manager
from neuroflight.training.checkpoints import config_sha256
from neuroflight.training.managed_config import freeze_config


def test_exact_reward_analyzer_explains_sparse_episode_rejection(tmp_path):
    analyzer = Path(__file__).resolve().parents[1] / "scripts" / "analyze-stable-reward-credit"
    replay = runpy.run_path(str(analyzer))["replay_trace"]
    samples = tmp_path / "reward-samples"
    samples.mkdir()
    (samples / "attempt-00000003.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Exact reward attribution requires full reward traces.*3"):
        replay(tmp_path, {(3, 75): {}}, 1)
from neuroflight.training.reward_logging import RewardReview, annotate_review_row, record_reward_logging


def _rows(directory):
    rows = []
    for path in sorted(directory.glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as trace:
            rows.extend(json.loads(line) for line in trace)
    return rows


def _scripted_row(episode, decision, start_step):
    terminal = decision == 123
    row = {
        "episode_index": episode,
        "decision_step": decision,
        "step": start_step + decision,
        "reward": 3.75 if terminal else 0.75,
        "components": {"baseline": 0.75, "early_arrival": 1.0 if terminal else 0.0,
                       "sustained_hover": 2.0 if terminal else 0.0},
        "costs": {"position": 0.03},
        "in_target_position_range": 20 <= decision <= 28 or decision >= 72,
        "all_stability_conditions_met": 25 <= decision <= 28 or decision >= 87,
    }
    annotate_review_row(row, {
        "arrival_event": decision == 28,
        "end_reason": "time_limit" if terminal else None,
        "position_error_m": 0.005,
        "yaw_error_rad": 0.002,
        "angular_velocity_body": [0.0, 0.0, 0.001],
    })
    return row


def test_review_only_keeps_requested_sparse_windows_and_every_hundredth_episode(tmp_path):
    root = record_reward_logging(tmp_path, 1, "review", 0, "a" * 64)
    review = RewardReview(root, attempt_id=1)
    original = [
        _scripted_row(episode, decision, (episode - 99) * 123)
        for episode in (99, 100, 101) for decision in range(1, 124)
    ]
    for start in range(0, len(original), 23):
        chunk = original[start:start + 23]
        review.consume(chunk)
        assert chunk == []
        review.flush()
    review.flush(finished=True)

    sparse = {
        "episode_start": range(1, 5),
        "position_entry": range(16, 25),
        "joint_entry": range(21, 30),
        "arrival": range(24, 33),
        "periodic": (50, 100),
        "episode_end": range(116, 124),
        "terminal": (123,),
        "bonus": (123,),
    }
    by_step = {row["step"]: row for row in original}
    rows = _rows(root)
    steps = [row["step"] for row in rows]
    assert steps == sorted(set(steps))
    vector = "angular_velocity_body_rad_s"
    for row in rows:
        source = by_step[row["step"]]
        scalar_fields = {key: value for key, value in source.items() if key != vector}
        assert {key: row[key] for key in scalar_fields} == scalar_fields
        assert row["attempt_id"] == 1
    for episode in (99, 100, 101):
        expected = {name: set(decisions) for name, decisions in sparse.items()}
        if episode == 100:
            expected["dense_episode"] = set(range(1, 124))
        selected = [row for row in rows if row["episode_index"] == episode]
        assert len(selected) == len(set.union(*expected.values()))
        assert {reason for row in selected for reason in row["sample_reasons"]} == expected.keys()
        for reason, decisions in expected.items():
            assert {row["decision_step"] for row in selected if reason in row["sample_reasons"]} == decisions
        assert {row["decision_step"]: row["event_markers"] for row in selected if "event_markers" in row} == {
            20: ["position_entry"], 25: ["joint_entry"], 28: ["arrival"],
        }
        detailed = set(range(1, 124)) if episode == 100 else {1, 20, 25, 28, 50, 100, 123}
        assert {row["decision_step"] for row in selected if vector in row} == detailed
        assert all(row[vector] == [0.0, 0.0, 0.001] for row in selected if vector in row)
        assert selected[-1]["end_reason"] == "time_limit"
        assert selected[-1]["reward"] == 3.75
    assert not (tmp_path / "reward-trace").exists()


def test_review_marks_an_interrupted_tail_without_inventing_a_terminal_event(tmp_path):
    root = record_reward_logging(tmp_path, 2, "review", 512, "a" * 64)
    review = RewardReview(root, attempt_id=2)
    review.consume([_scripted_row(101, decision, 512) for decision in range(1, 81)])
    review.flush(finished=True)
    rows = _rows(root)
    assert [row["step"] for row in rows if "attempt_end" in row["sample_reasons"]] == list(range(585, 593))
    assert [row["step"] for row in rows if "attempt_end" in row["sample_reasons"]
            and "angular_velocity_body_rad_s" in row] == [592]
    assert all(not {"episode_end", "terminal", "bonus"}.intersection(row["sample_reasons"]) for row in rows)
    assert all(row["end_reason"] is None for row in rows)


def test_attempt_metadata_identifies_sparse_and_legacy_full_coverage(tmp_path):
    hash_value = "b" * 64
    sparse = record_reward_logging(tmp_path, 1, "review", 0, hash_value)
    full = record_reward_logging(tmp_path, 2, "full", 256, hash_value)
    review_path = sparse / "attempt-00000001.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    legacy = json.loads((full / "attempt-00000002.json").read_text(encoding="utf-8"))
    assert sparse.name == "reward-samples" and full.name == "reward-trace"
    for policy, attempt, step in ((review, 1, 0), (legacy, 2, 256)):
        assert policy["format_version"] == 1
        assert policy["attempt_id"] == attempt
        assert policy["start_step"] == step
        assert policy["configuration_sha256"] == hash_value
    assert (review["mode"], review["coverage"]) == ("review", "sparse")
    assert (legacy["mode"], legacy["coverage"]) == ("full", "every_decision")
    assert review["sampling"] == {
        "first_decisions": 4,
        "last_decisions": 8,
        "periodic_decisions": 50,
        "event_context_each_side": 4,
        "event_fields": ["position_entry", "joint_entry", "arrival"],
        "dense_episode_interval": 100,
        "dense_episode_rule": "episode_index % interval == 0",
        "max_context_decisions_pending_at_checkpoint": 8,
        "vector_telemetry_at": ["first_decision", "terminal", "last_interrupted_decision",
                                "periodic", "event_markers", "dense_episode"],
    }
    assert "sampling" not in legacy
    assert record_reward_logging(tmp_path, 1, "review", 0, hash_value) == sparse
    with pytest.raises(ValueError):
        record_reward_logging(tmp_path, 1, "review", 0, "c" * 64)


@pytest.mark.parametrize(("environment_mode", "expected_mode"), [(None, "review"), ("full", "full")])
def test_managed_worker_requests_review_by_default_and_honors_full_opt_in(
    tmp_path, monkeypatch, environment_mode, expected_mode,
):
    if environment_mode is None:
        monkeypatch.delenv("NEUROFLIGHT_REWARD_LOGGING", raising=False)
    else:
        monkeypatch.setenv("NEUROFLIGHT_REWARD_LOGGING", environment_mode)

    config = {"cpu_threads": 1}
    captured = []
    statuses = []
    registry = SimpleNamespace(
        record_process=lambda *_: config,
        run_path=lambda _: tmp_path,
        continuation=lambda _: None,
        retarget=lambda _: None,
        fork=lambda _: None,
        requested=lambda *_: None,
        finish=lambda _, __, status, *args, **kwargs: statuses.append(status),
    )

    def fake_train(run_dir, settings, *, reward_logging, **kwargs):
        assert run_dir == tmp_path and settings is config
        captured.append(reward_logging)
        return {"step": 256, "target_steps": 256, "peak_rss_bytes": 0}

    monkeypatch.setattr(manager, "Registry", lambda _: registry)
    monkeypatch.setattr(manager, "_resource_monitor", lambda *_: None)
    monkeypatch.setattr(manager.os, "sched_setaffinity", lambda *_: None)
    monkeypatch.setattr(manager.signal, "signal", lambda *_: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(managed, "train_managed", fake_train)
    with (tmp_path / "inherited-slot").open("wb") as isolated_handle:
        assert manager._work(tmp_path, "test-run", 1, isolated_handle.fileno()) == 0
    assert captured == [expected_mode]
    assert statuses == ["completed"]


def test_default_real_worker_publishes_reward_samples_without_full_trace(tmp_path):
    registry = manager.Registry(tmp_path)
    config = freeze_config(
        algo="ppo", seed=42, steps=256, cpu_threads=1, checkpoint_interval=256,
        goal_task_v2={"max_episode_steps": 64, "success": {"hold_s": 0.04}, "scoring": {}},
    )
    run_id = "local-test-worker"
    run = registry.run_path(run_id)
    run.mkdir(parents=True)
    registry.create(run_id, config)
    worker_environment = dict(os.environ)
    worker_environment.pop("NEUROFLIGHT_REWARD_LOGGING", None)
    with (tmp_path / "inherited-test-handle").open("wb") as handle:
        worker = subprocess.run(
            [sys.executable, "-m", "neuroflight.training.manager", str(tmp_path), run_id, "1", str(handle.fileno())],
            env=worker_environment, pass_fds=(handle.fileno(),),
            capture_output=True, text=True, timeout=30,
        )
    assert worker.returncode == 0, worker.stderr
    assert registry.detail(run_id)["status"] == "completed"
    root = run / "reward-samples"
    metadata = json.loads((root / "attempt-00000001.json").read_text(encoding="utf-8"))
    assert metadata["mode"] == "review" and metadata["configuration_sha256"] == config_sha256(config)
    rows = _rows(root)
    assert 0 < len(rows) < config["steps"]
    assert sum("terminal" in row["sample_reasons"] for row in rows) > 0
    assert not (run / "reward-trace").exists()


def _train_attempt(directory, config, attempt, *, pause_at=None, **logging):
    events = []

    def should_pause():
        return pause_at is not None and any(
            event["type"] == "progress" and event["step"] >= pause_at for event in events
        )

    result = managed.train_managed(
        directory, config, attempt_id=attempt, resume=attempt > 1,
        emit=events.append, stop_requested=should_pause, **logging,
    )
    checkpoint = directory / result["checkpoint"]["path"]
    manifest = json.loads((checkpoint / "manifest.json").read_text(encoding="utf-8"))
    return events, checkpoint, manifest


def _checkpoint_tensors(checkpoint, name):
    with ZipFile(checkpoint / "model.zip") as archive, archive.open(name) as contents:
        return torch.load(contents, map_location="cpu", weights_only=True)


def _assert_exact_tensors(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_exact_tensors(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_exact_tensors(actual_item, expected_item)
    else:
        assert actual == expected


def _episodes(events):
    return [row for event in events if event["type"] == "progress" for row in event["episodes"]]


def test_review_and_legacy_full_have_identical_ppo_results_through_pause_resume(tmp_path):
    config = freeze_config(
        algo="ppo", seed=42, steps=512, cpu_threads=1, checkpoint_interval=256,
        goal_task_v2={
            "max_episode_steps": 16,
            "success": {"position_m": 1.0, "linear_speed_m_s": 10.0, "tilt_deg": 75.0,
                        "yaw_error_deg": 180.0, "angular_speed_rad_s": 10.0, "hold_s": 0.04},
            "curriculum": {"window_episodes": 2},
            "scoring": {"position_weight": 2.0, "early_arrival_max": 3.0, "sustained_hover_max": 7.0},
        },
    )
    legacy, review = tmp_path / "legacy", tmp_path / "review"
    legacy_paused = _train_attempt(legacy, config, 1, pause_at=256)
    review_paused = _train_attempt(review, config, 1, pause_at=256, reward_logging="review")
    # Assert compatibility in both directions, including cross-mode restoration of an existing checkpoint.
    legacy_final = _train_attempt(legacy, config, 2, reward_logging="review")
    review_final = _train_attempt(review, config, 2, reward_logging="full")

    for (old_events, old_checkpoint, old_manifest), (events, checkpoint, manifest), step in (
        (legacy_paused, review_paused, 256),
        (legacy_final, review_final, 512),
    ):
        old_episodes = _episodes(old_events)
        assert old_episodes and any(row["task_success"] and row["sustained_hover_bonus"] > 0 for row in old_episodes)
        assert _episodes(events) == old_episodes
        for key in ("step", "updates", "episode_count", "config", "config_sha256", "curriculum_state", "runtime_rng"):
            assert manifest[key] == old_manifest[key]
        assert manifest["step"] == step and manifest["config_sha256"] == config_sha256(config)
        for member in ("policy.pth", "policy.optimizer.pth"):
            _assert_exact_tensors(_checkpoint_tensors(checkpoint, member), _checkpoint_tensors(old_checkpoint, member))

    for final, paused in ((legacy_final, legacy_paused), (review_final, review_paused)):
        restored = next(event for event in final[0] if event["type"] == "restored")
        assert restored["checkpoint_id"] == paused[2]["checkpoint_id"]
        assert restored["curriculum_state"] == paused[2]["curriculum_state"]

    assert _rows(legacy / "reward-trace")
    assert _rows(review / "reward-trace")
    assert not (legacy / "reward-trace" / "attempt-00000001.json").exists()
    full = json.loads((review / "reward-trace" / "attempt-00000002.json").read_text(encoding="utf-8"))
    assert full["coverage"] == "every_decision" and full["start_step"] == 256
    for directory, sparse_attempt, dense_attempt in ((legacy, 2, 1), (review, 1, 2)):
        dense_rows = _rows(directory / "reward-trace")
        dense_start = (dense_attempt - 1) * 256 + 1
        assert [row["step"] for row in dense_rows] == list(range(dense_start, dense_start + 256))
        sparse_rows = _rows(directory / "reward-samples")
        assert sparse_rows and {row["attempt_id"] for row in sparse_rows} == {sparse_attempt}
        assert not (directory / "reward-samples" / f"attempt-{dense_attempt:08d}.json").exists()
        metadata_path = directory / "reward-samples" / f"attempt-{sparse_attempt:08d}.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["start_step"] == (sparse_attempt - 1) * 256
        assert metadata["configuration_sha256"] == config_sha256(config)
