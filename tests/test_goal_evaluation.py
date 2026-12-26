from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest

from neuroflight.envs.goal_task import HELDOUT_TARGETS_M
from neuroflight.training.checkpoints import config_sha256
from neuroflight.training.goal_evaluation import CASES, evaluate_goal_run
from neuroflight.training.managed import train_managed
from neuroflight.training.managed_config import freeze_config


@pytest.fixture(scope="module")
def evaluation_source(tmp_path_factory):
    path = tmp_path_factory.mktemp("goal-evaluation")
    config = freeze_config(
        algo="ppo", steps=512, seed=42, checkpoint_interval=256, cpu_threads=1,
        goal_task={"max_episode_steps": 250},
    )
    train_managed(path, config, attempt_id=1, resume=False, emit=lambda _: None, stop_requested=lambda: False)
    return path, config


def _digests(directory: Path) -> dict:
    return {path.relative_to(directory): sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def test_heldout_suite_preserves_fixed_positions_and_reproduces_seeded_state(evaluation_source):
    run, config = evaluation_source
    before = _digests(run)
    selected_seeds = [1001, 1002]
    report = evaluate_goal_run(run, config, seeds=selected_seeds)
    assert report == evaluate_goal_run(run, config, seeds=selected_seeds)
    json.dumps(report, allow_nan=False)
    assert _digests(run) == before
    assert report["config_sha256"] == config_sha256(config)
    assert report["checkpoint"]["step"] == 512
    location = Path(report["checkpoint"]["path"])
    assert report["checkpoint"]["model_sha256"] == before[location / "model.zip"]
    assert report["checkpoint"]["manifest_sha256"] == before[location / "manifest.json"]
    assert report["priority_case"] == "B"
    assert report["seeds"] == selected_seeds
    assert report["training_task"]["max_episode_steps"] == 250
    assert report["evaluation_max_episode_steps"] == 500
    assert (report["physics_dt_s"], report["control_hz"], report["episode_limit_simulated_seconds"]) == (0.004, 50, 10)
    assert {target for _, _, target in CASES} == set(HELDOUT_TARGETS_M)
    assert len(report["cases"]) == 5
    for case, (case_id, initial, target) in zip(report["cases"], CASES, strict=True):
        assert case["id"] == case_id
        assert tuple(case["initial_position_m"]) == initial
        assert tuple(case["target_position_m"]) == target
        assert len(case["episodes"]) == 2
        for episode, seed in zip(case["episodes"], selected_seeds, strict=True):
            assert episode["seed"] == seed
            assert tuple(episode["initial_position_m"]) == initial
            assert tuple(episode["target_position_m"]) == target
            assert 1 <= episode["length"] <= 500
            assert episode["terminated"] != episode["truncated"]
            assert episode["completed_horizon"] == episode["truncated"]
            assert episode["position_rmse_m"] >= 0
            assert episode["mean_reward_per_step"] == pytest.approx(episode["return"] / episode["length"])
        first, second = case["episodes"]
        assert first["initial_orientation_xyzw"] != second["initial_orientation_xyzw"]
        assert 0 <= case["summary"]["position_precision_success_rate"] <= 1


def test_evaluation_explicit_checkpoint_and_corrupt_latest_fallback(evaluation_source, tmp_path):
    source, config = evaluation_source
    run = tmp_path / "run"
    shutil.copytree(source, run)
    previous, last = sorted((run / "checkpoints").iterdir())[-2:]
    report = evaluate_goal_run(run, config, seeds=[1001], checkpoint_id=previous.name)
    assert report["checkpoint"]["step"] == 256
    (last / "model.zip").write_bytes(b"bad checkpoint")
    with pytest.raises(ValueError):
        evaluate_goal_run(run, config, seeds=[1001], checkpoint_id=last.name)
    report = evaluate_goal_run(run, config, seeds=[1001])
    assert report["checkpoint"]["step"] == 256
    assert report["skipped_checkpoints"][0]["path"] == f"checkpoints/{last.name}"
    assert (last / "model.zip").read_bytes() == b"bad checkpoint"


def test_evaluation_rejects_legacy_configuration_and_invalid_seeds(evaluation_source):
    run, config = evaluation_source
    old_config = freeze_config(algo="ppo", steps=256, seed=42)
    with pytest.raises(ValueError, match="目标条件环境"):
        evaluate_goal_run(run, old_config)
    with pytest.raises(ValueError, match="评估种子"):
        evaluate_goal_run(run, config, seeds=[True])
    with pytest.raises(ValueError, match="重复"):
        evaluate_goal_run(run, config, seeds=[1001, 1001])
