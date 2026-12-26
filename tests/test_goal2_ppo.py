import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from neuroflight.training import artifacts
from neuroflight.training.ppo import evaluate_run, train_ppo


def _run_cli(directory: Path, *arguments: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in {"DISPLAY", "WAYLAND_DISPLAY", "PYTHONPATH"}}
    env.update(PATH="/usr/bin:/bin", NEUROFLIGHT_DATA_DIR=str(directory))
    result = subprocess.run(
        [sys.executable, "-m", "neuroflight", *arguments],
        cwd=directory,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def training_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp("goal2-data")
    result = _run_cli(directory, "train", "--algo", "ppo", "--profile", "x500", "--seed", "42", "--steps", "2048")
    run_dir = Path(result["run_dir"])
    return directory, run_dir, result


def test_real_sampling_policy_updates_and_fresh_process_evaluation(training_run):
    directory, run_dir, train = training_run
    assert run_dir.parent == directory
    assert train["sampled_steps"] == 2048
    assert isfinite(train["actor_parameter_l2_change"]) and train["actor_parameter_l2_change"] > 0
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_sha256"] == hashlib.sha256((run_dir / "model.zip").read_bytes()).hexdigest()
    assert manifest["config"]["policy"] == "MlpPolicy"
    assert manifest["config"]["env_count"] == 1
    assert manifest["config"]["n_steps"] == 256
    assert manifest["config"]["batch_size"] == 64
    assert manifest["config"]["n_epochs"] == 2
    assert manifest["seed"] == 42
    assert manifest["policy_seed"] != manifest["environment_seed"]
    assert manifest["device"] == "cpu"
    assert manifest["contract"] == artifacts.contract("x500")
    assert manifest["metrics"]["last_update"]["train/n_updates"] == 16

    report = _run_cli(directory, "eval", "--run-dir", str(run_dir))
    assert report["probe_verified"] is True
    assert report["model_sha256"] == manifest["model_sha256"]
    assert [episode["seed"] for episode in report["episodes"]] == [1001, 1002, 1003, 1004, 1005]
    for episode in report["episodes"]:
        assert 1 <= episode["length"] <= 250
        assert isfinite(episode["return"])
        assert isfinite(episode["position_rmse_m"]) and episode["position_rmse_m"] >= 0
        assert episode["terminated"] != episode["truncated"]
        assert episode["end_reason"] in {"ground_contact", "out_of_bounds", "excessive_tilt", "time_limit"}
    saved = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert saved["episodes"] == report["episodes"]


@pytest.mark.parametrize("invalid", ["model", "contract"])
def test_evaluation_rejects_tampered_model_and_mismatched_contract(training_run, tmp_path, invalid):
    _, original, _ = training_run
    for filename in ["model.zip", "manifest.json"]:
        shutil.copyfile(original / filename, tmp_path / filename)
    if invalid == "model":
        model = tmp_path / "model.zip"
        model.write_bytes(model.read_bytes() + b"changed")
        expected = "SHA-256"
    else:
        file = tmp_path / "manifest.json"
        data = json.loads(file.read_text(encoding="utf-8"))
        data["contract"]["observation_contract_version"] = "incompatible"
        file.write_text(json.dumps(data), encoding="utf-8")
        expected = "环境契约"
    with pytest.raises(ValueError, match=expected):
        evaluate_run(tmp_path)
    assert not (tmp_path / "evaluation.json").exists()


def test_training_rejects_invalid_rollout_sizes_and_seeds(tmp_path):
    with pytest.raises(ValueError, match="整数倍"):
        train_ppo(steps=300, data_dir=tmp_path)
    with pytest.raises(ValueError, match="训练种子"):
        train_ppo(seed=-1, data_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_data_directory_respects_configured_mount_and_environment_override(tmp_path, monkeypatch):
    project = tmp_path / "project"
    configs = project / "configs"
    configs.mkdir(parents=True)
    (configs / "default.toml").write_text('[experiment]\ndata_dir = "runs"\nrequire_mount = false\n')
    (configs / "local.toml").write_text('[experiment]\ndata_dir = "other-disk"\nrequire_mount = true\n')
    monkeypatch.setattr(artifacts, "project_directory", lambda: project)
    monkeypatch.delenv("NEUROFLIGHT_DATA_DIR", raising=False)
    with pytest.raises(RuntimeError, match="尚未挂载"):
        artifacts.training_data_directory()
    assert not (project / "other-disk").exists()
    allowed = tmp_path / "external"
    monkeypatch.setenv("NEUROFLIGHT_DATA_DIR", str(allowed))
    assert artifacts.training_data_directory() == allowed
    assert allowed.is_dir()
