"""Read-only deterministic exports and offline C++ comparison, no learner updates."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
import pytest

from neuroflight.envs.reference import YAW_VERSION
from neuroflight.model_export.package import _environment, generate
from neuroflight.model_export.verify import compare, verify
from neuroflight.training.artifacts import write_json
from neuroflight.training.checkpoints import publish_checkpoint
from neuroflight.training.managed import _model
from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration
from neuroflight.training.registry import Registry
from neuroflight.workbench.server import create_app


def checkpoint(root, *, latest=True, version=YAW_VERSION):
    registry = Registry(root)
    config = freeze_config(
        algo="ppo", seed=42, steps=256,
        **(dict(goal_task_v2=new_v2_task({"unified": {"timing": "yaw-envelope-v1"}}, algo="ppo"),
                reference_observation_version=version, net_arch=[16, 16, 16]) if latest else dict(goal_task={})),
    )
    run = registry.run_path("20260101T000000Z-ppo-1234567890")
    run.mkdir(parents=True)
    write_json(run / "configuration.json", config)
    registry.create(run.name, config)
    with closing(_environment(config, resolve_frozen_configuration(config))) as env:
        model = _model(config, env, 42)
        item = publish_checkpoint(run, config, model, 1, 0)
    return run, item["checkpoint_id"]


@pytest.mark.parametrize("latest", [True, False])
def test_export_and_compare_native(tmp_path, monkeypatch, latest):
    run, selected = checkpoint(tmp_path, latest=latest)
    source = run / "checkpoints" / selected / "model.zip"
    digest = sha256(source.read_bytes()).hexdigest()
    folder = tmp_path / "pack"
    info = generate(run, selected, folder)
    assert info["input_size"] == (32 if latest else 17)
    assert info["model_sha256"] == digest == sha256(source.read_bytes()).hexdigest()
    assert all(sha256((folder / path).read_bytes()).hexdigest() == hashed
               for path, hashed in info["sha256"].items())
    assert (folder / "sitl/src/neuroflight/replay.cpp").is_file()
    with np.load(folder / "actor_weights.npz", allow_pickle=False) as weights:
        assert all(k.startswith("actor_") or k == "trim" for k in weights.files)
        assert weights["actor_0_weight"].shape[1] == info["input_size"]
    if Path("/usr/bin/c++").exists():
        monkeypatch.setenv("NEUROFLIGHT_SITL_VERIFY", str(tmp_path / "no-build"))
        report = verify(folder)
        assert report["passed"] and report["matches"] == report["samples"] >= 1000
        assert report["sitl"]["status"] == "unavailable" and report["max_error"] <= 1e-5
    with pytest.raises(ValueError, match="不存在"):
        generate(run, selected, folder)
    source.write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        generate(run, selected, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_resume_matches_source_and_can_load(tmp_path):
    run, selected = checkpoint(tmp_path)
    backup = tmp_path / "backup"
    generate(run, selected, backup, kind="resume")
    check = Path("checkpoints") / selected / "model.zip"
    assert (backup / check).read_bytes() == (run / check).read_bytes()
    assert json.loads((run / "configuration.json").read_bytes()) == json.loads((backup / "configuration.json").read_bytes())
    generate(backup, selected, tmp_path / "actor", kind="actor")
    assert not (tmp_path / "actor/checkpoints").exists()


def test_detect_failure_and_reject_non_finite():
    a = np.zeros((1000, 4), dtype=np.float32)
    b = a.copy()
    b[6, 3] = .01
    result = compare(a, b)
    assert result["matches"] == 999 and result["failures"][0]["index"] == 6
    b[3, 0] = np.nan
    with pytest.raises(ValueError, match="有限"):
        compare(a, b)


def test_export_routes(tmp_path):
    run, selected = checkpoint(tmp_path)
    client = TestClient(create_app(data_dir=tmp_path, start_preview=False))
    body = {"run_id": run.name, "checkpoint_id": selected, "kind": "actor"}
    path = "/api/models/export"
    assert client.post(path, json=body, headers={"Origin": "https://example.org"}).status_code == 403
    for change in (dict(run_id="../tmp"), dict(checkpoint_id="../bad"), dict(kind="file"), dict(path="/tmp")):
        assert client.post(path, json={**body, **change}).status_code == 422
    assert client.post("/api/models/verify", json=body).status_code == 422
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text[:300]
    with ZipFile(BytesIO(response.content)) as package:
        assert "actor_weights.npz" in package.namelist() and "configuration.json" not in package.namelist()

@pytest.mark.parametrize("width", [26, 27])
def test_ablation_model_export(tmp_path, monkeypatch, width):
    from neuroflight.envs.reference import WIDTHS

    version = next(key for key, value in WIDTHS.items() if value == width)
    run, selected = checkpoint(tmp_path, version=version)
    folder = tmp_path / "ablation"
    info = generate(run, selected, folder)
    assert info["input_size"] == width
    if Path("/usr/bin/c++").exists():
        monkeypatch.setenv("NEUROFLIGHT_SITL_VERIFY", str(tmp_path / "no-build"))
        assert verify(folder)["passed"]
