from contextlib import closing
import errno
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from neuroflight.configuration import freeze_pair, resolve_pair
from neuroflight.envs.hover import HoverEnv
from neuroflight.training.checkpoints import REPLAY_FIELDS, restore_latest
from neuroflight.training.managed import _model, freeze_config, train_managed


def _independent_worker(run_dir, config, attempt, resume, stop_at=None):
    script = """
from pathlib import Path
import json
import sys
from neuroflight.training.managed import train_managed

settings = json.load(sys.stdin)
events = []
def should_stop():
    stop_at = settings['stop_at']
    return stop_at is not None and any(event.get('step', -1) >= stop_at for event in events)

result = train_managed(
    Path(settings['run_dir']), settings['config'], attempt_id=settings['attempt'], resume=settings['resume'],
    emit=events.append, stop_requested=should_stop,
)
print(json.dumps({'events': events, 'result': result}, allow_nan=False))
"""
    env = {key: value for key, value in os.environ.items() if key not in {"DISPLAY", "WAYLAND_DISPLAY"}}
    env["PATH"] = "/usr/bin:/bin"
    invocation = subprocess.run(
        [sys.executable, "-c", script], cwd=run_dir.parent, env=env, capture_output=True, check=True,
        input=json.dumps({"run_dir": str(run_dir), "config": config,
                          "attempt": attempt, "resume": resume, "stop_at": stop_at}),
        text=True, timeout=60,
    )
    return json.loads(invocation.stdout)


def _optimizer_steps(checkpoint: Path, names: tuple[str, ...]) -> list[float]:
    results = []
    with ZipFile(checkpoint) as archive:
        for name in names:
            with archive.open(name) as raw:
                state = torch.load(raw, map_location="cpu", weights_only=True)["state"]
            results.append(max(float(parameter["step"]) for parameter in state.values()))
    return results


def _policy_weights(checkpoint: Path) -> dict:
    with ZipFile(checkpoint) as archive, archive.open("policy.pth") as raw:
        return torch.load(raw, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_real_training_checkpoint_and_fresh_process_resume(tmp_path, algo):
    run = tmp_path / "run"
    config = freeze_config(
        algo=algo, steps=512, seed=42, checkpoint_interval=256, buffer_size=192 if algo == "sac" else None,
    )
    first = _independent_worker(run, config, 1, False, stop_at=256)
    second = _independent_worker(run, config, 2, True)
    before, after = (entry["result"]["checkpoint"] for entry in (first, second))
    assert before["step"] == 256
    assert after["step"] == 512
    assert before["attempt_id"] == 1 and after["attempt_id"] == 2
    assert 0 < before["updates"] < after["updates"]
    restored = next(event for event in second["events"] if event["type"] == "restored")
    assert restored["checkpoint_id"] == before["checkpoint_id"]
    assert restored["step"] == before["step"]
    assert restored["updates"] == before["updates"]
    assert restored["environment_seed"] != first["events"][0]["environment_seed"]
    assert any(event.get("episode_return") is not None for event in second["events"])
    assert after["bytes"] > 0 and second["result"]["peak_rss_bytes"] > 0
    initial_dir, final_dir = run / before["path"], run / after["path"]
    names = ("policy.optimizer.pth",)
    if algo == "sac":
        names = ("actor.optimizer.pth", "critic.optimizer.pth", "ent_coef_optimizer.pth")
    initial_steps = _optimizer_steps(initial_dir / "model.zip", names)
    final_steps = _optimizer_steps(final_dir / "model.zip", names)
    assert all(0 < old < new for old, new in zip(initial_steps, final_steps, strict=True))
    old_weights, new_weights = (_policy_weights(path / "model.zip") for path in (initial_dir, final_dir))
    assert all(torch.isfinite(weight).all() for weight in new_weights.values())
    actor = "mlp_extractor.policy_net." if algo == "ppo" else "actor."
    assert any(not torch.equal(weight, old_weights[name]) for name, weight in new_weights.items()
               if name.startswith(actor))
    manifest = json.loads((initial_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"] == config
    assert manifest["files"]["model.zip"]["sha256"] == sha256((initial_dir / "model.zip").read_bytes()).hexdigest()
    if algo == "sac":
        assert before["replay_size"] == after["replay_size"] == 192
        assert manifest["replay"] == {"capacity": 192, "pos": 64, "full": True, "rows": 192}
        assert np.isfinite(manifest["log_entropy_coefficient"]) and manifest["log_entropy_coefficient"] != 0
        environment = HoverEnv(configuration=resolve_pair(config["vehicle"], config["scene"]))
        with closing(environment):
            copy = _model(config, environment, 10)
            restore_latest(run, config, copy, lambda *message: pytest.fail(repr(message)))
            final_manifest = json.loads((final_dir / "manifest.json").read_text(encoding="utf-8"))
            assert copy.log_ent_coef.item() == final_manifest["log_entropy_coefficient"]
            assert copy.replay_buffer.pos == final_manifest["replay"]["pos"]
            with np.load(final_dir / "replay.npz", allow_pickle=False) as arrays:
                for field in REPLAY_FIELDS:
                    np.testing.assert_array_equal(arrays[field], getattr(copy.replay_buffer, field))


def test_corrupt_latest_falls_back_and_creates_independent_attempt(tmp_path):
    config = freeze_config(algo="ppo", steps=768, seed=17, checkpoint_interval=256)
    events = []
    first = train_managed(
        tmp_path, config, attempt_id=1, resume=False, emit=events.append,
        stop_requested=lambda: events[-1]["step"] >= 512,
    )
    corrupt = tmp_path / first["checkpoint"]["path"] / "model.zip"
    corrupt.write_bytes(b"bad checkpoint bytes")
    backup = next(event for event in events if event["type"] == "checkpoint")["path"]
    resumed = _independent_worker(tmp_path, config, 2, True)
    assert resumed["events"][0]["type"] == "invalid_checkpoint"
    restored = next(event for event in resumed["events"] if event["type"] == "restored")
    assert restored["path"] == backup and restored["step"] == 256
    assert any(event["type"] == "warning" and event["step"] == 256 for event in resumed["events"])
    assert resumed["result"]["step"] == 768
    assert len(list(tmp_path.glob("checkpoints/*-000000000512"))) == 2
    assert corrupt.read_bytes() == b"bad checkpoint bytes"


def test_frozen_configuration_bounds_and_stop_before_sampling(tmp_path):
    with pytest.raises(ValueError, match="256"):
        freeze_config(algo="ppo", steps=500, seed=42)
    with pytest.raises(ValueError, match="CPU"):
        freeze_config(algo="sac", steps=256, seed=42, cpu_threads=5)
    with pytest.raises(ValueError, match="回放容量"):
        freeze_config(algo="sac", steps=256, seed=42, buffer_size=63)
    pair = freeze_pair()
    revisions = {"vehicle": {"id": "vehicle-1", "revision": 2, "sha256": pair["vehicle_sha256"]}}
    config = freeze_config(algo="sac", steps=256, seed=42, configuration_revisions=revisions, buffer_size=64)
    revisions["vehicle"]["revision"] = 9
    assert config["configuration_revisions"]["vehicle"]["revision"] == 2
    events = []
    result = train_managed(tmp_path, config, attempt_id=1, resume=False, emit=events.append, stop_requested=lambda: True)
    assert result["step"] == 0 and result["updates"] == 0
    assert result["checkpoint"]["replay_size"] == 0
    resumed = _independent_worker(tmp_path, config, 2, True)
    assert resumed["events"][0]["type"] == "restored" and resumed["events"][0]["step"] == 0
    assert resumed["result"]["step"] == 256


def test_frozen_resolved_collision_geometry_must_match(tmp_path):
    config = freeze_config(algo="ppo", steps=256, seed=42)
    geometry = config["resolved_physics"]
    assert geometry["collision_frame"] == "body_origin_flu"
    assert len(geometry["collision_boxes"]) == 5
    assert len(geometry["trim_thrust_n"]) == 4
    geometry["collision_boxes"][0]["size_m"][0] *= 2
    with pytest.raises(ValueError, match="冻结配置"):
        train_managed(tmp_path, config, attempt_id=1, resume=False, emit=lambda event: None, stop_requested=lambda: False)
    assert not list(tmp_path.iterdir())


def test_checkpoints_keep_last_publish_when_disk_write_fails(tmp_path, monkeypatch):
    from neuroflight.training import checkpoints

    config = freeze_config(algo="ppo", steps=512, seed=13, checkpoint_interval=256)
    events = []
    write_json = checkpoints.write_json

    def disk_fills_on_second_publish(path, manifest):
        if manifest["step"] == 512:
            raise OSError(errno.ENOSPC, "simulated full disk")
        write_json(path, manifest)

    monkeypatch.setattr(checkpoints, "write_json", disk_fills_on_second_publish)
    with pytest.raises(OSError, match="simulated full disk"):
        train_managed(tmp_path, config, attempt_id=1, resume=False, emit=events.append, stop_requested=lambda: False)
    published = [event["path"] for event in events if event["type"] == "checkpoint"]
    assert len(published) == 1 and published[0].endswith("000000000256")
    assert sorted((tmp_path / "checkpoints").iterdir()) == [tmp_path / published[0]]
    resumed = _independent_worker(tmp_path, config, 2, True)
    assert resumed["events"][0]["path"] == published[0] and resumed["result"]["step"] == 512
