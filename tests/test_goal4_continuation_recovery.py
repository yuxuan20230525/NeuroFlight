import json

import pytest

from neuroflight.training.checkpoints import _validate_manifest
from neuroflight.training.managed import train_managed
from neuroflight.training.managed_config import LEGACY_CONFIG_VERSION, freeze_config
from neuroflight.training.manager import _worker_event, continue_experiment
from neuroflight.training.registry import Registry


def test_interrupted_lineage_commit_reuses_published_legacy_source_baseline(tmp_path, monkeypatch):
    registry = Registry(tmp_path)
    source_id, child_id = "legacy-parent", "interrupted-child"
    config = freeze_config(algo="ppo", steps=256, seed=14, checkpoint_interval=256)
    config.pop("target_position_m")
    config["format_version"] = LEGACY_CONFIG_VERSION
    registry.create(source_id, config)
    source_dir = registry.run_path(source_id)
    source = train_managed(
        source_dir, config, attempt_id=1, resume=False, stop_requested=lambda: False,
        emit=lambda event: registry.event(source_id, 1, event),
    )
    registry.finish(source_id, 1, "completed", source["step"])
    source_manifest = source_dir / source["checkpoint"]["path"] / "manifest.json"
    historical = json.loads(source_manifest.read_text())
    historical.pop("target_position_m")
    source_manifest.write_text(json.dumps(historical))
    differently_encoded = json.loads(source_manifest.read_text())
    differently_encoded["config"]["scene"]["initial_position_m"][0] = 0
    assert differently_encoded["config"] == config
    with pytest.raises(ValueError, match="冻结配置"):
        _validate_manifest(source_manifest.parent, differently_encoded, config, False)

    plan = continue_experiment(registry, source_id, 256, dry_run=True)
    registry.create(child_id, config, continuation=plan)
    child_dir = registry.run_path(child_id)

    def run_child(attempt, run_config):
        continuation = {**registry.continuation(child_id), "source_dir": source_dir}
        return train_managed(
            child_dir, run_config, attempt_id=attempt, resume=attempt > 1, stop_requested=lambda: False,
            continuation=continuation, emit=lambda event: _worker_event(registry, child_id, attempt, event),
        )

    def interrupted(*args, **kwargs):
        raise RuntimeError("simulated interruption before SQLite commit")

    with monkeypatch.context() as patch:
        patch.setattr(registry, "finalize_continuation", interrupted)
        with pytest.raises(RuntimeError, match="before SQLite commit"):
            run_child(1, config)
    registry.finish(child_id, 1, "interrupted")
    assert registry.continuation(child_id)["source_step"] is None
    assert not registry.detail(child_id)["checkpoints"]
    baseline, = (child_dir / "checkpoints").iterdir()
    baseline_manifest = json.loads((baseline / "manifest.json").read_text())
    assert baseline_manifest["config"]["target_position_m"] == [0, 0, 1]
    assert baseline_manifest["continuation"]["source_checkpoint"] == source["checkpoint"]["path"]

    # Removing the source in this isolated test proves the committed child baseline is now sufficient.
    (source_manifest.parent / "model.zip").unlink()
    attempt, pending = registry.resume(child_id)
    final = run_child(attempt, pending)
    registry.finish(child_id, attempt, "completed", final["step"])
    detail = registry.detail(child_id)
    assert detail["continuation"]["source_step"] == 256
    assert detail["attempts"][-1]["restored_from"] == f"checkpoints/{baseline.name}"
    assert detail["status"] == "completed" and detail["step"] == detail["target_steps"] == 512
    assert len(detail["checkpoints"]) == 2
    assert final["updates"] > source["updates"]
