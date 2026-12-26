import json

import pytest

from neuroflight.training.managed import train_managed
from neuroflight.training.managed_config import LEGACY_CONFIG_VERSION, freeze_config, freeze_retarget_config
from neuroflight.training.manager import _worker_event
from neuroflight.training.registry import Registry


def test_interrupted_retarget_reuses_its_zero_step_checkpoint(tmp_path, monkeypatch):
    registry = Registry(tmp_path)
    source_id, child_id = "legacy-parent", "retarget-child"
    source_config = freeze_config(algo="ppo", steps=256, seed=21, checkpoint_interval=256)
    source_config.pop("target_position_m")
    source_config["format_version"] = LEGACY_CONFIG_VERSION
    registry.create(source_id, source_config)
    source_dir = registry.run_path(source_id)
    source = train_managed(
        source_dir, source_config, attempt_id=1, resume=False, stop_requested=lambda: False,
        emit=lambda event: registry.event(source_id, 1, event),
    )
    registry.finish(source_id, 1, "completed", source["step"])
    assert registry.detail(source_id)["target_position_m"] == [0, 0, 1]

    config = freeze_retarget_config(source_config, steps=256, target_position_m=[0, 0, 1.4])
    registry.create(child_id, config, retarget={
        "source_run_id": source_id, "source_target_position_m": [0, 0, 1],
        "target_position_m": [0, 0, 1.4], "estimated_checkpoint": source["checkpoint"]["path"],
        "estimated_step": source["step"],
    })
    child_dir = registry.run_path(child_id)

    def run_child(attempt, child_config):
        pending = {**registry.retarget(child_id), "source_dir": source_dir,
                   "source_config": registry.run_config(source_id)}
        return train_managed(
            child_dir, child_config, attempt_id=attempt, resume=attempt > 1, stop_requested=lambda: False,
            retarget=pending, emit=lambda event: _worker_event(registry, child_id, attempt, event),
        )

    def interrupted(*args, **kwargs):
        raise RuntimeError("simulated interruption before lineage commit")

    with monkeypatch.context() as patch:
        patch.setattr(registry, "finalize_retarget", interrupted)
        with pytest.raises(RuntimeError, match="before lineage commit"):
            run_child(1, config)
    registry.finish(child_id, 1, "interrupted")
    pending = registry.detail(child_id)
    assert pending["step"] == 0 and pending["target_steps"] == 256
    assert pending["retarget"]["source_step"] is None and not pending["checkpoints"]
    baseline, = (child_dir / "checkpoints").iterdir()
    assert json.loads((baseline / "manifest.json").read_text())["step"] == 0

    # The child's saved baseline must remain sufficient if the source checkpoint disappears.
    (source_dir / source["checkpoint"]["path"] / "model.zip").unlink()
    attempt, pending_config = registry.resume(child_id)
    final = run_child(attempt, pending_config)
    registry.finish(child_id, attempt, "completed", final["step"])
    detail = registry.detail(child_id)
    assert detail["retarget"]["source_step"] == 256
    assert detail["retarget"]["source_checkpoint"] == source["checkpoint"]["path"]
    assert detail["attempts"][-1]["restored_from"] == f"checkpoints/{baseline.name}"
    assert detail["attempts"][-1]["start_step"] == 0
    assert [metric["step"] for metric in detail["metrics"]] == [0, 256]
    assert detail["step"] == detail["target_steps"] == 256
    assert detail["target_position_m"] == [0, 0, 1.4]
    origin = json.loads((child_dir / "retarget.json").read_text())
    assert origin["source_run_id"] == source_id and origin["source_target_position_m"] == [0, 0, 1]
