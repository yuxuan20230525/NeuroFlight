"""Registry v6 administration, migration and run data boundaries."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from hashlib import sha256
import os
import sqlite3

from fastapi.testclient import TestClient
import pytest

from neuroflight.training import registry as store
from neuroflight.training import registry_schema
from neuroflight.training.managed_config import freeze_config
from neuroflight.workbench.server import create_app


def register(registry, run_id, *, complete=True, **lineage):
    config = freeze_config(algo="ppo", steps=256, seed=1, checkpoint_interval=256)
    registry.create(run_id, config, **lineage)
    run_dir = registry.run_path(run_id)
    run_dir.mkdir(parents=True)
    (run_dir / "configuration.json").write_text(store.encode(config))
    (run_dir / "worker.log").write_text(run_id)
    if complete:
        registry.finish(run_id, 1, "completed", 256)
    return config


def test_first_launch_initializes_registry_once(tmp_path, monkeypatch):
    # Different home panels and the desktop monitor open independent connections.
    started = Barrier(8, timeout=10)
    calls = []
    install = registry_schema._install

    def counted_install(db, schema):
        calls.append(True)
        install(db, schema)

    def open_registry(_):
        started.wait()
        registry = store.Registry(tmp_path)
        with registry.connect() as connection:
            return (connection.execute("PRAGMA user_version").fetchone()[0],
                    connection.execute("PRAGMA journal_mode").fetchone()[0])

    monkeypatch.setattr(registry_schema, "_install", counted_install)
    with ThreadPoolExecutor(max_workers=started.parties) as pool:
        result = list(pool.map(open_registry, range(started.parties)))
    assert result == [(registry_schema.SCHEMA_VERSION, "wal")] * started.parties
    assert calls == [True]
    assert not list(tmp_path.glob("*.backup.sqlite3"))


def test_v5_online_backup_and_additive_migration(tmp_path, monkeypatch):
    slot_calls = []

    @contextmanager
    def isolated_test_slot():
        slot_calls.append("acquired")
        yield

    monkeypatch.setattr(registry_schema, "training_slot", isolated_test_slot)
    path = tmp_path / "experiments.sqlite3"
    config = freeze_config(algo="ppo", steps=256, seed=1)
    with sqlite3.connect(path) as legacy:
        legacy.execute("PRAGMA journal_mode=WAL")
        legacy.executescript(store.SCHEMA + "PRAGMA user_version=5")
        legacy.execute("""INSERT INTO runs(id,config,status,attempt_id,created_at,updated_at)
                       VALUES('record',?,'completed',1,0,0)""", (store.encode(config),))
        before = legacy.execute("PRAGMA table_info(attempts)").fetchall()
    registry = store.Registry(tmp_path)
    assert registry.run_config("record") == config
    backups = list(tmp_path.glob("experiments.v5-*.backup.sqlite3"))
    assert len(backups) == 1
    with sqlite3.connect(backups[0]) as saved:
        assert saved.execute("PRAGMA user_version").fetchone() == (5,)
        assert saved.execute("SELECT config FROM runs").fetchone() == (store.encode(config),)
    with sqlite3.connect(path) as migrated:
        assert migrated.execute("PRAGMA user_version").fetchone() == (6,)
        assert migrated.execute("PRAGMA table_info(attempts)").fetchall() == before
        assert migrated.execute("PRAGMA foreign_key_check").fetchall() == []
    store.Registry(tmp_path)
    assert len(list(tmp_path.glob("*.backup.sqlite3"))) == 1
    assert slot_calls == ["acquired"]


def test_workbench_editing_filters_metadata_and_trash(tmp_path):
    registry = store.Registry(tmp_path)
    register(registry, "test-run", complete=False)
    configuration_before = registry.configuration_snapshot("test-run")
    assert configuration_before["creation_metadata"] is None
    config_path = registry.run_path("test-run") / "configuration.json"
    digest_before = sha256(config_path.read_bytes()).hexdigest()
    with TestClient(create_app(data_dir=tmp_path)) as client:
        base = "/api/training"
        run = f"{base}/runs/test-run"
        category = client.post(f"{base}/categories", json={"name": "研究"}).json()["id"]
        group = client.post(f"{base}/groups", json={"name": "对照"}).json()["id"]
        response = client.patch(run, json={"display_name": "位置测试", "category_id": category, "group_id": group})
        assert response.status_code == 200
        assert response.json()["status"] == "starting"
        assert response.json()["display_name"] == "位置测试"
        assert response.json()["run_dir"] == str(registry.run_path("test-run"))
        assert client.get(f"{base}/runs", params={"q": "位置", "algo": "ppo", "group_id": group}).json()["runs"][0]["id"] == "test-run"
        assert client.get(f"{base}/runs", params={"q": "无关"}).json() == {"runs": [], "active": "test-run"}
        assert client.get(f"{run}/configuration").json() == configuration_before
        assert client.delete(f"{base}/categories/{category}").status_code == 409
        assert client.post(f"{run}/trash", json={}).status_code == 409
        registry.finish("test-run", 1, "completed", 256)
        assert client.post(f"{run}/trash", json={}).json()["deleted_at"]
        assert client.get(f"{base}/runs").json()["runs"] == []
        assert client.get(f"{base}/runs?trash=true").json()["runs"][0]["id"] == "test-run"
        assert client.post(f"{run}/actions/resume", json={}).status_code == 409
        assert client.post(f"{run}/purge", json={"confirmation": "a different run"}).status_code == 422
        assert client.patch(run, json={"display_name": "blocked"}, headers={"Origin": "https://example.org"}).status_code == 403
        assert client.post(f"{run}/restore", json={}).json()["deleted_at"] is None
        assert client.patch(run, json={"category_id": None}).status_code == 200
        assert client.delete(f"{base}/categories/{category}").status_code == 200
    assert registry.configuration_snapshot("test-run") == configuration_before
    assert sha256(config_path.read_bytes()).hexdigest() == digest_before


def test_workbench_freezes_unified_course_and_creation_metadata(tmp_path, monkeypatch):
    from neuroflight.training import manager

    registry = store.Registry(tmp_path)
    category = registry.save_collection("categories", "训练分类")["id"]
    group = registry.save_collection("groups", "训练系列")["id"]

    @contextmanager
    def test_slot():
        yield -1

    monkeypatch.setattr(manager, "training_slot", test_slot)
    monkeypatch.setattr(manager, "_spawn", lambda *_args: None)
    with TestClient(create_app(data_dir=tmp_path)) as client:
        base = "/api/training"
        defaults = client.get(f"{base}/goal-task/defaults?version=v2").json()
        assert defaults["yaw_weight"] == 0.02
        assert [row["max_speed_m_s"] for row in defaults["speed_curriculum"]["stages"]] == [0.02, 0.06, 0.35]
        assert defaults["curriculum"] == {
            "initial_stage": "A", "max_stage": "C", "window_episodes": 100, "success_threshold": 0.9,
        }
        options = {"algo": "ppo", "steps": 256, "seed": 42, "checkpoint_interval": 256}
        obsolete = client.post(f"{base}/runs", json={**options, "goal_task_v2": {
            "yaw_curriculum": {"stage_b_step": 256, "stage_c_step": 512},
        }})
        assert obsolete.status_code == 422 and "curriculum" in obsolete.json()["detail"]
        assert registry.list()["runs"] == []

        defaults["curriculum"].update(window_episodes=5, success_threshold=0.8)
        response = client.post(f"{base}/runs", json={**options, "goal_task_v2": defaults, "metadata": {
            "display_name": "新实验", "category_id": category, "group_id": group,
        }})
        assert response.status_code == 201, response.json()
        run = f"{base}/runs/{response.json()['id']}"
        frozen = client.get(f"{run}/configuration").json()
        assert frozen["configuration"]["goal_task_v2"]["curriculum"]["window_episodes"] == 5
        assert frozen["configuration"]["goal_task_v2"]["curriculum"]["success_threshold"] == 0.8
        assert frozen["creation_metadata"] == {
            "display_name": "新实验", "category_id": category, "category_name": "训练分类",
            "group_id": group, "group_name": "训练系列",
        }
        assert client.patch(run, json={"display_name": "重新命名", "category_id": None}).status_code == 200
        registry.save_collection("groups", "新系列", group)
        assert client.get(run).json()["group_name"] == "新系列"
        assert client.get(f"{run}/configuration").json() == frozen


@pytest.mark.parametrize("kind", ["continuation", "retarget"])
def test_child_creation_metadata_survives_baseline_and_resume(tmp_path, monkeypatch, kind):
    from neuroflight.training import manager

    registry = store.Registry(tmp_path)
    source = register(registry, "legacy-source", metadata={"display_name": "历史名称"})
    original = registry.configuration_snapshot("legacy-source")
    assert original["creation_metadata"] is None
    path = "checkpoints/00000001-000000000256"
    source_checkpoint = registry.run_path("legacy-source") / path
    source_checkpoint.mkdir(parents=True)
    for name in ("model.zip", "manifest.json"):
        (source_checkpoint / name).touch()
    registry.event("legacy-source", 1, {"type": "checkpoint", "path": path, "step": 256, "bytes": 0})

    @contextmanager
    def test_slot():
        yield -1

    monkeypatch.setattr(manager, "training_slot", test_slot)
    monkeypatch.setattr(manager, "_spawn", lambda *_args: None)
    if kind == "continuation":
        detail = manager.continue_experiment(registry, "legacy-source", 256)
        origin = {"additional_steps": 256}
        config, step = {**source, "steps": 512}, 256
    else:
        detail = manager.retarget_experiment(registry, "legacy-source", steps=256, target_position_m=[0, 0, 1.4])
        origin = {"source_target_position_m": [0, 0, 1], "target_position_m": [0, 0, 1.4]}
        config, step = registry.run_config(detail["id"]), 0
    child = detail["id"]
    snapshot = registry.configuration_snapshot(child)["creation_metadata"]
    assert snapshot == dict.fromkeys(store.CREATION_METADATA_FIELDS)
    manager._worker_event(registry, child, 1, {
        "type": f"{kind}_ready", "config": config, "warning": None,
        "origin": {**origin, "source_run_id": "legacy-source", "source_checkpoint": path, "source_step": 256},
        "checkpoint": {"path": f"checkpoints/00000001-{step:012d}", "attempt_id": 1, "step": step, "bytes": 0},
    })
    registry.finish(child, 1, "paused", step)
    assert registry.resume(child)[0] == 2
    assert registry.configuration_snapshot(child)["creation_metadata"] == snapshot
    assert registry.configuration_snapshot("legacy-source") == original


@pytest.mark.parametrize("kind,lineage", [
    ("continuation", {"additional_steps": 256, "source_checkpoint": "checkpoints/one", "source_step": 256}),
    ("retarget", {"source_target_position_m": [0, 0, 1], "target_position_m": [0, 0, 1.2],
                  "estimated_checkpoint": "checkpoints/one", "estimated_step": 256}),
    ("fork", {"source_checkpoint_id": "one", "source_step": 256}),
])
def test_purge_blocks_any_linked_child_even_in_trash(tmp_path, kind, lineage):
    registry = store.Registry(tmp_path)
    register(registry, "parent")
    register(registry, "child", **{kind: {"source_run_id": "parent", **lineage}})
    registry.trash("child")
    assert registry.trash("parent")["child_count"] == 1
    with pytest.raises(store.ExperimentConflict, match="子实验"):
        registry.purge("parent", "parent")
    assert registry.run_path("parent").is_dir()
    assert registry.purge("child", "child")["purged"]
    assert registry.purge("parent", "parent")["purged"]
    assert registry.list(trash=True)["runs"] == []


def test_purge_rejects_foreign_files_and_recovers_after_isolation(tmp_path, monkeypatch):
    registry = store.Registry(tmp_path)
    register(registry, "deleted")
    register(registry, "keep")
    registry.trash("deleted")
    foreign = registry.run_path("keep") / "worker.log"
    candidate = registry.run_path("deleted") / "alien"
    candidate.symlink_to(foreign)
    with pytest.raises(ValueError, match="链接"):
        registry.purge("deleted", "deleted")
    candidate.unlink()
    os.link(foreign, candidate)
    with pytest.raises(ValueError, match="共享"):
        registry.purge("deleted", "deleted")
    candidate.unlink()
    original_erase = store.erase_isolated_run

    def disk_failure(*args):
        raise OSError("simulated failure after isolate")

    monkeypatch.setattr(store, "erase_isolated_run", disk_failure)
    with pytest.raises(RuntimeError, match="重试"):
        registry.purge("deleted", "deleted")
    assert registry.detail("deleted")["purge_pending"]
    assert not registry.run_path("deleted").exists()
    with pytest.raises(store.ExperimentConflict, match="永久清理"):
        registry.restore_trashed("deleted")
    monkeypatch.setattr(store, "erase_isolated_run", original_erase)
    assert store.Registry(tmp_path).purge("deleted", "deleted")["purged"]
    assert foreign.read_text() == "keep"


def test_worker_lease_survives_terminal_database_state(tmp_path, monkeypatch):
    registry = store.Registry(tmp_path)
    register(registry, "worker", complete=False)
    monkeypatch.setattr(store, "process_identity", lambda _pid: "alive")
    registry.record_process("worker", 1, 10001)
    registry.finish("worker", 1, "completed", 256)
    with pytest.raises(store.ExperimentConflict, match="进程退出"):
        registry.trash("worker")
    monkeypatch.setattr(store, "process_identity", lambda _pid: None)
    assert registry.trash("worker")["deleted_at"]


def test_v2_episode_records_keep_open_and_completed_samples(tmp_path):
    registry = store.Registry(tmp_path)
    config = freeze_config(algo="ppo", steps=256, seed=1)
    config["goal_task_v2"] = {"max_episode_steps": 8}
    registry.create("run", config)
    sample = {"episode_index": 0, "start_step": 0, "target_yaw_rad": 0.2, "initial_speed_m_s": 0.1}
    next_sample = {"episode_index": 1, "start_step": 8, "target_yaw_rad": 0.3}
    registry.event("run", 1, {"type": "episode_open", "sample": sample})
    registry.event("run", 1, {"type": "progress", "step": 8, "current_episode": next_sample, "episodes": [{
        "episode_index": 0, "episode_sample": sample, "step": 8, "length": 8, "return": 7.99,
        "task_success": True, "position_precision_success": True, "yaw_precision_success": False,
    }]})
    page = registry.episodes("run", limit=1)
    assert page["episodes"][0]["episode_index"] == 1
    assert page["episodes"][0]["completed"] is False
    older = registry.episodes("run", cursor=page["next_cursor"], limit=1)["episodes"][0]
    assert older["completed"] and older["initial_speed_m_s"] == 0.1 and older["metrics"]["return"] == 7.99
    detail = registry.detail("run")
    assert detail["task_success_rate"] == 100 and detail["yaw_success_rate"] == 0
    assert detail["current_episode"]["episode_index"] == 1


def test_fork_api_keeps_verified_lineage_and_immutable_source(tmp_path, monkeypatch):
    from neuroflight.training import checkpoints, manager

    registry = store.Registry(tmp_path)
    source = register(registry, "source")
    category = registry.save_collection("categories", "轮廓")["id"]
    group = registry.save_collection("groups", "对照组")["id"]
    registry.edit_metadata("source", {"category_id": category, "group_id": group})
    source_bytes = (registry.run_path("source") / "configuration.json").read_bytes()
    parent_manifest = {
        "checkpoint_id": "00000001-000000000256", "step": 256,
        "configuration_sha256": registry.configuration_snapshot("source")["sha256"],
        "model_sha256": "a" * 64, "curriculum_state": None,
    }

    def verify(directory, frozen, checkpoint_id):
        assert directory == registry.run_path("source") and frozen == source
        assert checkpoint_id == parent_manifest["checkpoint_id"]
        return parent_manifest

    @contextmanager
    def unused_process_slot():
        yield -1

    monkeypatch.setattr(checkpoints, "verify_fork_checkpoint", verify)
    monkeypatch.setattr(manager, "training_slot", unused_process_slot)
    monkeypatch.setattr(manager, "_spawn", lambda *_args: None)
    with TestClient(create_app(data_dir=tmp_path)) as client:
        created = client.post("/api/training/runs/source/fork", json={
            "checkpoint_id": parent_manifest["checkpoint_id"], "steps": 512, "seed": 4,
            "changes": {"hyperparameters": {"learning_rate": 0.0002}}, "metadata": {"display_name": "对照"},
        })
        assert created.status_code == 201, created.json()
        detail = created.json()
        lineage = detail["fork"]
        assert detail["id"] != "source" and detail["step"] == 0
        assert detail["category_id"] == category and detail["group_id"] == group and detail["display_name"] == "对照"
        assert lineage["source_checkpoint_id"] == parent_manifest["checkpoint_id"]
        assert lineage["source_configuration_sha256"] == parent_manifest["configuration_sha256"]
        assert lineage["source_model_sha256"] == parent_manifest["model_sha256"] and lineage["ready"] is False
        config = registry.run_config(detail["id"])
        assert config["hyperparameters"]["learning_rate"] == 0.0002
        manager._worker_event(registry, detail["id"], 1, {
            "type": "fork_ready", "config": config, "origin": lineage, "warning": None,
            "checkpoint": {"path": "checkpoints/00000001-000000000000", "attempt_id": 1, "step": 0, "bytes": 100},
        })
        assert client.get(f"/api/training/runs/{detail['id']}").json()["fork"]["ready"] is True
        assert client.get("/api/training/runs/source").json()["child_count"] == 1
        cross_contract = {
            "checkpoint_id": parent_manifest["checkpoint_id"], "steps": 256,
            "changes": {"goal_task_v2": {
                "yaw_weight": .05, "yaw_curriculum": {"stage_b_step": 32, "stage_c_step": 128},
                "speed_curriculum": {"stage_b_step": 32, "stage_c_step": 128},
            }},
        }
        incompatible = client.post("/api/training/runs/source/fork", json={
            **cross_contract, "weight_initialization": "weights",
        })
        assert incompatible.status_code == 422
        initialized = client.post("/api/training/runs/source/fork", json=cross_contract)
        assert initialized.status_code == 201, initialized.json()
        assert initialized.json()["fork"]["weight_initialization"] == "fresh"
        assert initialized.json()["goal_task_v2"]["curriculum"]["initial_stage"] == "A"
        assert "yaw_curriculum" not in initialized.json()["goal_task_v2"]
    assert (registry.run_path("source") / "configuration.json").read_bytes() == source_bytes
    assert registry.run_config("source") == source


def test_fork_curriculum_inheritance_requires_one_stage(tmp_path, monkeypatch):
    from neuroflight.training import checkpoints, manager

    registry = store.Registry(tmp_path)
    source = freeze_config(algo="ppo", seed=1, steps=256, checkpoint_interval=256, goal_task_v2={
        "yaw_weight": 0.12, "yaw_curriculum": {"stage_b_step": 16, "stage_c_step": 128},
        "speed_curriculum": {"stage_b_step": 16, "stage_c_step": 128},
    })
    registry.create("source", source)
    registry.finish("source", 1, "completed", 256)
    source_hash = registry.configuration_snapshot("source")["sha256"]
    manifest = {
        "checkpoint_id": "00000001-000000000256", "step": 256, "model_sha256": "a" * 64,
        "configuration_sha256": source_hash, "curriculum_state": {"stage": 1, "yaw_stage": "B", "speed_stage": "B"},
    }

    @contextmanager
    def test_slot():
        yield -1

    monkeypatch.setattr(manager, "training_slot", test_slot)
    monkeypatch.setattr(manager, "_spawn", lambda *_args: None)
    monkeypatch.setattr(checkpoints, "verify_fork_checkpoint", lambda *_args: manifest)
    request = {"checkpoint_id": manifest["checkpoint_id"], "steps": 256, "seed": 1,
               "changes": {"goal_task_v2": {"curriculum": {"window_episodes": 4}}}}
    a = manager.fork_experiment(registry, "source", **request)["goal_task_v2"]
    assert a["yaw_weight"] == 0.12 and a["curriculum"]["initial_stage"] == "A"
    assert a["curriculum"]["window_episodes"] == 4
    with pytest.raises(ValueError, match="阶段不一致"):
        manager.fork_experiment(registry, "source", **request, inherit_curriculum_stage=True)
    manifest["curriculum_state"]["stage"] = 2
    b = manager.fork_experiment(registry, "source", **request, inherit_curriculum_stage=True)["goal_task_v2"]
    assert b["curriculum"]["initial_stage"] == "B"
    assert registry.configuration_snapshot("source")["sha256"] == source_hash
    assert registry.run_config("source") == source


def test_fork_api_accepts_explicit_curriculum_stage_without_inheriting(tmp_path, monkeypatch):
    from neuroflight.training import checkpoints, manager

    registry = store.Registry(tmp_path)
    source = freeze_config(algo="ppo", seed=42, steps=256, checkpoint_interval=256, goal_task_v2={"scoring": {}})
    registry.create("source", source)
    registry.finish("source", 1, "completed", 256)
    source_hash = registry.configuration_snapshot("source")["sha256"]
    manifest = {
        "checkpoint_id": "00000001-000000000256", "step": 256, "model_sha256": "a" * 64,
        "configuration_sha256": source_hash, "curriculum_state": {"course_stage": "A"},
    }

    @contextmanager
    def test_slot():
        yield -1

    monkeypatch.setattr(manager, "training_slot", test_slot)
    monkeypatch.setattr(manager, "_spawn", lambda *_args: None)
    monkeypatch.setattr(checkpoints, "verify_fork_checkpoint", lambda *_args: manifest)
    request = {"checkpoint_id": manifest["checkpoint_id"], "steps": 512, "seed": 42, "weight_initialization": "weights"}
    changes = {"goal_task_v2": {"curriculum": {"initial_stage": "B"}}}
    with TestClient(create_app(data_dir=tmp_path)) as client:
        endpoint = "/api/training/runs/source/fork"
        response = client.post(endpoint, json={**request, "changes": changes})
        assert response.status_code == 201, response.json()
        child = response.json()
        assert child["goal_task_v2"]["curriculum"] == {**source["goal_task_v2"]["curriculum"], "initial_stage": "B"}
        lineage = child["fork"]
        assert lineage["changes"] == changes and not lineage["inherit_curriculum_stage"]
        assert lineage["weight_initialization"] == "weights" and lineage["source_checkpoint_id"] == manifest["checkpoint_id"]
        assert set(lineage["configuration_diff"]) == {"goal_task_v2", "steps"}

        conflicting = client.post(endpoint, json={**request, "changes": changes, "inherit_curriculum_stage": True})
        assert conflicting.status_code == 422
        assert "指定的初始课程阶段与继承的检查点阶段不一致" in conflicting.json()["detail"]

        manifest["curriculum_state"]["course_stage"] = "B"
        matching = client.post(endpoint, json={**request, "changes": changes, "inherit_curriculum_stage": True})
        assert matching.status_code == 201, matching.json()
        invalid = client.post(endpoint, json={**request, "changes": {"goal_task_v2": {"curriculum": {"initial_stage": "D"}}}})
        assert invalid.status_code == 422
    assert registry.configuration_snapshot("source")["sha256"] == source_hash


def test_legacy_episode_cursor_can_span_large_rollouts(tmp_path):
    registry = store.Registry(tmp_path)
    register(registry, "legacy", complete=False)
    registry.event("legacy", 1, {
        "type": "progress", "step": 2, "episodes": [{"step": 2, "length": 1}, {"step": 1, "length": 1}],
    })
    registry.event("legacy", 1, {
        "type": "progress", "step": 1200, "episodes": [{"step": step, "length": 1} for step in range(3, 1201)],
    })
    page = registry.episodes("legacy", limit=100)
    assert [episode["step"] for episode in page["episodes"]] == list(range(1200, 1100, -1))
    while page["next_cursor"] is not None:
        page = registry.episodes("legacy", cursor=page["next_cursor"], limit=100)
    assert len(page["episodes"]) == 100 and {episode["step"] for episode in page["episodes"]} == set(range(1, 101))
