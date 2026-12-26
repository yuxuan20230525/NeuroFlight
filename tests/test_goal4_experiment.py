from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import torch

from neuroflight.configuration import builtin_scene, builtin_vehicle, save_revision
from neuroflight.training.manager import control_experiment, experiment_registry
from neuroflight.training.registry import ACTIVE, process_identity
from neuroflight.training.slots import TrainingBusy, training_slot


def wait_for(check, timeout=25):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if result := check():
            return result
        sleep(0.05)
    raise AssertionError(f"等待验收条件超时：{check}")


def cli(root, *args, command="experiment"):
    return subprocess.run(
        [sys.executable, "-m", "neuroflight", command, *args, "--data-dir", str(root)],
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"}, capture_output=True, text=True, timeout=20,
    )


def request(url, path, params=None):
    headers = {"Content-Type": "application/json"}
    data = json.dumps(params).encode() if params is not None else None
    try:
        with urlopen(Request(url + path, data=data, headers=headers), timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


@contextmanager
def service(root):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "neuroflight.workbench.server:create_app", "--factory",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "error"],
        env={**os.environ, "NEUROFLIGHT_DATA_DIR": str(root), "OPENBLAS_NUM_THREADS": "1"},
    )

    def ready():
        assert server.poll() is None
        try:
            return request(url, "/api/training/runs")[0] == 200
        except (URLError, TimeoutError):
            return False

    try:
        wait_for(ready)
        yield url
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)


def running_row(registry, run_id):
    with registry.connect() as db:
        return db.execute("SELECT pid,process_identity FROM runs WHERE id=?", (run_id,)).fetchone()


def lifecycle(registry, run_id, test):
    result = registry.detail(run_id)
    assert result["status"] != "failed", result
    return result if test(result) else None


def wait_status(registry, run_id, state):
    return wait_for(lambda: lifecycle(registry, run_id, lambda details: details["status"] == state))


def slot_available():
    try:
        with training_slot():
            return True
    except TrainingBusy:
        return False


def cleanup(registry):
    active = registry.list()["active"]
    if active:
        pid, identity = running_row(registry, active)
        control_experiment(registry, active, "stop")
        try:
            wait_for(lambda: not registry.list()["active"], timeout=12)
        except AssertionError:
            if pid is not None and process_identity(pid) == identity:
                os.kill(pid, signal.SIGKILL)
            wait_for(lambda: not registry.list()["active"])


def test_http_train_survives_server_restart_and_recovers_after_corruption(tmp_path):
    registry = experiment_registry(tmp_path)
    vehicle = save_revision(tmp_path, "vehicle", builtin_vehicle())
    scene = save_revision(tmp_path, "scene", builtin_scene())
    try:
        with service(tmp_path) as url:
            denied, invalid = request(url, "/api/training/runs", {"algo": "sac", "steps": 512, "buffer_size": 1_000_001})
            assert denied == 422 and "1000000" in invalid["detail"]
            params = {"algo": "ppo", "steps": 100352, "checkpoint_interval": 256, "seed": 91}
            params.update({kind: {key: spec[key] for key in ("id", "revision")}
                           for kind, spec in (("vehicle", vehicle), ("scene", scene))})
            status, started = request(url, "/api/training/runs", params)
            assert status == 201, started
            run_id = started["id"]
            endpoint = f"/api/training/runs/{run_id}"
            assert request(url, "/api/training/runs", params)[0] == 409
            competing = cli(tmp_path / "other-root", "--steps", "256", command="train")
            assert competing.returncode == 1 and "已有训练任务" in competing.stderr
            live = wait_for(lambda: lifecycle(registry, run_id, lambda info: len(info["checkpoints"]) >= 2
                                              and info["rss_bytes"] is not None))
            pid, identity = running_row(registry, run_id)
            assert len(os.sched_getaffinity(pid)) == min(2, len(os.sched_getaffinity(0)))
            assert live["cpu_percent"] > 0 and live["peak_rss_bytes"] >= live["rss_bytes"] > 0
            assert live["resources"] and live["metrics"][-1]["updates"] > 0

        assert process_identity(pid) == identity
        wait_for(lambda: lifecycle(registry, run_id, lambda info: info["step"] > live["step"]))
        with service(tmp_path) as url:
            assert request(url, endpoint)[1]["status"] == "running"
            assert request(url, endpoint + "/actions/pause", {})[0] == 200
            paused = wait_status(registry, run_id, "paused")
        wait_for(slot_available)
        assert process_identity(pid) is None
        assert paused["checkpoints"][0]["step"] == paused["step"]
        corrupt, previous = paused["checkpoints"][:2]
        run_path = registry.run_path(run_id)
        (run_path / corrupt["path"] / "model.zip").write_bytes(b"damaged checkpoint")
        staged = run_path / "checkpoints/.checkpoint-incomplete"
        staged.mkdir()
        (staged / "model.zip").write_bytes(b"uncommitted data")
        # Emulate a worker exit after file publication and before indexing the valid backup.
        with registry.connect() as db:
            db.execute("DELETE FROM checkpoints WHERE run_id=? AND path=?", (run_id, previous["path"]))

        config = json.loads((run_path / "configuration.json").read_text())
        changed = {**vehicle["config"], "name": "另一个版本"}
        save_revision(tmp_path, "vehicle", changed, vehicle["id"])
        assert config["configuration_revisions"]["vehicle"]["sha256"] == vehicle["sha256"]
        assert config["resolved_physics"]["collision_boxes"]
        resumed = cli(tmp_path, "resume", run_id)
        assert resumed.returncode == 0, resumed.stderr
        restored = wait_for(lambda: lifecycle(registry, run_id, lambda info: info["warning"] is not None))
        assert restored["attempts"][-1]["restored_from"] == previous["path"]
        assert restored["attempts"][-1]["start_step"] == previous["step"]
        assert any(item["path"] == previous["path"] for item in restored["checkpoints"])
        assert restored["invalid_checkpoints"][0]["path"] == corrupt["path"]
        assert str(previous["step"]) in restored["warning"]
        assert json.loads((run_path / "configuration.json").read_text()) == config
        with sqlite3.connect(registry.path) as db:
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert cli(tmp_path, "stop", run_id).returncode == 0
        stopped = wait_status(registry, run_id, "stopped")
        wait_for(slot_available)
        assert cli(tmp_path, "resume", run_id).returncode == 0
        resumed_again = wait_for(lambda: lifecycle(registry, run_id, lambda info: info["attempts"][-1]["restored_from"]))
        assert resumed_again["attempts"][-1]["start_step"] == stopped["checkpoints"][0]["step"]
        control_experiment(registry, run_id, "stop")
        wait_status(registry, run_id, "stopped")
        wait_for(slot_available)
    finally:
        cleanup(registry)


def test_sac_recovers_from_killed_worker_and_finishes_headless(tmp_path):
    registry = experiment_registry(tmp_path)
    try:
        result = cli(tmp_path, "start", "--algo", "sac", "--steps", "1536", "--buffer-size", "64",
                     "--checkpoint-interval", "256")
        assert result.returncode == 0, result.stderr
        run_id = json.loads(result.stdout)["id"]
        progress = wait_for(lambda: lifecycle(registry, run_id, lambda info: info["checkpoints"] and info["rss_bytes"]))
        assert progress["cpu_threads"] == 1 and progress["buffer_size"] == 64
        pid, identity = running_row(registry, run_id)
        assert len(os.sched_getaffinity(pid)) == 1
        assert process_identity(pid) == identity
        os.kill(pid, signal.SIGKILL)
        interrupted = wait_status(registry, run_id, "interrupted")
        assert interrupted["checkpoints"]
        wait_for(slot_available)

        restored = cli(tmp_path, "resume", run_id)
        assert restored.returncode == 0, restored.stderr
        final = wait_status(registry, run_id, "completed")
        assert final["step"] == final["target_steps"] == 1536
        assert final["attempts"][-1]["start_step"] >= interrupted["checkpoints"][0]["step"]
        assert final["metrics"][-1]["updates"] > 0
        checkpoint = registry.run_path(run_id) / final["checkpoints"][0]["path"]
        manifest = json.loads((checkpoint / "manifest.json").read_text())
        assert manifest["replay"] == {"capacity": 64, "full": True, "pos": 0, "rows": 64}
        assert (checkpoint / "replay.npz").is_file() and manifest["log_entropy_coefficient"] != 0
        wait_for(slot_available)
    finally:
        cleanup(registry)


def test_http_and_managed_cli_share_the_single_slot_when_started_together(tmp_path):
    registry = experiment_registry(tmp_path)
    try:
        with service(tmp_path) as url, ThreadPoolExecutor(max_workers=1) as executor:
            cli_result = executor.submit(cli, tmp_path, "start", "--algo", "ppo", "--steps", "100352")
            status, response = request(url, "/api/training/runs", {"algo": "ppo", "steps": 100352})
            child = cli_result.result(timeout=20)
            if status == 201:
                assert child.returncode == 1 and "已有训练任务" in child.stderr
                run_id = response["id"]
            else:
                assert status == 409 and child.returncode == 0, (response, child.stderr)
                run_id = json.loads(child.stdout)["id"]
            assert len(registry.list()["runs"]) == 1
            control_experiment(registry, run_id, "stop")
            wait_status(registry, run_id, "stopped")
            wait_for(slot_available)
    finally:
        cleanup(registry)


def completed_cli_run(registry, *options):
    started = cli(registry.root, "start", *options)
    assert started.returncode == 0, started.stderr
    run_id = json.loads(started.stdout)["id"]
    result = wait_status(registry, run_id, "completed")
    wait_for(slot_available)
    return result


def frozen_files(run_dir):
    return {item.relative_to(run_dir): sha256(item.read_bytes()).hexdigest()
            for item in run_dir.rglob("*") if item.is_file()}


def checkpoint_files(registry, run_id, checkpoint):
    directory = registry.run_path(run_id) / checkpoint["path"]
    return directory, json.loads((directory / "manifest.json").read_text())


def model_entry(directory, name):
    with ZipFile(directory / "model.zip") as archive, archive.open(name) as file:
        return torch.load(file, map_location="cpu", weights_only=True)


def update_counter(state):
    return max(int(entry["step"]) for entry in state["state"].values())


def test_custom_target_and_continue_ppo_with_source_fallback(tmp_path):
    registry = experiment_registry(tmp_path)
    try:
        with service(tmp_path) as url:
            invalid_targets = ([float("nan"), 0, 1.4], float("inf"), [0, 1], [False, 0, 1],
                               [3.01, 0, 1.4], [0, 0, 0], [0, 0, 3.01], [0, 0, "1.4"])
            for target in invalid_targets:
                status, error = request(url, "/api/training/runs", {
                    "algo": "ppo", "steps": 256, "target_position_m": target,
                })
                assert status == 422 and "目标" in error["detail"], (target, status, error)
            assert request(url, "/api/training/runs")[1]["runs"] == []

            source = completed_cli_run(registry, "--algo", "ppo", "--steps", "512", "--checkpoint-interval", "256",
                                       "--target-position", "0", "0", "1.4")
            run_id = source["id"]
            path = registry.run_path(run_id)
            config = json.loads((path / "configuration.json").read_text())
            assert config["target_position_m"] == [0, 0, 1.4]
            assert config["scene"]["initial_position_m"] == [0, 0, 1]
            assert source["target_position_m"] == [0, 0, 1.4]
            assert any(np.isfinite(episode["position_rmse_m"]) for metric in source["metrics"]
                       for episode in metric.get("episodes", []))
            endpoint = f"/api/training/runs/{run_id}"
            assert request(url, endpoint + "/actions/resume", {})[0] == 409
            assert request(url, endpoint + "/continue", {"additional_steps": 257})[0] == 422

            latest, previous = source["checkpoints"][:2]
            with training_slot():
                assert request(url, endpoint + "/continue", {"additional_steps": 512})[0] == 409
                preview = cli(tmp_path, "continue", run_id, "--additional-steps", "512", "--dry-run")
                assert preview.returncode == 0 and json.loads(preview.stdout)["target_steps"] == 1024
            assert len(registry.list()["runs"]) == 1

            (path / latest["path"] / "model.zip").write_bytes(b"deliberately damaged source in this test")
            source_hashes, source_status = frozen_files(path), registry.detail(run_id)
            status, started = request(url, endpoint + "/continue", {"additional_steps": 512})
            assert status == 201, started
            descendant = wait_status(registry, started["id"], "completed")
            assert descendant["id"] != run_id
            assert descendant["step"] == descendant["target_steps"] == 768
            assert descendant["target_position_m"] == [0, 0, 1.4]
            lineage = descendant["continuation"]
            assert lineage["source_run_id"] == run_id and lineage["source_checkpoint"] == previous["path"]
            assert lineage["source_step"] == 256 and lineage["additional_steps"] == 512
            assert "256" in descendant["warning"] and previous["path"] in descendant["warning"]
            start = next(item for item in descendant["checkpoints"] if item["step"] == 256)
            initial_dir, initial = checkpoint_files(registry, descendant["id"], start)
            final_dir, final = checkpoint_files(registry, descendant["id"], descendant["checkpoints"][0])
            parent_dir, parent = checkpoint_files(registry, run_id, previous)
            assert final["updates"] > initial["updates"] == parent["updates"]
            assert final["config"]["target_position_m"] == [0, 0, 1.4]
            assert final["target_position_m"] == [0, 0, 1.4]
            old, restored, updated = [model_entry(d, "policy.pth") for d in (parent_dir, initial_dir, final_dir)]
            assert all(torch.equal(old[key], restored[key]) for key in old)
            assert any(not torch.equal(updated[key], restored[key]) for key in restored if key.startswith("mlp_extractor.policy_net."))
            initial_optimizer = update_counter(model_entry(initial_dir, "policy.optimizer.pth"))
            assert initial_optimizer == update_counter(model_entry(parent_dir, "policy.optimizer.pth"))
            assert update_counter(model_entry(final_dir, "policy.optimizer.pth")) > initial_optimizer
            source_after = registry.detail(run_id)
            assert source_after.pop("child_count") == source_status.pop("child_count") + 1
            assert source_after == source_status and frozen_files(path) == source_hashes
            wait_for(slot_available)

            (parent_dir / "model.zip").write_bytes(b"second deliberately damaged source")
            status, started = request(url, endpoint + "/continue", {"additional_steps": 256})
            assert status == 201, started

            def failed_continuation():
                detail = registry.detail(started["id"])
                return detail if detail["status"] == "failed" else None

            failed = wait_for(failed_continuation)
            assert failed["continuation"]["source_step"] is None and not failed["checkpoints"]
            assert "找不到完整兼容的检查点" in failed["error"]
            wait_for(slot_available)
    finally:
        cleanup(registry)


def test_cli_sac_continuation_restores_complete_state(tmp_path):
    registry = experiment_registry(tmp_path)
    try:
        source = completed_cli_run(registry, "--algo", "sac", "--steps", "256", "--buffer-size", "192",
                                   "--checkpoint-interval", "128")
        result = cli(tmp_path, "continue", source["id"], "--additional-steps", "128")
        assert result.returncode == 0, result.stderr
        child = wait_status(registry, json.loads(result.stdout)["id"], "completed")
        assert child["step"] == child["target_steps"] == 384
        assert child["continuation"]["source_step"] == 256
        before, start, after = (
            checkpoint_files(registry, details["id"], next(item for item in details["checkpoints"] if item["step"] == step))
            for details, step in ((source, 256), (child, 256), (child, 384))
        )
        assert start[1]["replay"] == before[1]["replay"] == {"capacity": 192, "full": True, "pos": 64, "rows": 192}
        assert after[1]["replay"]["pos"] == 0
        assert start[1]["log_entropy_coefficient"] == before[1]["log_entropy_coefficient"]
        assert after[1]["log_entropy_coefficient"] != start[1]["log_entropy_coefficient"]
        with np.load(before[0] / "replay.npz", allow_pickle=False) as original, np.load(start[0] / "replay.npz", allow_pickle=False) as restored:
            assert original.files == restored.files
            for field in original.files:
                np.testing.assert_array_equal(original[field], restored[field])
        target = model_entry(before[0], "policy.pth")
        initial_target = model_entry(start[0], "policy.pth")
        final_target = model_entry(after[0], "policy.pth")
        target_keys = [key for key in target if key.startswith("critic_target.")]
        assert target_keys and all(torch.equal(target[key], initial_target[key]) for key in target_keys)
        assert any(not torch.equal(initial_target[key], final_target[key]) for key in target_keys)
        for name in ("actor.optimizer.pth", "critic.optimizer.pth", "ent_coef_optimizer.pth"):
            source_steps, restored_steps, final_steps = [update_counter(model_entry(d, name)) for d, _ in (before, start, after)]
            assert 0 < source_steps == restored_steps < final_steps
        wait_for(slot_available)
    finally:
        cleanup(registry)


def test_http_retarget_falls_back_without_inheriting_source_steps(tmp_path):
    registry = experiment_registry(tmp_path)
    try:
        source = completed_cli_run(registry, "--algo", "ppo", "--steps", "512", "--checkpoint-interval", "256")
        source_id = source["id"]
        source_dir = registry.run_path(source_id)
        latest, fallback = source["checkpoints"]
        (source_dir / latest["path"] / "model.zip").write_bytes(b"deliberately damaged model in this test")
        contents, source_status = frozen_files(source_dir), registry.detail(source_id)
        options = {"target_position_m": [0, 0, 1.4], "steps": 512}
        with service(tmp_path) as url:
            endpoint = f"/api/training/runs/{source_id}/retarget"
            status, rejected = request(url, endpoint, {**options, "target_position_m": [0, 0, 1]})
            assert status == 422 and "从检查点续训" in rejected["detail"]
            for target in ([0, 0, 0], [0, 0, 3.1], [0, float("nan"), 1], [False, 0, 1.4]):
                status, rejected = request(url, endpoint, {**options, "target_position_m": target})
                assert status == 422 and "目标" in rejected["detail"]
            assert request(url, endpoint, {**options, "steps": 257})[0] == 422
            assert request(url, "/api/training/runs/missing/retarget", options)[0] == 404
            with training_slot():
                assert request(url, endpoint, options)[0] == 409
            assert len(registry.list()["runs"]) == 1

            status, running = request(url, endpoint, options)
            assert status == 201, running
            child = wait_status(registry, running["id"], "completed")
            assert child["step"] == child["target_steps"] == 512 and child["id"] != source_id
            assert child["target_position_m"] == [0, 0, 1.4] and child["continuation"] is None
            lineage = child["retarget"]
            assert lineage["source_run_id"] == source_id
            assert lineage["estimated_step"] == 512 and lineage["estimated_checkpoint"] == latest["path"]
            assert lineage["source_step"] == 256 and lineage["source_checkpoint"] == fallback["path"]
            assert lineage["source_target_position_m"] == [0, 0, 1] and lineage["target_position_m"] == [0, 0, 1.4]
            assert fallback["path"] in child["warning"]
            assert [metric["step"] for metric in child["metrics"]] == [0, 256, 512]
            assert child["attempts"][0]["start_step"] == 0
            assert request(url, f"/api/training/runs/{child['id']}")[1]["retarget"] == lineage

        original_dir, _ = checkpoint_files(registry, source_id, fallback)
        zero_dir, zero = checkpoint_files(registry, child["id"], child["checkpoints"][-1])
        final_dir, final = checkpoint_files(registry, child["id"], child["checkpoints"][0])
        assert zero["step"] == zero["updates"] == zero["episode_count"] == 0
        assert zero["config"]["scene"]["initial_position_m"] == [0, 0, 1]
        assert zero["target_position_m"] == final["target_position_m"] == [0, 0, 1.4]
        assert zero["retarget"]["source_checkpoint"] == fallback["path"]
        old, initial, trained = (model_entry(path, "policy.pth") for path in (original_dir, zero_dir, final_dir))
        actor = [name for name in old if name == "log_std" or name.startswith(("mlp_extractor.policy_net.", "action_net."))]
        assert actor and all(torch.equal(old[name], initial[name]) for name in actor)
        assert any(not torch.equal(initial[name], trained[name]) for name in actor)
        assert model_entry(zero_dir, "policy.optimizer.pth")["state"] == {}
        assert update_counter(model_entry(final_dir, "policy.optimizer.pth")) > 0
        source_after = registry.detail(source_id)
        assert source_after.pop("child_count") == source_status.pop("child_count") + 1
        assert source_after == source_status and frozen_files(source_dir) == contents
        wait_for(slot_available)
    finally:
        cleanup(registry)


def test_cli_retarget_sac_pauses_and_restores_the_child_replay(tmp_path):
    registry = experiment_registry(tmp_path)
    try:
        source = completed_cli_run(registry, "--algo", "sac", "--steps", "256", "--buffer-size", "256",
                                   "--checkpoint-interval", "128")
        same = cli(tmp_path, "retarget", source["id"], "--target-position", "0", "0", "1", "--steps", "512")
        assert same.returncode == 1 and "experiment continue" in same.stderr
        assert len(registry.list()["runs"]) == 1
        result = cli(tmp_path, "retarget", source["id"], "--target-position", "0", "0", "1.4", "--steps", "4096")
        assert result.returncode == 0, result.stderr
        run_id = json.loads(result.stdout)["id"]
        wait_for(lambda: lifecycle(registry, run_id, lambda info: info["step"] >= 128))
        control_experiment(registry, run_id, "pause")
        paused = wait_status(registry, run_id, "paused")
        wait_for(slot_available)
        checkpoint = paused["checkpoints"][0]
        assert 128 <= checkpoint["step"] == paused["step"] < 4096
        boot_dir, boot = checkpoint_files(registry, run_id, paused["checkpoints"][-1])
        warm_dir, warm = checkpoint_files(registry, run_id, next(item for item in paused["checkpoints"] if item["step"] == 128))
        assert boot["step"] == boot["updates"] == boot["replay"]["rows"] == 0
        assert warm["updates"] == 0 and warm["replay"]["rows"] == 128
        assert warm["config"]["hyperparameters"]["learning_starts"] == 128
        assert boot["log_entropy_coefficient"] == 0
        for name in ("actor.optimizer.pth", "critic.optimizer.pth", "ent_coef_optimizer.pth"):
            assert model_entry(boot_dir, name)["state"] == {}
        with np.load(warm_dir / "replay.npz", allow_pickle=False) as replay:
            assert abs(float(replay["observations"][0, 0, 2]) + 0.4) < 0.051

        restored_result = cli(tmp_path, "resume", run_id)
        assert restored_result.returncode == 0, restored_result.stderr
        running = wait_for(lambda: lifecycle(registry, run_id, lambda info: info["step"] > paused["step"]))
        assert running["attempts"][-1]["start_step"] == checkpoint["step"]
        assert running["attempts"][-1]["restored_from"] == checkpoint["path"]
        assert running["target_position_m"] == [0, 0, 1.4] and running["retarget"] == paused["retarget"]
        control_experiment(registry, run_id, "stop")
        stopped = wait_status(registry, run_id, "stopped")
        _, finished = checkpoint_files(registry, run_id, stopped["checkpoints"][0])
        assert finished["step"] > paused["step"] and finished["updates"] > 0
        assert finished["replay"]["pos"] == finished["step"] % 256
        wait_for(slot_available)
    finally:
        cleanup(registry)
