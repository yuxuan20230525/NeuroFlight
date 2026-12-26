"""Isolated model selection and real DIRECT inference. No training slot required."""
from contextlib import closing
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from neuroflight.training.checkpoints import publish_checkpoint
from neuroflight.training.managed import _model
from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration
from neuroflight.training.precision_review import panel_environment, review_course
from neuroflight.training.registry import Registry
from neuroflight.training.review_selection import PANEL_SIZE, SCREENING_SEED, review_rank
from neuroflight.workbench.policy_preview import best_candidate
from neuroflight.workbench.server import create_app


def test_rank_uses_weakest_panel_before_total_and_return():
    def panels(successes, score):
        return {"stages": {stage: dict(successes=n, completed=100, mean_hold_s=2,
                                     mean_steady_m_full=.02, mean_return=score)
                           for stage, n in zip("ABC", successes)}}
    assert review_rank(panels([91, 91, 91], 10)) > review_rank(panels([100, 100, 90], 500))


def test_no_model_no_scripted_motion_and_no_untrusted_selection(tmp_path):
    with TestClient(create_app(data_dir=tmp_path)) as client:
        session = client.get("/api/preview/session").json()
        assert session["source"] == "trim" and session["notice"]
        assert client.get("/api/preview/best").json() == {"model": None}
        for options, status in [({}, 409), ({"stage": "Z"}, 422), ({"checkpoint": "/tmp/user.zip"}, 422)]:
            response = client.post("/api/preview/reset", json={
                "revision": session["revision"], "source": "best", **options,
            })
            assert response.status_code == status
            assert client.get("/api/preview/session").json()["session_id"] == session["session_id"]


def test_real_policy_from_review_is_reproducible_and_read_only(tmp_path):
    run = "preview-test"
    registry = Registry(tmp_path)
    cfg = freeze_config(algo="ppo", steps=256, seed=42, cpu_threads=1, checkpoint_interval=256,
                        goal_task_v2=new_v2_task({"max_episode_steps": 8, "success": {"hold_s": .04}}, algo="ppo"))
    registry.create(run, cfg)
    folder = registry.run_path(run)
    panels = folder / "precision-review"
    panels.mkdir(parents=True)
    resolved = resolve_frozen_configuration(cfg)
    with closing(panel_environment(resolved, cfg["goal_task_v2"], "A")) as env:
        model = _model(cfg, env, 42)
        checkpoint = publish_checkpoint(folder, cfg, model, 1, 0)
    registry.event(run, 1, {"type": "checkpoint", **checkpoint})
    path = folder / checkpoint["path"] / "model.zip"
    before = path.read_bytes()
    review = review_course(folder, cfg, seeds=list(range(SCREENING_SEED, SCREENING_SEED + PANEL_SIZE)))
    record = panels / f"{SCREENING_SEED}-{checkpoint['checkpoint_id']}.json"
    record.write_text(json.dumps({**review, "manifest_sha256": "stale"}))
    assert best_candidate(tmp_path) is None
    record.write_text(json.dumps(review))
    assert best_candidate(tmp_path).describe()["model_sha256"] == review["model_sha256"]
    with TestClient(create_app(data_dir=tmp_path)) as client:
        session = client.get("/api/preview/session").json()
        assert session["source"] == "best" and session["policy"]["stage"] == "C"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            frame = client.get("/api/preview/latest").json()
            if frame["policy"]["task_success"] is not None:
                break
            time.sleep(.03)
        policy = frame["policy"]
        assert policy["decision_step"] == 8
        with closing(panel_environment(resolved, cfg["goal_task_v2"], "C")) as env:
            obs, _ = env.reset(seed=policy["seed"], evaluation_yaw_deg=review["stages"]["C"]["yaw_limit_deg"])
            for _ in range(policy["decision_step"]):
                obs, _, _, _, info = env.step(model.predict(obs, deterministic=True)[0])
            assert frame["position_world"] == pytest.approx(env.snapshot().position_world, abs=1e-9)
            assert frame["orientation_xyzw"] == pytest.approx(env.snapshot().orientation_xyzw, abs=1e-9)
            assert frame["rotor_speeds_rad_s"] == pytest.approx(env.snapshot().rotor_speeds_rad_s)
            assert policy["position_error_m"] == pytest.approx(info["position_error_m"])
            assert policy["task_success"] == info["episode_metrics"]["task_success"]
            assert policy["hold_s"] == info["episode_metrics"]["tail_stable_s"]
        paused = client.post("/api/preview/pause", json={"revision": session["revision"]}).json()
        assert paused["status"] == "paused"
        reset = client.post("/api/preview/reset", json={"revision": paused["revision"], "source": "best", "stage": "B"}).json()
        assert reset["status"] == "paused" and reset["policy"]["stage"] == "B"
        assert reset["initial_snapshot"]["policy"]["decision_step"] == 0
        assert client.get("/api/preview/latest").json() == reset["initial_snapshot"]
        assert client.post("/api/preview/resume", json={"revision": reset["revision"]}).json()["status"] == "running"
    assert path.read_bytes() == before and record.read_text() == json.dumps(review)
    path.write_bytes(b"invalid local test model")
    assert best_candidate(tmp_path) is None


def test_planned_reference_checkpoint_supports_evaluation_and_preview(tmp_path):
    run = "planned-reference-preview"
    registry = Registry(tmp_path)
    cfg = freeze_config(algo="ppo", steps=256, seed=42, cpu_threads=1, checkpoint_interval=256,
                        goal_task_v2=new_v2_task({"unified": {}}, algo="ppo"),
                        reference_observation_version="planned-reference-v1")
    registry.create(run, cfg)
    folder = registry.run_path(run)
    folder.mkdir(parents=True)
    resolved = resolve_frozen_configuration(cfg)
    with closing(panel_environment(resolved, cfg["goal_task_v2"], "A", config=cfg)) as env:
        model = _model(cfg, env, 42)
        env.seed_sampler(42)
        observation, _ = env.reset()
        assert observation.shape == (30,)
        checkpoint = publish_checkpoint(folder, cfg, model, 1, 0)
    registry.event(run, 1, {"type": "checkpoint", **checkpoint})
    review = review_course(folder, cfg, seeds=[42], stages=("A",))
    assert review["contract"]["observation_dimensions"] == 30
    assert "reference_input_sensitivity" in review["stages"]["A"]["rows"][0]

    with TestClient(create_app(data_dir=tmp_path)) as client:
        session = client.get("/api/preview/session").json()
        response = client.post("/api/preview/reset", json={
            "revision": session["revision"], "source": "trajectory", "run_id": run, "stage": "A",
        })
        assert response.status_code == 200, response.text
        preview = response.json()
        policy = preview["policy"]
        assert policy["observation_dimensions"] == 30
        assert policy["reference_observation_version"] == "planned-reference-v1"
        assert policy["reference_lookahead_s"] == .3
        assert policy["checkpoint"] == checkpoint["path"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            frame = client.get("/api/preview/latest").json()
            if frame.get("policy", {}).get("decision_step", 0) > 0:
                break
            time.sleep(.03)
        assert frame["policy"]["decision_step"] > 0


def test_planned_reference_preserves_legacy_route_and_initial_state():
    from neuroflight.envs.trajectory import evaluation_task

    raw = json.loads((Path(__file__).parents[1] / "configs" / "trajectory-aligned.json").read_text())
    old = freeze_config(algo="ppo", steps=256, seed=42, goal_task_v2=new_v2_task(raw, algo="ppo"))
    planned = freeze_config(algo="ppo", steps=256, seed=42, goal_task_v2=new_v2_task({"unified": {}}, algo="ppo"),
                            reference_observation_version="planned-reference-v1")
    resolved = resolve_frozen_configuration(planned)
    baseline = evaluation_task(planned["goal_task_v2"], resolved, {"baseline_task": old["goal_task_v2"]})
    with (closing(panel_environment(resolved, baseline, "C", config=planned)) as expanded,
          closing(panel_environment(resolved, baseline, "C", config=old)) as legacy):
        observation, info = expanded.reset(seed=581003, evaluation_yaw_deg=180)
        original, original_info = legacy.reset(seed=581003, evaluation_yaw_deg=180)
        assert observation.shape == (30,)
        np.testing.assert_array_equal(observation[:23], original)
        assert info == original_info
        np.testing.assert_array_equal(expanded.tracking.route.at(101), legacy.tracking.route.at(101))
