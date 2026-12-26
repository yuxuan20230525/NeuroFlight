"""One-shot tests pin a server-selected checkpoint, including across stop/start."""
from contextlib import closing
import json
import time

from fastapi.testclient import TestClient

from neuroflight.training.checkpoints import publish_checkpoint
from neuroflight.training.managed import _model
from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration
from neuroflight.training.precision_review import panel_environment, review_course
from neuroflight.training.registry import Registry
from neuroflight.training.review_selection import PANEL_SIZE, SCREENING_SEED
from neuroflight.workbench.server import create_app


def _request(client, action, expected=200, **options):
    session = client.get("/api/preview/session").json()
    response = client.post("/api/preview/" + action, json={"revision": session["revision"], **options})
    assert response.status_code == expected, response.text
    if expected != 200:
        assert client.get("/api/preview/session").json()["session_id"] == session["session_id"]
    return response.json()


def _result(client):
    end = time.monotonic()+8
    while time.monotonic() < end:
        session = client.get("/api/preview/session").json()
        if session["finished"]:
            assert session["status"] == "paused"
            break
        time.sleep(.02)
    else:
        raise AssertionError("Frozen test never reached its last frame")
    sample = client.get("/api/preview/latest").json()
    assert sample["policy"]["seed"] == 0 and sample["policy"]["decision_step"] == 8
    assert sample["policy"]["task_success"] is not None
    sample.pop("session_id")
    return sample


def test_frozen_hover_ends_repeats_and_never_resolves_a_different_checkpoint(tmp_path):
    run = "hover"
    registry = Registry(tmp_path)
    cfg = freeze_config(algo="ppo", steps=256, seed=42, cpu_threads=1, checkpoint_interval=256,
                        goal_task_v2=new_v2_task({"max_episode_steps": 8, "success": {"hold_s": .04}}, algo="ppo"))
    registry.create(run, cfg)
    folder = registry.run_path(run)
    reviews = folder / "precision-review"
    reviews.mkdir(parents=True)
    resolved = resolve_frozen_configuration(cfg)
    with closing(panel_environment(resolved, cfg["goal_task_v2"], "A")) as env:
        checkpoint = publish_checkpoint(folder, cfg, _model(cfg, env, 42), 1, 0)
    registry.event(run, 1, {"type": "checkpoint", **checkpoint})
    review = review_course(folder, cfg, seeds=list(range(SCREENING_SEED, SCREENING_SEED+PANEL_SIZE)))
    (reviews / f"{SCREENING_SEED}-{checkpoint['checkpoint_id']}.json").write_text(json.dumps(review))

    with TestClient(create_app(data_dir=tmp_path)) as client:
        for bad in [True, -1, 2**32, "1", None, 2.5]:
            _request(client, "reset", 422, source="best", seed=bad)
        _request(client, "reset", 422, source="trajectory", preset="overpass")
        _request(client, "reset", 422, source="best", selection="unknown")
        _request(client, "reset", 422, source="best", checkpoint_id="untrusted")
        first = _request(client, "reset", source="best", seed=0, reuse_model=True)
        assert first["initial_snapshot"]["policy"]["seed"] == 0
        assert first["policy"]["model_sha256"] == review["model_sha256"]
        actual = _result(client)
        _request(client, "resume", 409)
        assert _request(client, "reset")["policy"] == first["policy"]
        assert _result(client) == actual
        stopped = _request(client, "stop")
        assert stopped["last_policy"] == first["policy"]
        assert _request(client, "start")["policy"] == first["policy"]
        assert _result(client) == actual
        (folder / checkpoint["path"] / "model.zip").write_bytes(b"damaged test checkpoint")
        _request(client, "reset", 422)
        assert _result(client) == actual
