"""Workbench, checkpoint and evaluator share the same PPO scoring contract."""

from contextlib import contextmanager
from copy import deepcopy
from math import exp

from fastapi.testclient import TestClient
import pytest

from neuroflight.envs.goal_v2_scoring import DEFAULT_SCORING, LEGACY_REWARD_VERSION, SCORING_REWARD_VERSION
from neuroflight.training import manager
from neuroflight.training.goal_v2_evaluation import evaluate_goal_v2_run
from neuroflight.training.managed import train_managed
from neuroflight.training.managed_config import freeze_config, freeze_fork_config, resolve_frozen_configuration
from neuroflight.workbench.server import create_app


def test_workbench_preview_and_experiment_freeze_use_same_scoring(tmp_path, monkeypatch):
    @contextmanager
    def test_slot():
        yield -1

    monkeypatch.setattr(manager, "training_slot", test_slot)
    monkeypatch.setattr(manager, "_spawn", lambda *_args: None)
    base = "/api/training"
    with TestClient(create_app(data_dir=tmp_path)) as client:
        default = client.get(f"{base}/goal-task/defaults?version=v2&algo=ppo").json()
        assert default["scoring"] == DEFAULT_SCORING
        for query in ("version=v2", "version=v2&algo=sac"):
            assert "scoring" not in client.get(f"{base}/goal-task/defaults?{query}").json()

        draft = {"max_episode_steps": 5, "yaw_weight": 0.015, "scoring": {
            "position_weight": 2.0, "early_arrival_max": 2.5, "sustained_hover_max": 5.0,
        }}
        endpoint = f"{base}/goal-task/scoring"
        invalid = deepcopy(draft)
        invalid["scoring"]["early_arrival_max"] = -1.0
        assert client.post(endpoint, json=invalid).status_code == 422
        preview = client.post(endpoint, json=draft)
        assert preview.status_code == 200, preview.json()
        summary = preview.json()
        assert summary["control_hz"] == 50.0 and summary["nominal_duration_s"] == pytest.approx(0.1)
        assert summary["weights"]["position_weight"] == 2.0
        assert summary["limits"]["yaw_penalty_max_per_step"] == pytest.approx(0.03)
        assert summary["limits"]["episode_return_upper_bound"] == 12.5
        example = client.post(endpoint, json={**draft, "example_position_error_m": 0.2}).json()
        assert example["position_error_example"]["position_error_m"] == 0.2
        assert {key: value for key, value in example.items() if key != "position_error_example"} == summary

        boundary = client.post(endpoint, json={**draft, "hold_s": 0.1})
        assert boundary.status_code == 200 and boundary.json() == summary
        options = {"algo": "ppo", "steps": 256, "checkpoint_interval": 256,
                   "goal_task_v2": {**draft, "success": {"hold_s": 0.1}}}
        for invalid_hold in (0.0, 0.100001):
            invalid_preview = client.post(endpoint, json={**draft, "hold_s": invalid_hold})
            invalid_create = client.post(f"{base}/runs", json={
                **options, "goal_task_v2": {**draft, "success": {"hold_s": invalid_hold}},
            })
            assert invalid_preview.status_code == invalid_create.status_code == 422
            assert invalid_preview.json()["detail"] == invalid_create.json()["detail"]
        assert client.get(f"{base}/runs").json()["runs"] == []
        created = client.post(f"{base}/runs", json=options)
        assert created.status_code == 201, created.json()
        run = f"{base}/runs/{created.json()['id']}"
        configuration = client.get(f"{run}/configuration").json()["configuration"]
        assert configuration["goal_task_v2"]["yaw_weight"] == draft["yaw_weight"]
        assert "example_position_error_m" not in configuration["goal_task_v2"]
        assert configuration["reward_scoring"] == summary
        fork_draft = client.post(endpoint, json={**draft, "action_delta_weight": 0.006})
        assert fork_draft.status_code == 200, fork_draft.json()
        fork = freeze_fork_config(configuration, steps=256, seed=1, changes={"goal_task_v2": {
            "position_task": {"reward": {"action_delta_weight": 0.006}},
        }})
        assert fork["reward_scoring"] == fork_draft.json()
        assert client.post(endpoint, json={**draft, "action_delta_weight": 0.02}).status_code == 422
        assert configuration["contract"]["reward_version"] == SCORING_REWARD_VERSION
        assert resolve_frozen_configuration(configuration)
        altered = deepcopy(configuration)
        altered["reward_scoring"]["limits"]["episode_return_upper_bound"] += 1
        with pytest.raises(ValueError, match="冻结配置"):
            resolve_frozen_configuration(altered)

        switched = freeze_fork_config(configuration, steps=256, seed=1, changes={"algo": "sac"})
        assert switched["contract"]["reward_version"] == LEGACY_REWARD_VERSION and "reward_scoring" not in switched
        with pytest.raises(ValueError, match="仅适用于.*PPO"):
            freeze_fork_config(configuration, steps=256, seed=1, changes={
                "algo": "sac", "goal_task_v2": {"scoring": {"early_arrival_max": 3.0}},
            })


def test_scoring_preview_uses_current_position_error_and_weights(tmp_path):
    endpoint = "/api/training/goal-task/scoring"
    draft = {"max_episode_steps": 500, "yaw_weight": 0.8, "scoring": {
        "position_weight": 0.9, "early_arrival_max": 20, "sustained_hover_max": 20,
    }}
    with TestClient(create_app(data_dir=tmp_path)) as client:
        for error_m, weight, cost in ((0.2, 0.9, 0.036), (0.2, 1.8, 0.072), (0.35, 1.8, 0.2205), (0, 1.8, 0)):
            response = client.post(endpoint, json={
                **draft, "scoring": {**draft["scoring"], "position_weight": weight},
                "example_position_error_m": error_m,
            })
            assert response.status_code == 200, response.json()
            preview = response.json()
            assert preview["limits"]["episode_return_upper_bound"] == 540
            assert preview["position_error_example"] == pytest.approx({
                "position_error_m": error_m, "position_cost": cost, "base_step_reward": exp(-cost),
                "loss_from_full_score": 1 - exp(-cost),
            })
        changed = client.post(endpoint, json={
            **draft, "scoring": {**draft["scoring"], "early_arrival_max": 21, "sustained_hover_max": 24},
        })
        assert changed.status_code == 200, changed.json()
        assert changed.json()["limits"]["episode_return_upper_bound"] == 545
        assert "position_error_example" not in changed.json()
        for invalid in (-0.2, "0.20", 1e308):
            response = client.post(endpoint, json={**draft, "example_position_error_m": invalid})
            assert response.status_code == 422, response.json()


def test_scoring_fork_resume_and_evaluation_keep_frozen_reward(tmp_path):
    historical = freeze_config(algo="ppo", steps=512, checkpoint_interval=256, cpu_threads=1, seed=42,
                               goal_task_v2={"max_episode_steps": 8, "success": {"hold_s": 0.04}})
    before = deepcopy(historical)
    assert historical["contract"]["reward_version"] == LEGACY_REWARD_VERSION
    assert "scoring" not in historical["goal_task_v2"] and "reward_scoring" not in historical
    config = freeze_fork_config(historical, steps=512, seed=42, changes={"goal_task_v2": {"scoring": {
        "position_weight": 2.0, "early_arrival_max": 0.0,
    }}})
    assert historical == before
    assert config["goal_task_v2"]["scoring"] == {**DEFAULT_SCORING, "position_weight": 2.0, "early_arrival_max": 0.0}
    assert config["reward_scoring"]["limits"]["episode_return_upper_bound"] == 18.0

    first = []
    paused = train_managed(tmp_path, config, attempt_id=1, resume=False, emit=first.append,
                           stop_requested=lambda: any(e["type"] == "progress" and e["step"] >= 256 for e in first))
    assert paused["step"] == 256
    resumed = train_managed(tmp_path, config, attempt_id=2, resume=True, emit=lambda _event: None,
                            stop_requested=lambda: False)
    assert resumed["step"] == 512
    report = evaluate_goal_v2_run(tmp_path, config, seeds=[1001])
    assert report["reward_scoring"] == config["reward_scoring"]
    assert sum(band["episodes"] for band in report["initial_distance_bands"]) == len(report["episodes"]) > 0
    for episode in report["episodes"]:
        assert episode["return"] == pytest.approx(
            episode["base_return"] + episode["early_arrival_bonus"] + episode["sustained_hover_bonus"],
        )
        assert episode["initial_distance_m"] >= 0.0
        assert "stable_confirmation_s" in episode and "tail_stable_s" in episode and "overshoot_m" in episode


def test_precision_snapshot_matches_edited_workbench_preview(tmp_path, monkeypatch):
    # Exercise creation in an isolated index without starting a training worker.
    from contextlib import nullcontext
    monkeypatch.setattr(manager, "training_slot", lambda: nullcontext(-1))
    monkeypatch.setattr(manager, "_spawn", lambda *_args: None)
    with TestClient(create_app(data_dir=tmp_path)) as client:
        task = client.get("/api/training/goal-task/defaults?version=v2&algo=ppo").json()
        task["yaw_weight"] = .45
        task["precision"]["cost_caps"]["position"] = .30
        task["precision"]["half_cost_multiples"]["position"] = 2
        task["precision"]["bonus_mode"] = "segments"
        preview = client.post("/api/training/goal-task/scoring", json={
            **{k: task[k] for k in ("scoring", "precision", "max_episode_steps", "yaw_weight")},
            "precision_position_m": task["success"]["position_m"], "example_position_error_m": .20,
        }).json()
        assert preview.pop("precision_at_limit")["position"] == pytest.approx(.06)
        assert preview.pop("position_error_example")["base_step_reward"] == pytest.approx(exp(-.04 - .3 / 1.01))
        run = client.post("/api/training/runs", json={"algo":"ppo","steps":256,"goal_task_v2":task})
        assert run.status_code == 201, run.json()
        frozen = client.get("/api/training/runs/"+run.json()["id"]+"/configuration").json()["configuration"]
        assert frozen["reward_scoring"] == preview
        assert frozen["goal_task_v2"]["precision"] == task["precision"]
        resolve_frozen_configuration(frozen)
        strict = freeze_fork_config(frozen, steps=256, seed=42, changes={
            "goal_task_v2": {"yaw_weight": .31, "precision": {"bonus_mode":"strict","cost_caps":{"yaw":0}}}})
        assert strict["reward_scoring"]["weights"]["yaw_weight"] == .31
        assert frozen["goal_task_v2"]["yaw_weight"] == .45
        assert "bonus_mode" not in strict["goal_task_v2"]["precision"]
        assert strict["goal_task_v2"]["precision"]["cost_caps"]["yaw"] == 0
        assert frozen["goal_task_v2"]["precision"]["cost_caps"]["yaw"] == .08
