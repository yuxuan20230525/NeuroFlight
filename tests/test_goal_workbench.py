from fastapi.testclient import TestClient

from neuroflight.workbench import training_api
from neuroflight.workbench.server import create_app


def test_goal_task_defaults_and_fixed_request_compatibility(tmp_path, monkeypatch):
    monkeypatch.setattr(training_api, "start_experiment", lambda _registry, **options: options)
    with TestClient(create_app(data_dir=tmp_path)) as client:
        response = client.get("/api/training/goal-task/defaults")
        assert response.status_code == 200
        defaults = response.json()
        assert defaults["max_episode_steps"] == 500
        assert defaults["stages"][0]["target_range_m"] == [[-0.3, 0.3], [-0.3, 0.3], [0.8, 1.2]]

        task = {"max_episode_steps": 750, "stage": 1, "max_stage": 2}
        request = {"algo": "ppo", "steps": 256}
        goal = client.post("/api/training/runs", json={**request, "goal_task": task})
        assert goal.status_code == 201
        assert goal.json()["goal_task"] == task
        assert goal.json()["target_position_m"] is None

        fixed = client.post("/api/training/runs", json={**request, "target_position_m": [0.0, 0.0, 1.0]})
        assert fixed.status_code == 201
        assert fixed.json()["target_position_m"] == [0.0, 0.0, 1.0]
        assert fixed.json()["goal_task"] is None

        bad = client.post("/api/training/runs", json={**request, "max_episode_steps": 500.5})
        assert bad.status_code == 422
        assert "单回合上限" in bad.json()["detail"]
