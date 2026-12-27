"""New versions are presentation identifiers; old frozen contracts stay loadable."""
from types import SimpleNamespace
from copy import deepcopy

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from neuroflight.training.manager import prepare_experiment
from neuroflight.training.managed_config import resolve_frozen_configuration, freeze_fork_config, fork_weights_compatible
from neuroflight.training.task_catalog import TASKS, EXPERIMENTS, describe
from neuroflight.training.training_hooks import snapshot, preflight
from neuroflight.workbench.training_api import flight_defaults, router


def options(version="V7.1", network=None):
    task = next(item for item in (*TASKS, *EXPERIMENTS) if item["version"] == version)
    draft = flight_defaults(None, task_version=version)["draft"]
    return dict(algo="ppo", seed=42, steps=256, reference_observation_version=task["reference_observation_version"],
                reference_initialization="fresh", task_version=version, net_arch=network or task["net_arch"],
                goal_task_v2=draft, algorithm_overrides=task["hyperparameters"])


@pytest.mark.parametrize("version,dimensions,timing", [
    ("E26", 26, None), ("E27", 27, None), ("V5.0", 23, None), ("V6.0", 30, None), ("V7.0", 32, None), ("V7.1", 32, "yaw-envelope-v1")
])
def test_catalog_flight_defaults(tmp_path, version, dimensions, timing):
    config, actor = prepare_experiment(SimpleNamespace(root=tmp_path), **options(version))
    resolve_frozen_configuration(config)
    assert actor is None and "reference_transfer" not in config
    assert config["goal_task_v2"]["unified"].get("timing") == timing
    assert describe(config)["observation_dimensions"] == dimensions
    assert describe(config)["task_version"] == version
    from neuroflight.envs.reference import make_position_yaw_environment
    with make_position_yaw_environment(configuration=resolve_frozen_configuration(config),
            task=config["goal_task_v2"], config=config) as env:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (dimensions,)


def test_network_variants_and_validation(tmp_path):
    app = FastAPI()
    app.state.data_directory_override = tmp_path
    app.include_router(router)
    with TestClient(app) as client:
        listing = client.get("/api/training/tasks").json()
        assert listing["default"] == listing["tasks"][-1]["version"] == "V7.1"
        assert [entry["dimensions"] for entry in listing["tasks"]] == [17, 19, 22, 23, 23, 30, 32, 32]
        fields = options(network=[32, 16, 8])
        response = client.post("/api/training/validate", json=fields)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["net_arch"] == [32, 16, 8]
        assert result["hyperparameters"]["learning_rate"] == 3e-6
        for invalid in (dict(net_arch=[300]), dict(net_arch=[True]), dict(task_version="V6.0"),
                        dict(algorithm_overrides={"n_steps": 256, "batch_size": 60})):
            assert client.post("/api/training/validate", json={**fields, **invalid}).status_code == 422
        assert client.post("/api/training/validate", json={**fields, "hook_id":"sample"}).status_code == 403
    assert not list((tmp_path / "experiments").glob("*"))


def test_source_integrity_preflight_and_new_arch(tmp_path):
    files = {"hook.py": "from weights import rate\ndef reward(step): return step.reward * rate",
             "weights.py": "rate = 0.5"}
    cfg, _ = prepare_experiment(SimpleNamespace(root=tmp_path), **options(), custom_hook=snapshot("demo", files))
    files["weights.py"] = "rate=0"
    preflight(cfg)
    child = freeze_fork_config(cfg, seed=3, steps=1024, changes={"net_arch": [16, 16]})
    assert not fork_weights_compatible(cfg, child)
    assert child["custom_hook"]["files"]["weights.py"] == "rate = 0.5"
    corrupt = deepcopy(cfg)
    corrupt["custom_hook"]["files"]["weights.py"] = "rate=2"
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_frozen_configuration(corrupt)
    cfg["custom_hook"] = snapshot("demo", {"hook.py":"def reward(step): return float('nan')"})
    with pytest.raises(ValueError, match="有限"):
        preflight(cfg)
