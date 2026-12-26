"""Public Python interface, using a separate Bullet client and temporary registry."""

import json
import os

import numpy as np
import pytest

from neuroflight.sdk import POSITION_PREVIEW, YAW_PREVIEW, PPOExperiments, make_env, run_episode
from neuroflight.training import manager, slots


FIXED = {"initial_position_m": [0, 0, 1], "target_position_m": [0, 0, 1.4], "max_episode_steps": 5}


def trim(_):
    return np.zeros(4, dtype=np.float32)


@pytest.mark.parametrize(("task", "version", "width"), [
    (None, None, 17), ({}, None, 19), ({"unified": {}}, None, 23),
    ({"unified": {}}, POSITION_PREVIEW, 30), ({"unified": {}}, YAW_PREVIEW, 32),
])
def test_sdk_production_observations(task, version, width):
    with make_env(goal_task_v2=task, reference_observation_version=version) as env:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (width,) and obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        assert env.action_space.contains(trim(obs))
        following, reward, _, _, info = env.step(trim(obs))
        assert following.shape == obs.shape and np.isfinite(reward)
        assert info["physics_step"] == 5
        assert info["time_s"] == pytest.approx(0.02)


def test_sdk_policy_and_callbacks_cannot_change_builtin_return():
    def policy(observation):
        assert observation[2] == pytest.approx(0.4)
        observation[:] = 0  # local scratch space only
        return trim(observation)

    def score(step):
        assert step.observation[2] == pytest.approx(0.4)
        step.next_observation[:] = 0
        step.info["decision_step"] = 90
        return step.reward - 0.1

    before = run_episode(trim, seed=42, options=FIXED)
    after = run_episode(policy, seed=42, options=FIXED, reward=score,
                        metrics={"distance": lambda t: t.info["position_error_m"]})
    assert before["custom_return"] is None
    assert after["episode_return"] == before["episode_return"]
    assert after["episode_metrics"] == before["episode_metrics"]
    assert after["steps"] == 5 and after["truncated"] and not after["terminated"]
    assert after["custom_return"] == pytest.approx(before["episode_return"] - 0.5)
    assert after["metric_means"]["distance"] == pytest.approx(0.4)
    assert after["end_reason"] == "time_limit"


def test_sdk_early_failure():
    result = run_episode(lambda obs: -np.ones(4), seed=5, options={**FIXED, "max_episode_steps": 500})
    assert result["terminated"] and not result["truncated"]
    assert result["end_reason"] == "ground_contact"
    assert result["steps"] < 500


def test_sdk_invalid_action_and_callbacks_close_env(monkeypatch):
    from neuroflight.sdk import simulation

    env = make_env()
    monkeypatch.setattr(simulation, "make_env", lambda: env)
    with pytest.raises(ValueError, match="有限实数"):
        run_episode(trim, seed=42, reward=lambda _: float("nan"))
    with pytest.raises(RuntimeError, match="关闭"):
        env.reset(seed=42)
    other = make_env()
    monkeypatch.setattr(simulation, "make_env", lambda: other)
    with pytest.raises(ValueError, match="动作"):
        run_episode(lambda obs: np.array([1, 0, 0, 2]), seed=42)
    with pytest.raises(RuntimeError, match="关闭"):
        other.reset(seed=42)


def test_sdk_configuration_and_seed():
    with pytest.raises(ValueError, match="一种任务"):
        make_env(goal_task={}, goal_task_v2={})
    with pytest.raises(ValueError, match="统一 Actor"):
        make_env(reference_observation_version=YAW_PREVIEW)
    with pytest.raises(ValueError, match="种子"):
        run_episode(trim, seed=True)
    assert run_episode(trim, seed=28) == run_episode(trim, seed=28)


def test_sdk_ppo_uses_existing_registry_and_user_slot(tmp_path, monkeypatch):
    # The isolated lock test exercises real flock but does not contend with personal jobs.
    monkeypatch.setattr(slots, "Path", lambda _: tmp_path)

    def record_without_training(registry, run_id, attempt, config, slot):
        registry.record_process(run_id, attempt, os.getpid())

    monkeypatch.setattr(manager, "_spawn", record_without_training)
    experiments = PPOExperiments(tmp_path)
    with slots.training_slot(), pytest.raises(slots.TrainingBusy):
        experiments.start(steps=256, seed=42)
    assert not (tmp_path / "experiments").exists()
    run = experiments.start(steps=256, seed=42, name="SDK", cpu_threads=1)
    saved = json.loads((tmp_path / "experiments" / run["id"] / "configuration.json").read_text())
    assert saved["algo"] == "ppo" and saved["seed"] == 42 and saved["goal_task"]
    assert experiments.status(run["id"])["display_name"] == "SDK"
    assert experiments.control(run["id"], "pause")["status"] == "pausing"
