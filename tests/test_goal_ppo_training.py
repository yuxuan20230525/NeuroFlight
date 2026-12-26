from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal import GoalConditionedEnv
from neuroflight.training.checkpoints import config_sha256
from neuroflight.training.managed import _training_threads, train_managed
from neuroflight.training.managed_config import (
    effective_episode_steps, freeze_config, freeze_goal_transfer_config, resolve_frozen_configuration, training_seeds,
)


def state(directory, entry="policy.pth"):
    with ZipFile(directory / "model.zip") as archive, archive.open(entry) as stream:
        return torch.load(stream, map_location="cpu", weights_only=True)


def manifest(directory):
    return json.loads((directory / "manifest.json").read_text())


def digest(directory):
    return {path.relative_to(directory): sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def test_ppo_bootstraps_a_real_goal_timeout_only():
    class ProbeEnv(GoalConditionedEnv):
        def __init__(self, crash):
            super().__init__(configuration=resolve_pair(), task={
                "max_episode_steps": 1, "arrival": {"hold_s": 0.02},
            })
            self.crash = crash
            self.outcomes = []

        def reset(self, **options):
            observation, info = super().reset(**options)
            if self.crash:
                self._sim.reset(position=(3.1, 0.0, 1.0))
            return observation, info

        def step(self, action):
            outcome = super().step(action)
            self.outcomes.append(outcome[1:4])
            return outcome

    probe, crash = ProbeEnv(False), ProbeEnv(True)
    vec = DummyVecEnv([lambda: probe, lambda: crash])
    with _training_threads(1):
        try:
            ppo = PPO("MlpPolicy", vec, n_steps=2, batch_size=2, seed=21, device="cpu")
            ppo.policy.predict_values = lambda observation: torch.full((len(observation), 1), 2.0)
            ppo.learn(4)
            assert all(not terminated and truncated for _, terminated, truncated in probe.outcomes)
            assert all(terminated and not truncated for _, terminated, truncated in crash.outcomes)
            expected = [reward + ppo.gamma * 2 for reward, _, _ in probe.outcomes]
            np.testing.assert_allclose(ppo.rollout_buffer.rewards[:, 0], expected, rtol=1e-6)
            np.testing.assert_array_equal(ppo.rollout_buffer.rewards[:, 1], [-1, -1])
        finally:
            vec.close()


def test_goal_checkpoint_defaults_pause_resume_and_optimization(tmp_path):
    config = freeze_config(algo="ppo", steps=768, seed=19, checkpoint_interval=256, cpu_threads=1, goal_task={})
    old = freeze_config(algo="ppo", steps=768, seed=19, checkpoint_interval=256)
    assert effective_episode_steps(old) == 250 and effective_episode_steps(config) == 500
    assert config["episode_timing"] == {"control_hz": 50.0, "control_period_s": 0.02, "nominal_duration_s": 10.0}
    assert config["hyperparameters"]["n_steps"] == 256 and config["hyperparameters"]["batch_size"] == 64
    assert config["contract"]["observation_contract_version"] != old["contract"]["observation_contract_version"]
    assert config["contract"]["action_contract_version"] == old["contract"]["action_contract_version"]
    resolve_frozen_configuration(old)
    with pytest.raises(ValueError, match="冻结配置"):
        resolve_frozen_configuration({**config, "contract": old["contract"]})

    events = []
    first = train_managed(tmp_path, config, attempt_id=1, resume=False, emit=events.append,
                          stop_requested=lambda: any(e["type"] == "progress" and e["step"] == 256 for e in events))
    initial = tmp_path / "checkpoints/00000001-000000000000"
    pause = tmp_path / first["checkpoint"]["path"]
    assert first["step"] == 256
    assert state(initial, "policy.optimizer.pth")["state"] == {}
    assert state(pause, "policy.optimizer.pth")["state"]
    pause_data = manifest(pause)

    final_events = []
    last = train_managed(tmp_path, config, attempt_id=2, resume=True, emit=final_events.append,
                         stop_requested=lambda: False)
    final = tmp_path / last["checkpoint"]["path"]
    assert final_events[0]["type"] == "restored" and final_events[0]["path"] == first["checkpoint"]["path"]
    first_progress = next(event for event in final_events if event["type"] == "progress")
    assert first_progress["curriculum_state"] == pause_data["curriculum_state"]
    final_data = manifest(final)
    assert last["step"] == 768 and final_data["updates"] > pause_data["updates"] > 0
    assert final_data["config_sha256"] == config_sha256(config)
    assert final_data["rng_seeds"] == {"main_seed": 19, **training_seeds(19, 2)}
    assert final_data["config"]["goal_task"]["normalization"] == config["goal_task"]["normalization"]
    before, after = state(initial), state(final)
    for prefix in ("mlp_extractor.policy_net.", "mlp_extractor.value_net."):
        assert any(not torch.equal(weights, after[name]) for name, weights in before.items() if name.startswith(prefix))
    assert all(torch.isfinite(weights).all() for weights in after.values())


def test_transfer_is_actor_only_and_preserves_old_checkpoints(tmp_path):
    old_path, new_path = tmp_path / "old", tmp_path / "goal"
    config = freeze_config(algo="ppo", steps=256, seed=7, checkpoint_interval=256, cpu_threads=1)
    old = train_managed(old_path, config, attempt_id=1, resume=False, emit=lambda _: None, stop_requested=lambda: False)
    old_checkpoint = old["checkpoint"]["path"]
    before = digest(old_path)
    migrated = freeze_goal_transfer_config(config, steps=256, seed=8, goal_task={})
    events = []
    train_managed(
        new_path, migrated, attempt_id=1, resume=False, emit=events.append, stop_requested=lambda: False,
        retarget={"source_run_id": "old", "source_dir": old_path, "source_config": config,
                  "estimated_step": 256, "estimated_checkpoint": old_checkpoint},
    )
    first = new_path / "checkpoints/00000001-000000000000"
    old_state, migrated_state = state(old_path / old_checkpoint), state(first)
    layer = "mlp_extractor.policy_net.0.weight"
    torch.testing.assert_close(old_state[layer][:, :3], -migrated_state[layer][:, :3])
    torch.testing.assert_close(old_state[layer][:, 3:], migrated_state[layer][:, 3:])
    for key in ("action_net.weight", "action_net.bias", "log_std"):
        torch.testing.assert_close(old_state[key], migrated_state[key], atol=0, rtol=0)
    assert not torch.equal(old_state["value_net.weight"], migrated_state["value_net.weight"])
    assert state(first, "policy.optimizer.pth")["state"] == {}
    provenance = manifest(first)["retarget"]
    assert provenance["source_step"] == 256 and provenance["source_checkpoint"] == old_checkpoint
    assert migrated["actor_initialization"] == "legacy_ppo_actor" and digest(old_path) == before
