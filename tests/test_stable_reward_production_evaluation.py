"""Check the frozen PPO v2 recipe's official evaluator against its learner input."""

from contextlib import closing
from hashlib import sha256

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.training import goal_v2_evaluation
from neuroflight.training.checkpoints import publish_checkpoint
from neuroflight.training.managed import _training_threads
from neuroflight.training.managed_config import (
    STABLE_ARRIVAL_PPO_RECIPE, freeze_config, freeze_fork_config, resolve_frozen_configuration,
)
from neuroflight.training.stable_reward_split_credit import (
    UNDISCOUNTED_SPLIT_BONUS_CREDIT, SplitBonusMonitor, SplitBonusPPO,
)
from neuroflight.training.stable_reward_taper_monitor import StateFeedbackMonitor, taper_policy_observation
from neuroflight.training.stable_reward_target_frame import transform_observation


def test_recipe_evaluation_presents_frozen_inputs_to_a_real_restored_policy(tmp_path, monkeypatch):
    source = freeze_config(algo="ppo", steps=1024, seed=42, goal_task_v2={"max_episode_steps": 8,
                           "success": {"hold_s": .04}, "scoring": {}})
    config = freeze_fork_config(source, steps=1024, seed=419,
                                changes={"ppo_training_recipe": STABLE_ARRIVAL_PPO_RECIPE})
    resolved = resolve_frozen_configuration(config)
    task = config["goal_task_v2"]
    with closing(DummyVecEnv([lambda: SplitBonusMonitor(
        StateFeedbackMonitor(PositionYawEnv(configuration=resolved, task=task)), UNDISCOUNTED_SPLIT_BONUS_CREDIT,
    )])) as vec_env, _training_threads(1):
        model = SplitBonusPPO(config["policy"], vec_env, split_credit=UNDISCOUNTED_SPLIT_BONUS_CREDIT,
                              seed=419, device="cpu", policy_kwargs={"net_arch": config["net_arch"]},
                              **config["hyperparameters"])
        checkpoint = publish_checkpoint(tmp_path, config, model, 1, 0)
    model_file = tmp_path / checkpoint["path"] / "model.zip"
    before = sha256(model_file.read_bytes()).hexdigest()

    witness = {}
    counts = {"predictions": 0, "tapered_predictions": 0}

    class ObservedEnvironment(PositionYawEnv):
        def reset(self, **kwargs):
            observation, info = super().reset(**kwargs)
            witness.update(raw=observation, target_yaw=info["target_yaw_rad"])
            return observation, info

        def step(self, action):
            result = super().step(action)
            witness["raw"] = result[0]
            return result

    original_model = goal_v2_evaluation._model

    def verified_model(frozen, env, seed, *, inference):
        assert inference and frozen is config
        model = original_model(frozen, env, seed, inference=inference)
        original_predict = model.predict

        def observed_predict(observation, *, deterministic):
            raw = witness["raw"]
            framed = transform_observation(raw, witness["target_yaw"])
            expected = taper_policy_observation(framed)
            np.testing.assert_array_equal(observation, expected)
            counts["predictions"] += 1
            counts["tapered_predictions"] += int(not np.array_equal(expected[10:12], framed[10:12]))
            return original_predict(observation, deterministic=deterministic)

        model.predict = observed_predict
        return model

    monkeypatch.setattr(goal_v2_evaluation, "PositionYawEnv", ObservedEnvironment)
    monkeypatch.setattr(goal_v2_evaluation, "_model", verified_model)
    report = goal_v2_evaluation.evaluate_goal_v2_run(tmp_path, config, seeds=[1001])
    assert report["ppo_training_recipe"] == STABLE_ARRIVAL_PPO_RECIPE
    assert report["checkpoint"]["model_sha256"] == before == sha256(model_file.read_bytes()).hexdigest()
    assert report["reward_scoring"] == config["reward_scoring"]
    assert len(report["episodes"]) == 32
    assert counts["predictions"] == sum(episode["length"] for episode in report["episodes"])
    assert counts["tapered_predictions"] > 0
    for episode in report["episodes"]:
        assert episode["return"] == pytest.approx(
            episode["base_return"] + episode["early_arrival_bonus"] + episode["sustained_hover_bonus"],
        )
