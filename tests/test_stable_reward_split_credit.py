"""Exercise research terminal bonus credit without optimizer updates."""

from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.training.checkpoints import publish_checkpoint, restore_latest, verify_fork_checkpoint
from neuroflight.training.managed import _EpisodeMonitor, _model, _training_threads
from neuroflight.training.managed_config import (
    STABLE_ARRIVAL_PPO_RECIPE, freeze_config, freeze_fork_config, resolve_frozen_configuration,
)
from neuroflight.training.stable_reward_taper_monitor import StateFeedbackMonitor
from scripts.stable_reward_scheduled_ppo import ScheduledPPO
from scripts.stable_reward_split_credit import (
    SPLIT_BONUS_CREDIT,
    UNDISCOUNTED_SPLIT_BONUS_CREDIT,
    BonusContext,
    BonusTransition,
    BonusValueEstimator,
    SplitBonusMonitor,
    SplitBonusPPO,
    bonus_advantages,
)


def context(decision, streak=0, first_start=None):
    return BonusContext(decision, streak, first_start, .005, .0004)


def test_estimator_uses_causal_streak_and_safely_bounds_possible_payout():
    estimator = BonusValueEstimator(500, 50, 5.0, 10.0)
    promising = context(450, 100, 350)
    weak = context(450, 0, None)
    assert estimator.predict(promising, .99) == 0
    for _ in range(64):
        estimator.fit_completed([promising], 4.5)
        estimator.fit_completed([weak], 0)
    assert 0 < estimator.predict(weak, .99) < estimator.predict(promising, .99) <= .99**49 * 4.5
    assert estimator.predict(context(480, 1, 300), .99) == 0
    assert estimator.predict(context(500, 200, 300), .99) == 0

    restored = BonusValueEstimator(500, 50, 5.0, 10.0)
    restored.restore(json.loads(json.dumps(estimator.snapshot(), allow_nan=False)))
    assert restored.snapshot() == estimator.snapshot()
    assert restored.predict(promising, .99) == estimator.predict(promising, .99)


def test_ending_stops_bonus_continuation_but_unfinished_rollout_bootstraps():
    class FixedValue:
        def predict(self, state, gamma):
            return 1.0 + state.decision

    transitions = [
        BonusTransition(context(0), 0, False),
        BonusTransition(context(1), 3, True),
        BonusTransition(context(0), 0, True),
        BonusTransition(context(0), 0, False),
    ]
    values = bonus_advantages(transitions, context(1), FixedValue(), .9)
    np.testing.assert_allclose(values, [1.7, 1.0, -1.0, .8], rtol=1e-7)


@pytest.mark.parametrize("invalid", [True, 1, .99])
def test_undiscounted_spec_requires_the_exact_frozen_discount(invalid):
    altered = {**UNDISCOUNTED_SPLIT_BONUS_CREDIT, "bonus_gamma": invalid}
    with pytest.raises(ValueError, match="Unknown finite-horizon split bonus configuration"):
        BonusValueEstimator(500, 50, 5.0, 10.0, spec=altered)


def collect(*, split, bonus, split_credit=SPLIT_BONUS_CREDIT, archive=None):
    config = resolve_pair()
    scoring = {"early_arrival_max": 5.0 if bonus else 0.0, "sustained_hover_max": 10.0 if bonus else 0.0}
    task = {"max_episode_steps": 4, "success": {"hold_s": .02}, "scoring": scoring}
    monitor = _EpisodeMonitor(PositionYawEnv(configuration=config, task=task))
    wrapper = SplitBonusMonitor(monitor, spec=split_credit) if split else monitor
    algorithm = SplitBonusPPO if split else ScheduledPPO
    options = {"split_credit": split_credit} if split else {}
    with _training_threads(1), closing(DummyVecEnv([lambda: wrapper])) as env:
        model = algorithm("MlpPolicy", env, n_steps=6, batch_size=2, n_epochs=1, seed=42, device="cpu",
                          gamma=.99, gae_lambda=1.0, **options)
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
            model.policy.log_std.fill_(-8.)
            model.policy.value_net.weight.zero_()
            model.policy.value_net.bias.fill_(.25)
        env.set_options({"initial_position_m": [0., 0., 1.], "target_position_m": [0., 0., 1.],
                         "target_yaw_rad": config.scene["initial_rpy_rad"][2],
                         "initial_linear_velocity_world_m_s": [0., 0., 0.]})
        _, callback = model._setup_learn(12, reset_num_timesteps=False)
        buffer = model.rollout_buffer
        assert model.collect_rollouts(env, callback, buffer, 6)
        saved = {name: getattr(buffer, name).copy() for name in (
            "actions", "observations", "rewards", "advantages", "returns", "log_probs", "exploration_scales"
        )}
        saved["official"] = [row["reward"] for row in monitor.reward_trace]
        if split and bonus:
            assert model._split_metrics["split_bonus_fit_episodes_before_rollout"] == 0
            assert model._split_metrics["split_bonus_rollout_bootstrap"] == 0
            assert model.split_credit_state["completed_episodes"] == 1
            if archive is not None:
                model.save(archive)
                with ZipFile(archive) as package:
                    assert {name for name in package.namelist() if name.endswith(".pth")} == {
                        "policy.pth", "policy.optimizer.pth", "pytorch_variables.pth"
                    }
                    metadata = json.loads(package.read("data"))
                    assert metadata["split_credit_state"] == model.split_credit_state
                    assert metadata["split_credit_spec"] == split_credit
                loaded = SplitBonusPPO.load(archive, device="cpu")
                assert loaded.split_credit_state == model.split_credit_state
                assert loaded.split_credit_spec == split_credit
                assert loaded.gamma == .99
                assert loaded._split_restore_pending
            assert model.collect_rollouts(env, callback, buffer, 6)
            assert model._split_metrics["split_bonus_fit_episodes_before_rollout"] == 1

            previous_fit = BonusValueEstimator(4, 1, 5.0, 10.0, spec=split_credit)
            previous_fit.restore(model.split_credit_state)
            assert model.collect_rollouts(env, callback, buffer, 6)
            assert wrapper.context.decision == 2
            expected_bootstrap = previous_fit.predict(wrapper.context, split_credit.get("bonus_gamma", .99))
            assert expected_bootstrap > 0
            assert model._split_metrics["split_bonus_rollout_bootstrap"] == expected_bootstrap
    return saved


@pytest.mark.parametrize("split_credit", [SPLIT_BONUS_CREDIT, UNDISCOUNTED_SPLIT_BONUS_CREDIT])
def test_no_bonus_split_rollout_is_byte_identical_to_scheduled_ppo(split_credit):
    original = collect(split=False, bonus=False)
    split = collect(split=True, bonus=False, split_credit=split_credit)
    assert split["official"] == original["official"]
    for name in original.keys() - {"official"}:
        np.testing.assert_array_equal(split[name], original[name], err_msg=name)


@pytest.mark.parametrize("split_credit, bonus_gamma", [
    (SPLIT_BONUS_CREDIT, .99),
    (UNDISCOUNTED_SPLIT_BONUS_CREDIT, 1.),
])
def test_real_direct_bonus_preserves_scoring_and_base_timeout_value(tmp_path, split_credit, bonus_gamma):
    original = collect(split=False, bonus=False)
    split = collect(split=True, bonus=True, split_credit=split_credit, archive=tmp_path / "split.zip")
    expected = np.zeros_like(original["advantages"])
    expected[:4, 0] = 15. * (bonus_gamma ** np.arange(3, -1, -1))
    for name in ("actions", "observations", "log_probs", "exploration_scales"):
        np.testing.assert_array_equal(split[name], original[name], err_msg=name)
    np.testing.assert_allclose(split["rewards"], original["rewards"], atol=2e-6)
    assert split["rewards"][3, 0] == pytest.approx(1 + .99 * .25, abs=2e-6)
    np.testing.assert_allclose(split["returns"], original["returns"], atol=2e-6)
    np.testing.assert_allclose(split["advantages"] - original["advantages"], expected, atol=2e-6)
    assert split["official"][3] - original["official"][3] == pytest.approx(15.)


def test_managed_recipe_checkpoints_validate_the_json_credit_state(tmp_path):
    source = freeze_config(algo="ppo", steps=4096, seed=3, goal_task_v2={"scoring": {}})
    config = freeze_fork_config(source, steps=4096, seed=5, changes={"ppo_training_recipe": STABLE_ARRIVAL_PPO_RECIPE})
    resolved = resolve_frozen_configuration(config)

    def environment():
        return PositionYawEnv(configuration=resolved, task=config["goal_task_v2"])

    def make_training_env():
        return SplitBonusMonitor(StateFeedbackMonitor(environment()), UNDISCOUNTED_SPLIT_BONUS_CREDIT)

    def unexpected_warning(path, message):
        pytest.fail(f"{path}: {message}")

    with (_training_threads(1), closing(DummyVecEnv([make_training_env])) as learner_env,
          closing(environment()) as evaluation_env):
        learner = _model(config, learner_env, 5)
        checkpoint = publish_checkpoint(tmp_path, config, learner, 1, 0)
        checkpoint_id = checkpoint["checkpoint_id"]
        evaluator = _model(config, evaluation_env, 5, inference=True)
        assert restore_latest(tmp_path, config, evaluator, unexpected_warning, checkpoint_id=checkpoint_id) == checkpoint

        ordinary = _model(source, evaluation_env, 5)
        with pytest.raises(ValueError, match="冻结的稳定到达训练方案"):
            restore_latest(tmp_path, config, ordinary, unexpected_warning, checkpoint_id=checkpoint_id)

        run_path = tmp_path / checkpoint["path"]
        model_path = run_path / "model.zip"
        with ZipFile(model_path) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
        metadata = json.loads(entries["data"])
        metadata["split_credit_spec"]["bonus_gamma"] = .99
        entries["data"] = json.dumps(metadata).encode()
        buffer = BytesIO()
        with ZipFile(buffer, "w") as invalid_zip:
            for name, content in entries.items():
                invalid_zip.writestr(name, content)
        payload = buffer.getvalue()
        model_path.write_bytes(payload)
        manifest_path = run_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"]["model.zip"] = {"bytes": len(payload), "sha256": sha256(payload).hexdigest()}
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="终局奖励估值记录"):
            verify_fork_checkpoint(tmp_path, config, checkpoint_id)
