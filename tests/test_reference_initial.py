"""Verify that the 19D hover checkpoint initializes only the 30D Actor."""

from contextlib import closing
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.training.checkpoints import publish_checkpoint
from neuroflight.training.managed import _model
from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration
from neuroflight.training.reference_ablation_env import ReferenceAblationEnv, ReferenceAblationPolicy
from neuroflight.training.reference_initial import prepare_hover_actor, restore_actor


def configuration(task):
    return freeze_config(algo="ppo", steps=2048, seed=42, goal_task_v2=new_v2_task(task, algo="ppo"))


@pytest.fixture
def migrants(tmp_path):
    source = configuration({"precision": {}})
    target = configuration({"unified": {}})
    env_options = {"task": target["goal_task_v2"], "configuration": resolve_frozen_configuration(target)}
    target["contract"]["observation_dimensions"] = 30
    target["reference_observation_version"] = "planned-reference-v1"
    run_dir = tmp_path / "20261214T113824Z-ppo-ca9e80f6bf"
    run_dir.mkdir()
    with (
        closing(PositionYawEnv(configuration=resolve_frozen_configuration(source), task=source["goal_task_v2"])) as env,
        closing(ReferenceAblationEnv(**env_options, dimensions=30)) as expanded,
    ):
        old = _model(source, env, 42)
        with torch.no_grad():
            old.policy.action_net.bias.copy_(torch.tensor([.19, -.2, .3, -.11]))
            old.policy.log_std.add_(.2)
            old.policy.value_net.bias.add_(.4)
        # A nonempty source optimizer should have no effect on the target optimizer.
        old.policy.optimizer.state[old.policy.action_net.weight]["step"] = torch.tensor(99.0)
        checkpoint = publish_checkpoint(run_dir, source, old, 1, 0)
        old_policy = old.policy
        new = PPO(
            ReferenceAblationPolicy, expanded, seed=42, device="cpu",
            policy_kwargs={
                "net_arch": [64, 32],
                "criteria": old_policy.criteria,
                "noise": old_policy.noise,
                "trim_ratios": old_policy.trim_ratios,
                "motion": target["goal_task_v2"]["trajectory"]["motion"],
            },
        )
        yield run_dir, source, target, checkpoint, old, new, expanded


def test_verified_migration_preserves_action_and_fresh_learner(migrants):
    run_dir, source, target, checkpoint, old, new, expanded = migrants
    origin, raw = prepare_hover_actor(run_dir, source, checkpoint["checkpoint_id"], target)
    assert origin["actor_sha256"] == sha256(raw).hexdigest()
    before = {key: value.clone() for key, value in new.policy.state_dict().items()}
    restore_actor(new.policy, raw, origin["actor_sha256"])
    after = new.policy.state_dict()
    first = "mlp_extractor.policy_net.0.weight"
    np.testing.assert_array_equal(after[first][:, 19:].detach(), 0.)
    for key in ("log_std", "value_net.bias", "mlp_extractor.value_net.0.weight"):
        torch.testing.assert_close(after[key], before[key], atol=0, rtol=0)
    assert not new.policy.optimizer.state
    obs = np.stack([expanded.reset(seed=23 + index)[0] for index in range(32)])
    obs[:, 19:] = np.random.default_rng(22).normal(size=(len(obs), 11))
    np.testing.assert_allclose(
        new.predict(obs, deterministic=True)[0],
        old.predict(obs[:, :19], deterministic=True)[0],
        atol=1e-5,
        rtol=0,
    )


def test_migration_rejects_bad_hash_and_malformed_actor(migrants):
    run_dir, source, target, checkpoint, _, new, _ = migrants
    with pytest.raises(ValueError, match="来源模型的 SHA-256"):
        prepare_hover_actor(run_dir, source, checkpoint["checkpoint_id"], target, model_sha256="0" * 64)
    origin, raw = prepare_hover_actor(run_dir, source, checkpoint["checkpoint_id"], target)
    with pytest.raises(ValueError, match="哈希"):
        restore_actor(new.policy, raw + b"extra", origin["actor_sha256"])
    with np.load(BytesIO(raw), allow_pickle=False) as loaded:
        weights = {key: loaded[key].copy() for key in loaded.files}
    weights["action_net.weight"] = np.zeros((1, 32), dtype=np.float32)
    output = BytesIO()
    np.savez(output, **weights)
    wrong_shape = output.getvalue()
    before = {key: tensor.clone() for key, tensor in new.policy.state_dict().items()}
    with pytest.raises(ValueError, match="action_net.weight"):
        restore_actor(new.policy, wrong_shape, sha256(wrong_shape).hexdigest())
    for key, value in new.policy.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)


def test_verified_unified_fork_widens_policy_and_value_without_optimizer(tmp_path):
    from neuroflight.training.checkpoints import restore_fork_weights, verify_fork_checkpoint
    from neuroflight.training.managed_config import freeze_fork_config, fork_weights_compatible
    from neuroflight.training.reference_ablation_env import make_position_yaw_environment
    from neuroflight.training.reference_contract import VERSION

    source = configuration({"unified": {}})
    target = freeze_fork_config(source, steps=2048, seed=42, changes={"reference_observation_version": VERSION})
    assert fork_weights_compatible(source, target)
    assert not fork_weights_compatible(target, source)
    assert not fork_weights_compatible(source, {**target, "scene_sha256": "0" * 64})

    def environment(config):
        return make_position_yaw_environment(
            configuration=resolve_frozen_configuration(config), task=config["goal_task_v2"], config=config,
        )

    with closing(environment(source)) as first, closing(environment(target)) as second:
        old = _model(source, first, 42)
        new = _model(target, second, 45)
        old.policy.optimizer.state[old.policy.action_net.weight]["step"] = torch.tensor(99.0)
        checkpoint = publish_checkpoint(tmp_path, source, old, 1, 0)["checkpoint_id"]
        source_hash = verify_fork_checkpoint(tmp_path, source, checkpoint)["model_sha256"]
        restore_fork_weights(tmp_path, source, checkpoint, new, model_sha256=source_hash, target_config=target)
        assert not new.policy.optimizer.state
        for part in ("policy_net", "value_net"):
            name = f"mlp_extractor.{part}.0.weight"
            migrated = new.policy.state_dict()[name]
            torch.testing.assert_close(migrated[:, :23], old.policy.state_dict()[name])
            assert torch.count_nonzero(migrated[:, 23:]) == 0
        obs = np.stack([second.reset(seed=100 + index)[0] for index in range(12)])
        obs[:, 23:] = np.random.default_rng(1).normal(size=(len(obs), 7))
        np.testing.assert_allclose(new.predict(obs, deterministic=True)[0],
                                   old.predict(obs[:, :23], deterministic=True)[0], atol=1e-6, rtol=0)
        with torch.inference_mode():
            torch.testing.assert_close(new.policy.predict_values(torch.from_numpy(obs)),
                                       old.policy.predict_values(torch.from_numpy(obs[:, :23])), atol=1e-6, rtol=0)


def test_reference_fork_seeds_moving_columns_once_and_preserves_hover(tmp_path):
    import json
    from pathlib import Path
    from neuroflight.training import reference_warmstart as warm
    from neuroflight.training.checkpoints import verify_fork_checkpoint
    from neuroflight.training.managed import _fork_baseline
    from neuroflight.training.managed_config import freeze_fork_config
    from neuroflight.training.reference_ablation_env import make_position_yaw_environment

    source = freeze_config(algo="ppo", steps=2048, seed=42, goal_task_v2={"unified": {}},
                           reference_observation_version="planned-reference-v1")
    changes = json.loads((Path(__file__).parents[1]/"configs/reference-recovery-fork.json").read_text())
    target = freeze_fork_config(source, steps=2048, seed=42, inherited_stage="C",
                                changes={"goal_task_v2": changes["goal_task_v2"]})
    warm.validate(source, target, changes["reference_initialization"], "weights")
    for wrong, init in ((source, "fresh"), ({**source, "scene_sha256": "other"}, "weights"),
                        (configuration({"unified": {}}), "weights")):
        with pytest.raises(ValueError):
            warm.validate(wrong, target, warm.VERSION, init)
    assert source["goal_task_v2"]["trajectory"] == target["goal_task_v2"]["trajectory"]
    levels = target["goal_task_v2"]["unified"]["speeds_m_s"]["C"]
    assert [levels[3], levels[-1]] == source["goal_task_v2"]["unified"]["speeds_m_s"]["C"]

    def environment(config):
        return make_position_yaw_environment(
            configuration=resolve_frozen_configuration(config), task=config["goal_task_v2"], config=config)
    parent, child = tmp_path/"parent", tmp_path/"child"
    parent.mkdir()
    child.mkdir()
    with closing(environment(source)) as first, closing(environment(target)) as second:
        old = _model(source, first, 42)
        checkpoint = publish_checkpoint(parent, source, old, 1, 0)["checkpoint_id"]
        saved = verify_fork_checkpoint(parent, source, checkpoint)
        fork = dict(source_dir=parent, source_config=source, source_run_id="parent",
                    source_checkpoint_id=checkpoint, source_model_sha256=saved["model_sha256"],
                    weight_initialization="weights", inherit_curriculum_stage=True, changes=changes)
        def start(attempt):
            def new():
                return _model(target, second, 45)
            return _fork_baseline(child, target, new(), new, attempt, fork, lambda _: None)[0]
        new = start(1)
        recovered = start(2)
        for key, tensor in new.policy.state_dict().items():
            torch.testing.assert_close(recovered.policy.state_dict()[key], tensor, atol=0, rtol=0)
            orig = old.policy.state_dict()[key]
            if key == "mlp_extractor.policy_net.0.weight":
                assert (tensor != orig).any(0).nonzero().flatten().tolist() == [19, 20, 23, 24, 26]
                torch.testing.assert_close(tensor[:, 7:9]+tensor[:, 19:21]+.30*tensor[:, 27:29],
                                           torch.zeros_like(tensor[:, 7:9]), atol=1e-6, rtol=0)
            else:
                torch.testing.assert_close(tensor, orig, atol=0, rtol=0)
        for mission in ("hover", "yaw"):
            obs = second.reset(seed=46, evaluation_yaw_deg=180, mission=(mission, "fixed", 0))[0]
            np.testing.assert_array_equal(new.predict(obs, deterministic=True)[0], old.predict(obs, deterministic=True)[0])
        assert not new.policy.optimizer.state
        assert new.policy.mlp_extractor.policy_net[0].weight.requires_grad
        assert saved == verify_fork_checkpoint(parent, source, checkpoint)


def test_yaw_preview_fork_is_once_only_and_trainable(tmp_path):
    import json
    from pathlib import Path
    from neuroflight.training import reference_warmstart as warm
    from neuroflight.training.checkpoints import verify_fork_checkpoint
    from neuroflight.training.managed import _fork_baseline
    from neuroflight.training.managed_config import freeze_fork_config, fork_weights_compatible
    from neuroflight.training.reference_ablation_env import make_position_yaw_environment
    from neuroflight.training.goal_v2_evaluation import _reference_control_changes

    source = freeze_config(algo="ppo", steps=2048, seed=42, goal_task_v2={"unified": {}},
                           reference_observation_version="planned-reference-v1")
    changes = json.loads((Path(__file__).parents[1]/"configs/yaw-preview-fork.json").read_text())
    target = freeze_fork_config(source, steps=2048, seed=42, inherited_stage="C",
                                changes={k:v for k,v in changes.items() if k != "reference_initialization"})
    assert target["contract"]["yaw_lookahead_s"] == .2
    assert fork_weights_compatible(source, target) and not fork_weights_compatible(target, source)
    for invalid in [target, {**source, "scene_sha256":"changed"}]:
        with pytest.raises(ValueError):
            warm.validate(invalid, target, warm.YAW_VERSION, "weights")
    def env(c):
        return make_position_yaw_environment(configuration=resolve_frozen_configuration(c),
                                             task=c["goal_task_v2"], config=c)
    parent, child = tmp_path/"parent", tmp_path/"child"
    parent.mkdir()
    child.mkdir()
    with closing(env(source)) as original, closing(env(target)) as nxt:
        old = _model(source, original, 42)
        checkpoint = publish_checkpoint(parent, source, old, 1, 0)["checkpoint_id"]
        saved = verify_fork_checkpoint(parent, source, checkpoint)
        fork = dict(source_dir=parent, source_config=source, source_run_id="parent",
                    source_checkpoint_id=checkpoint, source_model_sha256=saved["model_sha256"],
                    weight_initialization="weights", inherit_curriculum_stage=True, changes=changes)
        def model():
            return _model(target, nxt, 45)
        def start(n):
            return _fork_baseline(child, target, model(), model, n, fork, lambda _:None)[0]
        new, recovered = start(1), start(2)
        for key, value in new.policy.state_dict().items():
            torch.testing.assert_close(recovered.policy.state_dict()[key], value, rtol=0, atol=0)
        obs = nxt.reset(seed=123, evaluation_yaw_deg=180, mission=("hover","fixed",0))[0]
        np.testing.assert_allclose(new.predict(obs, deterministic=True)[0],
                                   old.predict(obs[:30], deterministic=True)[0], atol=1e-6)
        obs[30:] = [.03, -.15]
        assert _reference_control_changes(new, obs)["future_yaw"] > 0
        new.policy.get_distribution(torch.from_numpy(obs[None])).distribution.mean.square().sum().backward()
        assert (new.policy.mlp_extractor.policy_net[0].weight.grad[:,30:].abs().sum(0)>0).all()
        assert not new.policy.optimizer.state
        assert saved == verify_fork_checkpoint(parent, source, checkpoint)
