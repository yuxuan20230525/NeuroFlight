from hashlib import sha256
import json
from math import exp
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from neuroflight.envs.hover import HoverEnv
from neuroflight.training.managed import _PolicyWarmupSAC, _model, train_managed
from neuroflight.training.managed_config import (
    LEGACY_CONFIG_VERSION, RETARGET_CONFIG_VERSION, effective_target_position,
    freeze_config, freeze_retarget_config, resolve_frozen_configuration,
)


def _manifest(run_dir, checkpoint):
    return json.loads((run_dir / checkpoint["path"] / "manifest.json").read_text())


def _state(run_dir, checkpoint, name="policy.pth"):
    with ZipFile(run_dir / checkpoint["path"] / "model.zip") as archive, archive.open(name) as raw:
        return torch.load(raw, map_location="cpu", weights_only=True)


def _pending(source_dir, source_config, source):
    return {"source_dir": source_dir, "source_config": source_config, "source_run_id": "source",
            "estimated_checkpoint": source["checkpoint"]["path"], "estimated_step": source["step"]}


def _fingerprint(directory):
    return {path.relative_to(directory): sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def _event(events, kind):
    return next(event for event in events if event["type"] == kind)


def _fresh_policy(config, policy_seed):
    with HoverEnv(configuration=resolve_frozen_configuration(config),
                  target_position_m=effective_target_position(config)) as environment:
        return _model(config, environment, policy_seed).policy.state_dict()


def test_ppo_new_target_loads_actor_from_legacy_checkpoint_and_starts_at_zero(tmp_path):
    source_dir, target_dir = tmp_path / "source", tmp_path / "target"
    source_config = freeze_config(algo="ppo", steps=512, seed=42, checkpoint_interval=256)
    source_config["format_version"] = LEGACY_CONFIG_VERSION
    del source_config["target_position_m"]
    source_events = []
    source = train_managed(source_dir, source_config, attempt_id=1, resume=False,
                           emit=source_events.append, stop_requested=lambda: False)
    expected = _event(source_events, "checkpoint")
    legacy_path = source_dir / expected["path"] / "manifest.json"
    legacy_manifest = json.loads(legacy_path.read_text())
    legacy_manifest.pop("target_position_m")
    legacy_path.write_text(json.dumps(legacy_manifest))
    (source_dir / source["checkpoint"]["path"] / "model.zip").write_bytes(b"corrupted source checkpoint")
    source_fingerprint = _fingerprint(source_dir)

    config = freeze_retarget_config(source_config, steps=256, target_position_m=[0, 0, 1.4])
    assert config["format_version"] == RETARGET_CONFIG_VERSION
    assert config["scene"] == source_config["scene"]
    events = []
    result = train_managed(target_dir, config, attempt_id=1, resume=False, emit=events.append,
                           retarget=_pending(source_dir, source_config, source), stop_requested=lambda: False)
    ready = _event(events, "retarget_ready")
    assert ready["origin"] == {"source_run_id": "source", "source_checkpoint": expected["path"], "source_step": 256,
                               "source_target_position_m": [0, 0, 1], "target_position_m": [0, 0, 1.4]}
    assert "SHA-256" in ready["warning"] and expected["path"] in ready["warning"]
    assert _fingerprint(source_dir) == source_fingerprint
    baseline = ready["checkpoint"]
    manifest = _manifest(target_dir, baseline)
    assert manifest["step"] == manifest["updates"] == manifest["episode_count"] == 0
    assert manifest["retarget"] == ready["origin"]
    assert manifest["target_position_m"] == [0, 0, 1.4]
    progress = [event for event in events if event["type"] == "progress"]
    assert [event["step"] for event in progress] == [0, 256]
    assert result["step"] == result["target_steps"] == 256 and result["updates"] > 0

    loaded, original, trained = (_state(path, checkpoint) for path, checkpoint in (
        (target_dir, baseline), (source_dir, expected), (target_dir, result["checkpoint"]),
    ))
    fresh = _fresh_policy(config, progress[0]["policy_seed"])
    actor = {key for key in loaded if key == "log_std" or key.startswith(("mlp_extractor.policy_net.", "action_net."))}
    assert all(torch.equal(loaded[key], original[key]) for key in actor)
    assert any(not torch.equal(loaded[key], trained[key]) for key in actor)
    assert all(torch.equal(loaded[key], fresh[key]) for key in loaded.keys() - actor)
    assert any(not torch.equal(loaded[key], original[key]) for key in loaded.keys() - actor)
    assert not _state(target_dir, baseline, "policy.optimizer.pth")["state"]
    assert _state(source_dir, expected, "policy.optimizer.pth")["state"]

    with HoverEnv(configuration=resolve_frozen_configuration(config), target_position_m=(0, 0, 1.4)) as environment:
        observation, info = environment.reset(options={"nominal": True})
        assert info["position_world"] == pytest.approx((0, 0, 1))
        assert observation[2] == pytest.approx(-0.4)
        assert info["position_error_m"] == pytest.approx(0.4)
        _, reward, *_ = environment.step(np.zeros(4, dtype=np.float32))
        assert reward == pytest.approx(exp(-0.16))
        probe = np.stack((observation, np.zeros(17, dtype=np.float32)))
        model = _model(config, environment, 1)
        model.policy.load_state_dict(original)
        beforehand, _ = model.predict(probe, deterministic=True)
        model.policy.load_state_dict(loaded)
        afterward, _ = model.predict(probe, deterministic=True)
        np.testing.assert_array_equal(afterward, beforehand)


def test_sac_new_target_uses_actor_during_warmup_and_preserves_its_own_replay_on_resume(tmp_path, monkeypatch):
    source_dir, target_dir = tmp_path / "source", tmp_path / "target"
    source_config = freeze_config(algo="sac", steps=384, seed=13, checkpoint_interval=128, buffer_size=512)
    source_events = []
    source = train_managed(source_dir, source_config, attempt_id=1, resume=False,
                           emit=source_events.append, stop_requested=lambda: False)
    expected = next(event for event in source_events if event["type"] == "checkpoint" and event["step"] == 256)
    with (source_dir / source["checkpoint"]["path"] / "replay.npz").open("ab") as damaged:
        damaged.write(b"corrupted source replay")
    config = freeze_retarget_config(source_config, steps=129, target_position_m=(0, 0, 1.4))
    assert config["sac_warmup_action_source"] == "policy"
    assert config["hyperparameters"]["learning_starts"] == 128

    predictions = []
    original_predict = _PolicyWarmupSAC.predict

    def predict(model, observation, *args, **kwargs):
        output = original_predict(model, observation, *args, **kwargs)
        if kwargs.get("deterministic") is False:
            predictions.append((model.num_timesteps, model._n_updates, observation.copy(), output[0].copy()))
        return output

    monkeypatch.setattr(_PolicyWarmupSAC, "predict", predict)
    events = []
    warmup = train_managed(target_dir, config, attempt_id=1, resume=False, emit=events.append,
                           retarget=_pending(source_dir, source_config, source),
                           stop_requested=lambda: any(event.get("step") == 128 for event in events))
    ready = _event(events, "retarget_ready")
    assert ready["origin"]["source_checkpoint"] == expected["path"]
    assert ready["origin"]["source_step"] == 256
    baseline = ready["checkpoint"]
    baseline_manifest = _manifest(target_dir, baseline)
    warmup_manifest = _manifest(target_dir, warmup["checkpoint"])
    assert baseline_manifest["replay"] == {"capacity": 512, "pos": 0, "rows": 0, "full": False}
    assert baseline_manifest["log_entropy_coefficient"] == 0
    assert warmup_manifest["step"] == 128 and warmup_manifest["updates"] == 0
    assert warmup_manifest["replay"]["rows"] == 128
    assert len(predictions) == 128 and all(step == index and updates == 0
                                           for index, (step, updates, *_rest) in enumerate(predictions))
    original, loaded = _state(source_dir, expected), _state(target_dir, baseline)
    first_progress = _event(events, "progress")
    fresh = _fresh_policy(config, first_progress["policy_seed"])
    actor = {key for key in loaded if key.startswith("actor.")}
    assert all(torch.equal(loaded[key], original[key]) for key in actor)
    assert all(torch.equal(loaded[key], fresh[key]) for key in loaded.keys() - actor)
    assert all(torch.equal(loaded[key], loaded[key.replace("critic_target.", "critic.")])
               for key in loaded if key.startswith("critic_target."))
    assert _manifest(source_dir, expected)["log_entropy_coefficient"] != 0
    for name in ("actor.optimizer.pth", "critic.optimizer.pth", "ent_coef_optimizer.pth"):
        assert not _state(target_dir, baseline, name)["state"]
        assert _state(source_dir, expected, name)["state"]
    with HoverEnv(configuration=resolve_frozen_configuration(config), target_position_m=(0, 0, 1.4)) as environment:
        probe, _ = environment.reset(options={"nominal": True})
        model = _model(config, environment, 1)
        model.policy.load_state_dict(original)
        source_action, _ = model.predict(probe, deterministic=True)
        model.policy.load_state_dict(loaded)
        initial_action, _ = model.predict(probe, deterministic=True)
        np.testing.assert_array_equal(initial_action, source_action)

    replay_path = target_dir / warmup["checkpoint"]["path"] / "replay.npz"
    with np.load(replay_path, allow_pickle=False) as replay:
        np.testing.assert_allclose(replay["observations"][0], predictions[0][2])
        np.testing.assert_allclose(replay["actions"][0], predictions[0][3], atol=1e-7)
        assert replay["observations"][0, 0, 2] == pytest.approx(-0.4, abs=0.05)
        obs, act = replay["next_observations"][0, 0], replay["actions"][0, 0]
        assert not replay["dones"][0, 0]
        cost = (sum(obs[:3] ** 2) + 0.1 * sum(obs[7:10] ** 2) + 0.2 * sum(obs[3:5] ** 2)
                + 0.01 * sum(obs[10:13] ** 2) + 0.01 * np.mean(act ** 2))
        assert replay["rewards"][0, 0] == pytest.approx(exp(-cost))

    resumed = []
    result = train_managed(target_dir, config, attempt_id=2, resume=True, emit=resumed.append,
                           stop_requested=lambda: False)
    assert _event(resumed, "restored")["step"] == 128
    assert result["step"] == 129 and result["updates"] > 0
    new_manifest = _manifest(target_dir, result["checkpoint"])
    assert new_manifest["target_position_m"] == [0, 0, 1.4]
    assert new_manifest["replay"]["rows"] == 129
    assert new_manifest["log_entropy_coefficient"] != 0
    with (np.load(replay_path, allow_pickle=False) as old,
          np.load(target_dir / result["checkpoint"]["path"] / "replay.npz", allow_pickle=False) as new):
        for name in old.files:
            np.testing.assert_array_equal(old[name], new[name][:128])

    continued_events = []
    continued = train_managed(tmp_path / "continued", config, attempt_id=1, resume=False,
                              continuation={**_pending(target_dir, config, result), "additional_steps": 1},
                              emit=continued_events.append, stop_requested=lambda: False)
    continued_ready = _event(continued_events, "continuation_ready")
    assert continued_ready["config"]["sac_warmup_action_source"] == "policy"
    assert continued_ready["origin"]["source_step"] == 129
    assert continued["step"] == 130 and continued["updates"] > result["updates"]


@pytest.mark.parametrize("damage_child", [False, True])
def test_pending_retarget_recovers_valid_baseline_or_restarts_cleanly(tmp_path, damage_child):
    source_dir, target_dir = tmp_path / "source", tmp_path / "target"
    source_config = freeze_config(algo="sac", steps=129, seed=37, checkpoint_interval=128, buffer_size=192)
    source = train_managed(source_dir, source_config, attempt_id=1, resume=False,
                           emit=lambda _event: None, stop_requested=lambda: False)
    config = freeze_retarget_config(source_config, steps=1, target_position_m=(0, 0, 1.4))
    pending = _pending(source_dir, source_config, source)
    prepared = []

    def interrupt(event):
        if event["type"] == "retarget_ready":
            prepared.append(event)
            raise RuntimeError("mock interrupted startup")

    with pytest.raises(RuntimeError, match="mock interrupted startup"):
        train_managed(target_dir, config, attempt_id=1, resume=False, emit=interrupt,
                      retarget=pending, stop_requested=lambda: False)
    first_checkpoint = prepared[0]["checkpoint"]
    if damage_child:
        (target_dir / first_checkpoint["path"] / "replay.npz").write_bytes(b"bad child replay")
    else:
        for file in source_dir.rglob("model.zip"):
            file.unlink()

    events = []
    final = train_managed(target_dir, config, attempt_id=2, resume=True, emit=events.append,
                          retarget=pending, stop_requested=lambda: False)
    checkpoint = _event(events, "retarget_ready")["checkpoint"]
    assert checkpoint["step"] == 0 and final["step"] == 1
    if damage_child:
        assert checkpoint["attempt_id"] == 2
        assert _event(events, "invalid_checkpoint")["path"] == first_checkpoint["path"]
        fresh = _fresh_policy(config, _event(events, "progress")["policy_seed"])
        recovered = _state(target_dir, checkpoint)
        assert all(torch.equal(recovered[key], fresh[key]) for key in recovered if not key.startswith("actor."))
    else:
        assert checkpoint["path"] == first_checkpoint["path"]


def test_retarget_rejects_equal_or_invalid_target_and_preserves_steps_contract():
    source = freeze_config(algo="ppo", steps=512, seed=9, checkpoint_interval=256)
    for steps, target, message in ((256, (0, 0, 1), "experiment continue"),
                                   (256, (0, 0, 0), "水平离地"),
                                   (256, (0, 0, 5), "超出仿真边界"),
                                   (1, (0, 0, 1.4), "256")):
        with pytest.raises(ValueError, match=message):
            freeze_retarget_config(source, steps=steps, target_position_m=target)
