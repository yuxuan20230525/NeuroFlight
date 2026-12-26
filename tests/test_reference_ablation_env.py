from contextlib import closing
from math import sqrt

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from neuroflight.training.managed_config import freeze_config, new_v2_task, resolve_frozen_configuration
from neuroflight.training.precision_policy import HeadingFeatures
from neuroflight.training.reference_ablation_env import (
    ReferenceAblationEnv, ReferenceAblationFeatures, ReferenceAblationPolicy,
)
from neuroflight.training.unified_policy import UnifiedPolicy


@pytest.fixture
def setup():
    task = new_v2_task({"unified": {}}, algo="ppo")
    config = freeze_config(algo="ppo", seed=42, steps=2048, goal_task_v2=task)
    frozen = config["goal_task_v2"]
    panel = {**frozen, "curriculum": {**frozen["curriculum"], "initial_stage": "C", "max_stage": "C"}}
    return {"configuration": resolve_frozen_configuration(config), "task": panel}


@pytest.mark.parametrize("dimensions", [23, 26, 27, 30, 32])
def test_shape_and_production_prefix(setup, dimensions):
    with closing(ReferenceAblationEnv(**setup, dimensions=dimensions)) as env:
        with closing(ReferenceAblationEnv(**setup, dimensions=23)) as baseline:
            options = {"seed": 581030, "evaluation_yaw_deg": 180, "mission": ("race", "independent", 0)}
            obs, info = env.reset(**options)
            reference, base_info = baseline.reset(**options)
            assert info["episode_sample"] == base_info["episode_sample"]
            assert obs.shape == (dimensions,) and obs.dtype == np.float32
            assert env.observation_space.contains(obs)
            np.testing.assert_array_equal(obs[:23], reference)
            action = np.zeros(4, dtype=np.float32)
            result, base_result = env.step(action), baseline.step(action)
            np.testing.assert_array_equal(result[0][:23], base_result[0])
            assert result[1:4] == base_result[1:4]


def test_acceleration_and_future_reference_stop_at_end(setup):
    with closing(ReferenceAblationEnv(**setup, dimensions=30)) as env:
        env.reset(seed=581031, evaluation_yaw_deg=180, mission=("race", "independent", 0))
        route = env.tracking.route
        # Select a real turn, including an angular acceleration in the reference.
        env._decision = route.settle + int(np.argmax(np.abs(np.gradient(route.rates))))
        env._update_reference()
        step = env._decision
        obs = env._observation(env._sim.snapshot())
        p0, p1 = route.at(step)[0], route.at(step + 15)[0]
        v0, v1 = route.at(step - 1)[1], route.at(step + 1)[1]
        w0, w1 = route.yaw_at(step - 1)[1], route.yaw_at(step + 1)[1]
        interval = 2 * env.control_dt_s
        np.testing.assert_allclose(obs[23:26], np.subtract(v1, v0) / interval, rtol=1e-6)
        assert obs[26] == pytest.approx((w1 - w0) / interval) and obs[26] != 0
        np.testing.assert_allclose(obs[27:], np.subtract(p1, p0), rtol=1e-6)

        env._decision = route.end + 1
        env._update_reference()
        np.testing.assert_array_equal(env._observation(env._sim.snapshot())[23:], np.zeros(7))


def test_stationary_heading_target_has_no_motion_extras(setup):
    with closing(ReferenceAblationEnv(**setup, dimensions=30)) as env:
        obs, _ = env.reset(seed=581032, evaluation_yaw_deg=180, mission=("yaw", "fixed", 0))
        assert abs(float(obs[17])) > 0 or obs[18] < 1
        np.testing.assert_array_equal(obs[23:], np.zeros(7))


def test_heading_rotation_preserves_baseline_and_scalar(setup):
    with closing(ReferenceAblationEnv(**setup, dimensions=30)) as env:
        with closing(ReferenceAblationEnv(**setup, dimensions=23)) as baseline:
            inputs = torch.zeros((1, 30), dtype=torch.float32)
            inputs[0, 5:7] = 1 / sqrt(2)
            inputs[0, 23:] = torch.tensor([2., 3., 4., -2., 4., 5., 6.])
            actual = ReferenceAblationFeatures(env.observation_space)(inputs)
            expected_prefix = HeadingFeatures(baseline.observation_space)(inputs[:, :23])
            torch.testing.assert_close(actual[:, :23], expected_prefix, rtol=0, atol=0)
            torch.testing.assert_close(actual[0, 23:], torch.tensor([3., -2., 4., -2., 5., -4., 6.]))


@pytest.mark.parametrize("dimensions", [26, 27, 30, 32])
def test_zero_extension_preserves_action_value_and_noise(setup, dimensions):
    task = setup["task"]
    policy_kwargs = dict(
        net_arch=[64, 32], trim_ratios=[0.5] * 4, criteria=task["success"],
        noise=task["precision"]["noise"], motion=task["trajectory"]["motion"],
    )
    with closing(ReferenceAblationEnv(**setup, dimensions=dimensions)) as env:
        with closing(ReferenceAblationEnv(**setup, dimensions=23)) as baseline:
            obs, _ = env.reset(seed=581031, evaluation_yaw_deg=180, mission=("race", "independent", 0))
            args = {"policy_kwargs": policy_kwargs, "seed": 42, "device": "cpu"}
            source = PPO(UnifiedPolicy, baseline, **args)
            expanded = PPO(ReferenceAblationPolicy, env, **args)
            weights = source.policy.state_dict()
            for name in ("policy_net", "value_net"):
                key = f"mlp_extractor.{name}.0.weight"
                weights[key] = torch.nn.functional.pad(weights[key], (0, dimensions - 23))
            expanded.policy.load_state_dict(weights)
            tensors = torch.as_tensor(obs[None, :])
            torch.testing.assert_close(expanded.policy.state_std(tensors), source.policy.state_std(tensors[:, :23]))
            pa, pv, pl = source.policy(tensors[:, :23], deterministic=True)
            ea, ev, el = expanded.policy(tensors, deterministic=True)
            for old, new in zip((pa, pv, pl), (ea, ev, el), strict=True):
                torch.testing.assert_close(old, new, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(expanded.policy.export_actor()(tensors), ea.clamp(-1., 1.))
            np.testing.assert_allclose(expanded.predict(obs, deterministic=True)[0],
                                       source.predict(obs[:23], deterministic=True)[0], atol=1e-6, rtol=1e-6)

            tensors = tensors.clone()
            tensors[0, 23:] = 0.1
            action, _, logp = expanded.policy(tensors)
            _, replay_logp, _ = expanded.policy.evaluate_actions(tensors, action)
            torch.testing.assert_close(logp, replay_logp)
            mean = expanded.policy.get_distribution(tensors).mode()
            gradient = torch.autograd.grad(mean.sum(), expanded.policy.mlp_extractor.policy_net[0].weight)[0]
            assert torch.all(torch.linalg.vector_norm(gradient[:, 23:], dim=0) > 0)

            tensors[0, -1] = torch.nan
            with pytest.raises(ValueError):
                expanded.policy.export_actor()(tensors)


def test_yaw_preview_uses_only_wrapped_plan_and_preserves_prefix(setup):
    with closing(ReferenceAblationEnv(**setup, dimensions=32)) as new, closing(
            ReferenceAblationEnv(**setup, dimensions=30)) as old:
        args = dict(seed=581038, evaluation_yaw_deg=180, mission=("race", "tangent", 0))
        new.reset(**args)
        old.reset(**args)
        route = new.tracking.route
        assert new.yaw_steps * new.control_dt_s == pytest.approx(.2)
        i = int(np.argmax(np.abs(np.diff(route.rates)))) + route.settle
        for t in (0, i, route.end+1):
            for env in (new, old):
                env._decision = t
                env._update_reference()
            obs = new._observation(new._sim.snapshot())
            np.testing.assert_array_equal(obs[:30], old._observation(old._sim.snapshot()))
            if t != i:
                np.testing.assert_array_equal(obs[30:], [0, 0])
            else:
                a, w = route.yaw_at(t)
                b, v = route.yaw_at(t+new.yaw_steps)
                np.testing.assert_allclose(obs[30:], [np.angle(np.exp(1j*(b-a))) - .2*w, v-w], atol=1e-6)
                assert abs(obs[-1]) > 0
        new._decision = i
        route.yaw_at = lambda t: (np.pi-.01, .1) if t <= i else (-np.pi+.01, .2)
        np.testing.assert_allclose(new._observation(new._sim.snapshot())[30:], [0, .1], atol=1e-6)
