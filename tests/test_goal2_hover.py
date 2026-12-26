from math import exp, radians

import gymnasium as gym
from gymnasium.utils.env_checker import check_env as check_gymnasium
import numpy as np
import pybullet as bullet
import pytest
from stable_baselines3.common.env_checker import check_env as check_sb3

from neuroflight.envs.hover import DECISIONS_PER_EPISODE, HoverEnv
from neuroflight.sim.pybullet.airframe import load_airframe
from neuroflight.sim.pybullet.world import QuadrotorSimulation


@pytest.mark.filterwarnings("ignore:.*A Box observation space (minimum|maximum) value is .*infinity")
@pytest.mark.parametrize("profile", ["x500", "generic"])
def test_compatible_with_gymnasium_and_sb3(profile):
    with HoverEnv(profile) as env:
        check_gymnasium(env, skip_render_check=True, skip_close_check=True)
        check_sb3(env, skip_render_check=True)


def test_observation_layout_and_reward():
    with HoverEnv() as env:
        observation, info = env.reset(seed=42)
        assert observation.dtype == np.float32
        assert env.observation_space.contains(observation)
        np.testing.assert_allclose(observation[:3], np.subtract(info["position_world"], (0, 0, 1)))
        assert np.linalg.norm(observation[3:7]) == pytest.approx(1)
        np.testing.assert_array_equal(observation[7:13], np.zeros(6))
        profile = load_airframe()
        np.testing.assert_allclose(observation[13:], [
            np.sqrt(profile.hover_thrust / rotor.thrust_coefficient) / rotor.max_speed
            for rotor in profile.rotors
        ])

        action = np.array([-0.2, 0.3, 0, 0.1], dtype=np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(observation)
        assert not terminated and not truncated
        assert info["physics_step"] == 5 and info["decision_step"] == 1
        assert info["time_s"] == pytest.approx(0.02)
        cost = (
            info["position_error_m"] ** 2
            + 0.1 * np.dot(observation[7:10], observation[7:10])
            + 0.2 * np.dot(observation[3:5], observation[3:5])
            + 0.01 * np.dot(observation[10:13], observation[10:13])
            + 0.01 * np.mean(action**2)
        )
        assert reward == pytest.approx(exp(-cost))


def test_seeded_instances_replay_the_same_action_sequence():
    with HoverEnv() as a, HoverEnv() as b:
        obs_a, info_a = a.reset(seed=1729)
        obs_b, info_b = b.reset(seed=1729)
        np.testing.assert_array_equal(obs_a, obs_b)
        assert info_a == info_b
        rng = np.random.default_rng(42)
        for command in rng.uniform(-0.02, 0.02, size=(30, 4)).astype(np.float32):
            obs_a, *fields_a = a.step(command)
            obs_b, *fields_b = b.step(command)
            np.testing.assert_array_equal(obs_a, obs_b)
            assert fields_a == fields_b
        np.testing.assert_array_equal(a.reset()[0], b.reset()[0])
        assert not np.array_equal(a.reset(seed=1)[0], b.reset(seed=2)[0])


@pytest.mark.parametrize("action", [[0, 0, 0], [0, 0, 0, 2], [0, 0, 0, np.nan], ["0"] * 4])
def test_invalid_action_leaves_physics_unchanged(action):
    with HoverEnv() as env:
        env.reset(seed=42)
        state = env._sim.snapshot()
        with pytest.raises(ValueError, match="动作"):
            env.step(action)
        assert env._sim.snapshot() == state
        assert env.step(np.zeros(4))[-1]["decision_step"] == 1


def test_zero_target_thrust_stops_at_first_contact_substep():
    with QuadrotorSimulation(load_airframe()) as reference:
        for _ in range(500):
            state = reference.step((0, 0, 0, 0))
            if state.ground_contact:
                break
        assert state.ground_contact
        assert state.step % 5

    with HoverEnv() as env:
        env.reset(options={"nominal": True})
        for _ in range(100):
            observation, reward, terminated, truncated, info = env.step(-np.ones(4))
            if terminated or truncated:
                break
        assert terminated and not truncated and reward == -1
        assert info["end_reason"] == "ground_contact"
        assert info["physics_step"] == state.step
        assert env.observation_space.contains(observation)


@pytest.mark.parametrize(("position", "roll", "reason"), [
    ((3.1, 0, 1), 0.0, "out_of_bounds"),
    ((0, 0, 1), radians(80), "excessive_tilt"),
])
def test_failure_dominates_time_limit_at_same_decision(position, roll, reason):
    with HoverEnv() as env:
        env.reset(options={"nominal": True})
        for _ in range(DECISIONS_PER_EPISODE - 1):
            _, _, terminated, truncated, _ = env.step(np.zeros(4))
            assert not terminated and not truncated
        env._sim.reset(position=position, orientation=bullet.getQuaternionFromEuler((roll, 0, 0)))
        _, reward, terminated, truncated, info = env.step(np.zeros(4))
        assert reward == -1.0 and terminated and not truncated
        assert info["end_reason"] == reason
        assert info["decision_step"] == DECISIONS_PER_EPISODE
        assert info["physics_step"] == 1


def test_time_limit_and_lifecycle():
    env = HoverEnv()
    with env:
        with pytest.raises(gym.error.ResetNeeded, match="重置"):
            env.step(np.zeros(4))
        env.reset(options={"nominal": True})
        for _ in range(DECISIONS_PER_EPISODE):
            _, reward, terminated, truncated, info = env.step(np.zeros(4))
        assert reward == pytest.approx(1.0)
        assert not terminated and truncated and info["end_reason"] == "time_limit"
        assert info["physics_step"] == 1250 and info["time_s"] == pytest.approx(5.0)
        with pytest.raises(gym.error.ResetNeeded, match="重置"):
            env.step(np.zeros(4))
    env.close()
    with pytest.raises(RuntimeError, match="已关闭"):
        env.reset()
