import json
from math import exp

import gymnasium as gym
import numpy as np
import pybullet as bullet
import pytest
from gymnasium.utils.env_checker import check_env as check_gymnasium
from stable_baselines3.common.env_checker import check_env as check_sb3
from stable_baselines3.common.vec_env import DummyVecEnv

from neuroflight.configuration import ground_clearance, resolve_pair
from neuroflight.envs.goal import GoalConditionedEnv, HELDOUT_TARGETS_M, freeze_goal_task
from neuroflight.envs.hover import HoverEnv
from neuroflight.sim.pybullet.world import QuadrotorSimulation


FIXTURE = {"initial_position_m": [0.0, 0.0, 1.0], "target_position_m": [0.0, 0.0, 1.0]}
ZERO = np.zeros(4, dtype=np.float32)
STILL = [[0.0, 0.0]] * 3


def env(task=None):
    return GoalConditionedEnv(configuration=resolve_pair(), task=task)


@pytest.mark.filterwarnings("ignore:.*A Box observation space (minimum|maximum) value is .*infinity")
def test_goal_env_matches_gym_and_sb3_contracts():
    with env() as goal:
        check_gymnasium(goal, skip_render_check=True, skip_close_check=True)
        check_sb3(goal, skip_render_check=True)


def test_500_decisions_are_ten_seconds_and_arrival_does_not_terminate():
    with env() as goal:
        observation, info = goal.reset(seed=44, options=FIXTURE)
        np.testing.assert_array_equal(observation[:3], np.zeros(3))
        assert info["time_s"] == 0
        assert bullet.getConnectionInfo(physicsClientId=goal._sim._client)["connectionMethod"] == bullet.DIRECT
        assert bullet.getPhysicsEngineParameters(physicsClientId=goal._sim._client)["fixedTimeStep"] == 0.004
        arrivals = []
        for decision in range(1, 501):
            _, reward, terminated, truncated, info = goal.step(ZERO)
            assert not terminated
            assert truncated is (decision == 500)
            if info["arrival_event"]:
                arrivals.append((decision, info["arrival_time_s"]))
        assert arrivals == [(25, 0.5)]
        assert reward == pytest.approx(1.0)
        assert info["physics_step"] == 2500 and info["time_s"] == pytest.approx(10.0)
        assert info["end_reason"] == "time_limit"
        metrics = info["episode_metrics"]
        assert metrics["task_success"] and metrics["position_precision_success"] and metrics["full_500_step_success"]
        assert metrics["arrival_time_s"] == 0.5
        for key in ("first_100_position_rmse_m", "middle_100_position_rmse_m", "last_100_position_rmse_m",
                    "position_rmse_m", "steady_state_error_m", "tilt_rms_deg", "linear_speed_rms_m_s",
                    "angular_speed_rms_rad_s", "thrust_rate_rms_n_s", "action_rate_rms_per_s"):
            assert metrics[key] == pytest.approx(0.0, abs=1e-6)
        assert metrics["overshoot_m"] is None
        with pytest.raises(gym.error.ResetNeeded):
            goal.step(ZERO)


def test_survival_alone_does_not_count_as_success():
    with env() as goal:
        goal.reset(options={**FIXTURE, "target_position_m": (1, 1, 1)})
        for _ in range(500):
            _, _, terminated, truncated, info = goal.step(ZERO)
        metrics = info["episode_metrics"]
        assert not terminated and truncated and metrics["completed_horizon"]
        assert not metrics["task_success"] and not metrics["position_precision_success"]
        assert metrics["arrival_time_s"] is None
        assert metrics["steady_state_error_m"] == pytest.approx(2**0.5)


def test_real_failure_wins_at_final_decision_and_vecenv_bootstraps_only_timeouts():
    wrapped = DummyVecEnv([lambda: env({"max_episode_steps": 1})])
    try:
        wrapped.reset()
        _, _, dones, infos = wrapped.step(ZERO[None, :])
        assert dones[0] and infos[0]["TimeLimit.truncated"] is True
        assert infos[0]["end_reason"] == "time_limit"
        assert wrapped.observation_space.contains(infos[0]["terminal_observation"])

        goal = wrapped.envs[0]
        goal._sim.reset(position=(3.1, 0, 1))
        _, rewards, dones, infos = wrapped.step(ZERO[None, :])
        assert dones[0] and infos[0]["TimeLimit.truncated"] is False
        assert rewards[0] == -1 and infos[0]["end_reason"] == "out_of_bounds"
        assert not infos[0]["episode_metrics"]["task_success"]
        assert wrapped.observation_space.contains(infos[0]["terminal_observation"])
    finally:
        wrapped.close()


def test_goal_observation_reuses_units_and_dynamics_with_explicit_delta_cost():
    resolved = resolve_pair()
    with GoalConditionedEnv(configuration=resolved) as goal, HoverEnv(
        configuration=resolved, target_position_m=(0.0, 0.0, 1.4),
    ) as legacy:
        goal_obs, goal_info = goal.reset(options={**FIXTURE, "target_position_m": (0, 0, 1.4)})
        hover_obs, _ = legacy.reset(options={"nominal": True})
        assert goal_obs.shape == (17,) and goal_obs.dtype == np.float32
        assert goal.observation_space.contains(goal_obs)
        np.testing.assert_allclose(goal_obs[:3], [0.0, 0.0, 0.4])
        np.testing.assert_array_equal(goal_obs[3:], hover_obs[3:])
        assert goal.task["normalization"]["body_frame"] == "FLU"
        assert goal.task["normalization"]["world_frame"] == "Z-up"
        assert np.linalg.norm(goal_obs[3:7]) == pytest.approx(1)
        assert (0.0 <= goal_obs[13:]).all() and (goal_obs[13:] <= 1.0).all()
        assert goal_info["position_world"] == (0, 0, 1)

        action = np.array([0.20, 0.1, -0.1, 0.0], dtype=np.float32)
        obs, reward, _, _, info = goal.step(action)
        old_obs, old_reward, _, _, old_info = legacy.step(action)
        np.testing.assert_array_equal(obs[:3], -old_obs[:3])
        np.testing.assert_array_equal(obs[3:], old_obs[3:])
        assert goal._sim.snapshot() == legacy._sim.snapshot()
        assert info["position_error_m"] == old_info["position_error_m"]
        assert reward == pytest.approx(old_reward * exp(-0.001 * np.mean(action**2)))
        assert goal.step(action)[1] == legacy.step(action)[1]
        other, _ = goal.reset(options={**FIXTURE, "target_position_m": (0.7, -0.3, 0.8)})
        np.testing.assert_allclose(other[:3], [0.7, -0.3, -0.2])
        np.testing.assert_array_equal(other[3:], goal_obs[3:])


def test_reset_seeds_and_independent_generators_are_reproducible():
    custom = {"stages": [{"initial_linear_velocity_range_m_s": [[-0.4, 0.2]] * 3}, {}, {}]}
    with env() as a, env() as b, env(custom) as c:
        for seed in (91, None, 24, 92):
            first, ia = a.reset(seed=seed)
            second, ib = b.reset(seed=seed)
            changed, ic = c.reset(seed=seed)
            np.testing.assert_array_equal(first, second)
            assert ia == ib
            assert ia["target_position_m"] == ic["target_position_m"]
            assert ia["position_world"] == ic["position_world"]
            assert not np.array_equal(first[7:10], changed[7:10])


def test_complex_reset_uses_velocity_frames_and_keeps_heldouts():
    with env({"stage": 3}) as goal:
        for i in range(30):
            obs, info = goal.reset(seed=i)
            assert all(np.linalg.norm(np.subtract(info["target_position_m"], target)) > 0.05
                       for target in HELDOUT_TARGETS_M)
            rpy = bullet.getEulerFromQuaternion(info["orientation_xyzw"])
            assert ground_clearance(goal._sim.airframe, info["position_world"], rpy) > 0.001
            np.testing.assert_allclose(obs[7:10], info["linear_velocity_world"], atol=1e-7)
            np.testing.assert_allclose(obs[10:13], info["angular_velocity_body"], atol=1e-7)
        assert np.linalg.norm(obs[7:10]) > 0.0 and np.linalg.norm(obs[10:13]) > 0.0

        a, _ = goal.reset(seed=47, options={**FIXTURE, "perturb_initial_state": True})
        b, _ = goal.reset(seed=47, options={**FIXTURE, "perturb_initial_state": True})
        c, _ = goal.reset(seed=48, options={**FIXTURE, "perturb_initial_state": True})
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a[3:13], c[3:13])
        np.testing.assert_array_equal(a[:3], np.zeros(3))


def test_curriculum_advances_only_on_training_success_and_restores_atomically():
    task = {
        "max_episode_steps": 4, "max_stage": 2, "arrival": {"hold_s": 0.04},
        "curriculum": {"success_threshold": 1.0, "window_episodes": 2},
        "stages": [{
            "target_range_m": [[0, 0], [0, 0], [1, 1]], "initial_offset_range_m": STILL,
            "initial_rpy_offset_range_rad": STILL, "initial_linear_velocity_range_m_s": STILL,
        }, {}, {}],
    }
    with env(task) as first, env(task) as resumed:
        first.reset(seed=1, options=FIXTURE)
        for _ in range(4):
            first.step(ZERO)
        assert first.curriculum_state() == {"stage": 1, "recent_successes": []}
        first.reset(seed=4)
        for _ in range(4):
            first.step(ZERO)
        saved = first.curriculum_state()
        assert saved == {"stage": 1, "recent_successes": [True]}
        resumed.restore_curriculum(saved)
        with pytest.raises(ValueError):
            resumed.restore_curriculum({"stage": 3, "recent_successes": []})
        assert resumed.curriculum_state() == saved
        resumed.reset(seed=5)
        for _ in range(4):
            _, _, _, _, info = resumed.step(ZERO)
        assert info["episode_metrics"]["curriculum_stage"] == 1
        assert info["next_curriculum_stage"] == 2
        assert resumed.curriculum_state() == {"stage": 2, "recent_successes": []}
        _, reset_info = resumed.reset(seed=5)
        assert reset_info["curriculum_stage"] == 2 and reset_info["target_position_m"] != (0, 0, 1)


def test_eval_horizon_override_does_not_mutate_task():
    with env({"max_episode_steps": 600, "max_stage": 2, "arrival": {"hold_s": 11.0}}) as goal:
        goal.reset(options={**FIXTURE, "max_episode_steps": 1})
        _, _, _, truncated, info = goal.step(ZERO)
        assert truncated and not info["episode_metrics"]["task_success"]
        assert goal.task["max_episode_steps"] == 600
        goal.reset(seed=1)
        assert goal.max_episode_steps == 600


def test_freeze_is_json_canonical_and_thin_unreserved_range_stays_sampleable():
    task = {"stages": [{"target_range_m": [[1, 1.0500000001], [1, 1], [1, 1]]}, {}, {}]}
    resolved = resolve_pair()
    canonical = freeze_goal_task(resolved.airframe, task)
    assert freeze_goal_task(resolved.airframe, json.loads(json.dumps(canonical))) == canonical
    with GoalConditionedEnv(configuration=resolved, task=canonical) as goal:
        _, info = goal.reset(seed=39)
        assert info["target_position_m"] == (1.0500000001, 1.0, 1.0)


@pytest.mark.parametrize("task", [
    {"max_episode_steps": 500.0},
    {"arrival": {"hold_s": float("nan")}},
    {"curriculum": {"window_episodes": True}},
    {"stages": [{}, {}]},
    {"stages": [{"target_range_m": [[0, 0], [0, 0], [0, 0]]}, {}, {}]},
    {"stages": [{"target_range_m": [[1, 1], [1, 1], [1, 1]]}, {}, {}]},
    {"stages": [{"initial_offset_range_m": [[-6, 6], [0, 0], [0, 0]]}, {}, {}]},
    {"stages": [{"initial_offset_range_m": [[0, 0], [0, 0], [-0.8, -0.8]]}, {}, {}]},
    {"normalization": {"scheme": "running-statistics"}},
    {"reward": {"linear_velocity_weight": 0.5}},
])
def test_strict_task_config_rejects_invalid_values(task):
    with pytest.raises(ValueError):
        freeze_goal_task(resolve_pair().airframe, task)


def test_world_reset_velocity_is_validated_and_uses_body_axes():
    with QuadrotorSimulation(resolve_pair().airframe) as simulation:
        q = bullet.getQuaternionFromEuler((0.2, -0.3, 0.7))
        state = simulation.reset(orientation=q, linear_velocity_world=(0.1, -0.2, 0.3),
                                 angular_velocity_body=(-0.3, 0.2, 0.1))
        assert state.linear_velocity_world == (0.1, -0.2, 0.3)
        np.testing.assert_allclose(state.angular_velocity_body, (-0.3, 0.2, 0.1), atol=1e-7)
        with pytest.raises(ValueError):
            simulation.reset(angular_velocity_body=(0, 0, float("inf")))
        assert simulation.snapshot() == state
