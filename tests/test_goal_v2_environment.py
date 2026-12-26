from contextlib import ExitStack, closing
from dataclasses import replace
import json
from math import cos, hypot, pi, radians, sin

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal import GoalConditionedEnv
from neuroflight.envs.goal_v2 import PositionYawEnv, freeze_goal_task_v2, goal_v2_defaults, wrap_to_pi


ZERO = np.zeros(4, dtype=np.float32)


def task(**options):
    return {
        "yaw_weight": 0.25,
        "yaw_curriculum": {"stage_b_step": 10, "stage_c_step": 20},
        "speed_curriculum": {"stage_b_step": 10, "stage_c_step": 20},
        **options,
    }


def fixed(config, **overrides):
    return {
        "initial_position_m": [0, 0, 1],
        "target_position_m": [0, 0, 1],
        "target_yaw_rad": config.scene["initial_rpy_rad"][2],
        "initial_linear_velocity_world_m_s": [0, 0, 0],
        **overrides,
    }


def test_defaults_append_two_dimensions_to_v1_and_preserve_base_reward():
    config = resolve_pair()
    defaults = goal_v2_defaults(config.airframe)
    assert defaults["max_episode_steps"] == 500
    assert defaults["yaw_weight"] == .02
    assert defaults["curriculum"] == {
        "initial_stage": "A", "max_stage": "C", "window_episodes": 100, "success_threshold": .9,
    }
    assert "yaw_curriculum" not in defaults
    assert set(defaults["speed_curriculum"]) == {"stages"}
    assert set(defaults["position_task"]) == {"stages", "heldout_targets_m", "heldout_exclusion_radius_m", "reward"}
    assert [defaults["success"][field] for field in (
        "angular_speed_rad_s", "tilt_deg", "yaw_error_deg",
    )] == [0.001, 0.5, 0.5]
    assert [row["max_speed_m_s"] for row in defaults["speed_curriculum"]["stages"]] == [0.02, 0.06, 0.35]
    desired_yaw = pi - 0.01
    with ExitStack() as stack:
        v1 = stack.enter_context(closing(GoalConditionedEnv(configuration=config)))
        v2 = stack.enter_context(closing(PositionYawEnv(configuration=config, task=task())))
        old_obs, _ = v1.reset(seed=9, options={key: [0, 0, 1] for key in ("initial_position_m", "target_position_m")})
        new_obs, info = v2.reset(seed=9, options=fixed(config, target_yaw_rad=desired_yaw))
        np.testing.assert_array_equal(new_obs[:17], old_obs)
        assert new_obs.shape == (19,) and new_obs.dtype == np.float32
        assert v2.observation_space.contains(new_obs) and v2.action_space == v1.action_space
        yaw_error = wrap_to_pi(desired_yaw - info["yaw_rad"])
        np.testing.assert_allclose(new_obs[-2:], [sin(yaw_error), cos(yaw_error)], rtol=1e-6)
        action = np.array([.03, -.02, .1, .1], dtype=np.float32)
        for _ in range(3):
            old_obs, old_reward, _, _, _ = v1.step(action)
            new_obs, new_reward, _, _, info = v2.step(action)
            np.testing.assert_allclose(new_obs[:17], old_obs, atol=1e-8)
            assert new_reward == pytest.approx(old_reward + info["reward_components"]["yaw"], abs=1e-15)
            assert sum(info["reward_components"].values()) == pytest.approx(new_reward, abs=1e-15)
    assert wrap_to_pi((-pi + 0.01) - (pi - 0.01)) == pytest.approx(0.02)
    assert wrap_to_pi(pi) == -pi


def test_default_horizon_requires_last_second_and_parameters_remain_editable():
    config = resolve_pair()
    with closing(PositionYawEnv(configuration=config, task=task())) as environment:
        environment.reset(seed=0, options=fixed(config))
        for _ in range(499):
            _, _, terminated, truncated, info = environment.step(ZERO)
            assert not terminated and not truncated
        assert info["arrival_time_s"] == 1.0
        _, _, terminated, truncated, info = environment.step(ZERO)
        assert not terminated and truncated
        assert info["time_s"] == 10.0
        assert info["episode_metrics"]["task_success"]
        assert info["episode_metrics"]["yaw_precision_success"]
    short = task(max_episode_steps=3, success={"hold_s": 0.021})
    with closing(PositionYawEnv(configuration=config, task=short)) as environment:
        environment.reset(options=fixed(config))
        _, _, _, _, info = environment.step(ZERO)
        assert info["arrival_time_s"] is None
        _, _, _, truncated, info = environment.step(ZERO)
        assert not truncated and info["arrival_time_s"] == 0.04
        _, _, terminated, truncated, info = environment.step(ZERO)
        assert not terminated and truncated and info["episode_metrics"]["task_success"]


def test_default_angular_rate_boundary_joint_window_and_failure_take_precedence(monkeypatch):
    config = resolve_pair()
    settings = task(max_episode_steps=4, success={"hold_s": .04})
    with closing(PositionYawEnv(configuration=config, task=settings)) as environment:
        environment.reset(options=fixed(config))
        advance = environment._advance

        def adjusted(action):
            obs, reward, terminated, truncated, info, state, command, targets = advance(action)
            step = info["decision_step"]
            if step == 4:
                terminated, truncated, reward = True, False, -1.0
                info["end_reason"] = "excessive_tilt"
            rate = .00101 if step == 3 else .001
            return (obs, reward, terminated, truncated, info,
                    replace(state, angular_velocity_body=(rate, 0, 0)), command, targets)

        monkeypatch.setattr(environment, "_advance", adjusted)
        assert environment.step(ZERO)[4]["arrival_time_s"] is None
        assert environment.step(ZERO)[4]["arrival_event"]
        assert environment.step(ZERO)[4]["arrival_time_s"] == .04
        _, reward, terminated, truncated, info = environment.step(ZERO)
        assert terminated and not truncated and reward == pytest.approx(-1)
        assert not info["episode_metrics"]["task_success"]
        assert not info["episode_metrics"]["angular_speed_success"]


def test_stage_changes_only_on_reset_and_pending_episode_survives_checkpoint():
    config = resolve_pair()
    settings = task(
        max_episode_steps=2, success={"hold_s": 0.02},
        yaw_curriculum={"stage_b_step": 1, "stage_c_step": 3},
        speed_curriculum={"stage_b_step": 2, "stage_c_step": 4},
    )
    with ExitStack() as stack:
        left = stack.enter_context(closing(PositionYawEnv(configuration=config, task=settings)))
        right = stack.enter_context(closing(PositionYawEnv(configuration=config, task=settings)))
        _, first = left.reset(seed=19)
        assert first["episode_sample"]["initial_speed_m_s"] <= 0.02
        left.step(ZERO)
        assert left.curriculum_state()["yaw_stage"] == "A"
        left.step(ZERO)
        expected_obs, expected = left.reset()
        sample = expected["episode_sample"]
        assert sample["start_step"] == 2
        assert sample["yaw_stage"] == sample["speed_stage"] == "B"
        assert [event["step"] for event in sample["stage_transitions"]] == [2, 2]
        assert sample["initial_speed_m_s"] <= 0.06
        assert sample["initial_speed_m_s"] == hypot(*sample["initial_linear_velocity_world_m_s"])
        assert sample["target_yaw_rad"] == wrap_to_pi(sample["initial_yaw_rad"] + sample["target_yaw_delta_rad"])
        checkpoint = json.loads(json.dumps(left.curriculum_state(), allow_nan=False))
        right.restore_curriculum(checkpoint)
        obs, info = right.reset()
        np.testing.assert_array_equal(obs, expected_obs)
        assert info["episode_sample"] == sample
        assert left.curriculum_state() == right.curriculum_state()
        for env in (left, right):
            env.step(ZERO)
            env.step(ZERO)
        obs1, info1 = left.reset()
        obs2, info2 = right.reset()
        np.testing.assert_array_equal(obs1, obs2)
        assert info1["episode_sample"] == info2["episode_sample"]
        assert info1["episode_sample"]["yaw_stage"] == info1["episode_sample"]["speed_stage"] == "C"


def test_seed_reproducible_and_evaluation_rejects_unsafe_outward_velocity():
    config = resolve_pair()
    settings = task(initial_curriculum_stages={"yaw": "C", "speed": "C"})
    with closing(PositionYawEnv(configuration=config, task=settings)) as environment:
        environment.seed_sampler(15)
        seed_state = environment.curriculum_state()
        _, info = environment.reset()
        # A stable full-speed draw should use more than one axis and be transferred unchanged to Bullet.
        sample = info["episode_sample"]
        assert sample["initial_linear_velocity_world_m_s"] == sample["sampled_initial_linear_velocity_world_m_s"]
        assert sum(component != 0 for component in sample["initial_linear_velocity_world_m_s"]) == 3
        assert 0 < sample["initial_speed_m_s"] <= .35
        with pytest.raises(ValueError, match="物理边界"):
            environment.reset(options=fixed(config, initial_position_m=[2.999, 0, 1],
                                            initial_linear_velocity_world_m_s=[.35, 0, 0]))
    with closing(PositionYawEnv(configuration=config, task=settings)) as environment:
        environment.restore_curriculum(seed_state)
        _, restored = environment.reset()
        assert restored["episode_sample"] == sample
        check_env(environment, skip_render_check=True, skip_close_check=True)


def test_config_roundtrip_and_invalid_holds_or_nonmonotonic_ranges_rejected():
    airframe = resolve_pair().airframe
    frozen = freeze_goal_task_v2(airframe, task())
    assert freeze_goal_task_v2(airframe, json.loads(json.dumps(frozen))) == frozen
    with pytest.raises(ValueError, match="末段连续保持时长"):
        freeze_goal_task_v2(airframe, task(max_episode_steps=2))
    with pytest.raises(ValueError, match="C 阶段"):
        freeze_goal_task_v2(airframe, task(yaw_curriculum={"stage_b_step": 10, "stage_c_step": 10}))
    with pytest.raises(ValueError, match="B 速度"):
        freeze_goal_task_v2(airframe, task(speed_curriculum={
            "stage_b_step": 10, "stage_c_step": 20, "stages": [{}, {"max_speed_m_s": 0.01}, {}],
        }))


def test_initial_speed_can_be_restricted_to_the_horizontal_plane():
    config = resolve_pair()
    settings = task(speed_curriculum={
        "stage_b_step": 10, "stage_c_step": 20,
        "stages": [{"max_vertical_m_s": 0}, {}, {}],
    })
    with closing(PositionYawEnv(configuration=config, task=settings)) as environment:
        _, info = environment.reset(seed=5)
        vx, vy, vz = info["episode_sample"]["initial_linear_velocity_world_m_s"]
        assert 0 < hypot(vx, vy) <= 0.02
        assert vz == 0


def course_task(**overrides):
    stages = [
        {
            "target_range_m": [[x, x], [0, 0], [1, 1]],
            "initial_offset_range_m": [[0, 0]] * 3,
            "initial_rpy_offset_range_rad": [[0, 0]] * 3,
            "initial_angular_velocity_range_rad_s": [[0, 0]] * 3,
        }
        for x in (0, .1, .2)
    ]
    return {
        "max_episode_steps": 2, "success": {"hold_s": .02},
        "position_task": {"stages": stages},
        "speed_curriculum": {"stages": [{"max_speed_m_s": 0}, {}, {}]},
        **overrides,
    }


def test_unified_course_counts_only_completed_joint_results_and_switches_all_ranges_on_reset():
    config = resolve_pair()
    with closing(PositionYawEnv(configuration=config, task=course_task())) as env:
        env.reset(seed=7)
        assert not any(env.step(ZERO)[2:4])
        # Resetting an incomplete episode leaves the window empty.
        assert env.curriculum_state()["course_results"] == []
        env.reset(options=fixed(config))
        env.step(ZERO)
        assert env.step(ZERO)[4]["episode_metrics"]["task_success"]
        assert env.curriculum_state()["course_results"] == []

        def completed(*, yaw_error=0.0, early_failure=False):
            _, info = env.reset()
            env._target_yaw = wrap_to_pi(info["yaw_rad"] + yaw_error)
            if early_failure:
                env._sim.reset(position=[3.1, 0, 1], orientation=[0, 0, 0, 1])
            for _ in range(env.max_episode_steps):
                _, _, terminated, truncated, result = env.step(ZERO)
                if terminated or truncated:
                    return result["episode_metrics"]
            raise AssertionError("episode did not end")

        for index in range(99):
            if index == 9:
                failed = completed(early_failure=True)
                assert not failed["completed_horizon"] and not failed["task_success"]
            else:
                episode = completed(yaw_error=.1 if index < 9 else 0.0)
                assert episode["position_success"]
                assert episode["task_success"] == episode["yaw_success"] == (index >= 9)
        state = env.curriculum_state()
        assert (state["course_stage"], len(state["course_results"]), sum(state["course_results"])) == ("A", 99, 89)

        for successes in (90, 91):
            assert completed()["task_success"]
            state = env.curriculum_state()
            assert state["course_stage"] == "A"
            assert len(state["course_results"]) == 100 and sum(state["course_results"]) == successes

        _, info = env.reset()
        sample = info["episode_sample"]
        expected_step = env.curriculum_state()["environment_steps"]
        assert sample["course_stage"] == sample["yaw_stage"] == sample["speed_stage"] == "B"
        assert sample["curriculum_stage"] == 2 and sample["target_position_m"] == [.1, 0, 1]
        assert radians(30) < abs(sample["target_yaw_delta_rad"]) <= radians(90)
        assert 0 < sample["initial_speed_m_s"] <= .06
        assert sample["stage_transitions"] == [
            {"course": "unified", "from_stage": "A", "to_stage": "B",
             "step": expected_step, "time_s": expected_step * env.control_dt_s},
        ]
        assert env.curriculum_state()["course_results"] == []
        assert completed(yaw_error=.1)["course_stage"] == "B"
        assert len(env.curriculum_state()["course_results"]) == 1


def test_unified_course_checkpoint_preserves_window_and_prepared_reset():
    config = resolve_pair()
    settings = course_task(curriculum={"window_episodes": 2, "success_threshold": .5})
    with ExitStack() as stack:
        live = stack.enter_context(closing(PositionYawEnv(configuration=config, task=settings)))
        restored = stack.enter_context(closing(PositionYawEnv(configuration=config, task=settings)))
        live.seed_sampler(15)
        for _ in range(2):
            _, info = live.reset()
            live._target_yaw = info["yaw_rad"]
            live.step(ZERO)
            assert live.step(ZERO)[4]["episode_metrics"]["task_success"]
        frozen = json.loads(json.dumps(live.curriculum_state(), allow_nan=False))
        assert frozen["course_stage"] == "A" and frozen["course_results"] == [True, True]
        restored.restore_curriculum(frozen)
        for env in (live, restored):
            _, info = env.reset()
            assert info["episode_sample"]["course_stage"] == "B"
        assert live.curriculum_state() == restored.curriculum_state()

        prepared = json.loads(json.dumps(live.curriculum_state(), allow_nan=False))
        freshly_restored = stack.enter_context(closing(PositionYawEnv(configuration=config, task=settings)))
        freshly_restored.restore_curriculum(prepared)
        _, info = freshly_restored.reset()
        assert info["episode_sample"]["stage_transitions"] == prepared["pending_episode"]["stage_transitions"]
        assert live.curriculum_state() == freshly_restored.curriculum_state()
        for corrupted in (
            {**prepared, "course_results": [1]}, {**prepared, "course_results": [False] * 3},
            {**prepared, "speed_stage": "C"}, {**prepared, "course_stage": "C"},
        ):
            other = stack.enter_context(closing(PositionYawEnv(configuration=config, task=settings)))
            with pytest.raises(ValueError, match="统一课程阶段或成功率窗口"):
                other.restore_curriculum(corrupted)


def test_unified_course_stops_advancing_at_c():
    config = resolve_pair()
    settings = course_task(
        curriculum={"initial_stage": "B", "window_episodes": 1},
        success={"hold_s": .02, "position_m": .1, "linear_speed_m_s": .5},
    )
    with closing(PositionYawEnv(configuration=config, task=settings)) as env:
        for stage, transition_count in (("B", 0), ("C", 1), ("C", 0)):
            _, reset = env.reset(seed=14)
            sample = reset["episode_sample"]
            assert sample["course_stage"] == sample["yaw_stage"] == sample["speed_stage"] == stage
            assert len(sample["stage_transitions"]) == transition_count
            env._target_yaw = reset["yaw_rad"]
            env.step(ZERO)
            assert env.step(ZERO)[4]["episode_metrics"]["task_success"]
            assert env.curriculum_state()["course_results"] == [True]


def test_unified_config_roundtrip_and_validation():
    airframe = resolve_pair().airframe
    frozen = freeze_goal_task_v2(airframe, course_task())
    assert freeze_goal_task_v2(airframe, json.loads(json.dumps(frozen))) == frozen
    assert all("initial_linear_velocity_range_m_s" not in stage for stage in frozen["position_task"]["stages"])
    for bad_course in ({"initial_stage": "C", "max_stage": "A"}, {"window_episodes": 0},
                       {"success_threshold": True}, {"success_threshold": 1.0}):
        with pytest.raises(ValueError, match="课程"):
            freeze_goal_task_v2(airframe, course_task(curriculum=bad_course))
    with pytest.raises(ValueError, match="不能同时设置"):
        freeze_goal_task_v2(airframe, task(curriculum={}))
