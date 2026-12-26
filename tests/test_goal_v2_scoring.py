"""Check the new terminal reward against controlled PyBullet DIRECT trajectories."""

from contextlib import ExitStack, closing
from math import exp, radians

import numpy as np
import pybullet as bullet
import pytest

from neuroflight.configuration import resolve_pair
from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.envs.goal_v2_scoring import DEFAULT_SCORING, SCORING_REWARD_VERSION, draft_score_summary, score_summary
from neuroflight.envs.goal_v2_task import freeze_goal_task_v2


ZERO = np.zeros(4, dtype=np.float32)


def _reset(env, config):
    env.reset(seed=42, options={
        "initial_position_m": [0, 0, 1], "target_position_m": [0, 0, 1],
        "target_yaw_rad": config.scene["initial_rpy_rad"][2], "initial_linear_velocity_world_m_s": [0, 0, 0],
    })


def _state_for_next_decision(env, *, x=0, tilt_deg=0, yaw_offset_deg=0, linear_speed=0, angular_speed=0):
    sim = env._sim
    orientation = bullet.getQuaternionFromEuler((radians(tilt_deg), 0, env._target_yaw + radians(yaw_offset_deg)))
    _, inertial = bullet.multiplyTransforms((0, 0, 0), orientation, (0, 0, 0), sim._body_to_inertial_pose)
    bullet.resetBasePositionAndOrientation(sim._body, (x, 0, 1), inertial, physicsClientId=sim._client)
    bullet.resetBaseVelocity(sim._body, (linear_speed, 0, 0), (0, 0, angular_speed), physicsClientId=sim._client)


def test_stable_intervals_score_start_and_tail_separately_at_ten_second_boundary():
    config = resolve_pair()
    result = {}
    with closing(PositionYawEnv(configuration=config, task={"scoring": {}})) as env:
        for case in ("A", "B", "C"):
            _reset(env, config)
            arrivals = 0
            step_rewards = []
            for step in range(1, 501):
                stable = ((case == "A" and step > 100) or (case == "B" and 100 < step <= 200) or step > 450)
                _state_for_next_decision(env, x=0 if stable else 0.2)
                _, reward, terminated, truncated, info = env.step(ZERO)
                assert not terminated and truncated == (step == 500)
                assert info["in_target_position_range"] == info["all_stability_conditions_met"] == stable
                components = info["reward_components"]
                assert sum(components.values()) == pytest.approx(reward, abs=1e-12)
                if step < 500:
                    assert components["early_arrival"] == components["sustained_hover"] == 0.0
                arrivals += info["arrival_event"]
                step_rewards.append(reward)
            episode = info["episode_metrics"]
            assert episode["task_success"] and arrivals == 1
            assert episode["base_return"] + episode["early_arrival_bonus"] + episode["sustained_hover_bonus"] == (
                pytest.approx(sum(step_rewards), abs=1e-10)
            )
            assert episode["stable_confirmation_s"] == episode["arrival_time_s"]
            assert sum(step_rewards) <= score_summary(env.v2_task, env.control_dt_s)["limits"]["episode_return_upper_bound"]
            result[case] = episode

    a, b, c = (result[case] for case in ("A", "B", "C"))
    assert [row["first_stable_start_s"] for row in (a, b, c)] == [2, 2, 9]
    assert [row["stable_confirmation_s"] for row in (a, b, c)] == [3, 3, 10]
    assert [row["early_arrival_bonus"] for row in (a, b, c)] == [4, 4, .5]
    assert [row["sustained_hover_bonus"] for row in (a, b, c)] == [8, 1, 1]
    assert [row["tail_stable_s"] for row in (a, b, c)] == [8, 1, 1]
    assert b["interrupted_stable_s"] == b["longest_interrupted_stable_s"] == 2
    assert a["interrupted_stable_s"] == c["interrupted_stable_s"] == 0


@pytest.mark.parametrize("last_event", ["crossed", "unstable", "terminated"])
def test_short_arrivals_resets_and_unsuccessful_episodes_earn_no_bonus(last_event):
    config = resolve_pair()
    task = {"max_episode_steps": 10, "success": {"hold_s": .04}, "scoring": {}}
    with closing(PositionYawEnv(configuration=config, task=task)) as env:
        _reset(env, config)
        for step in range(1, 11):
            state = {}
            if step == 2:
                state = {"tilt_deg": 2}
            elif step == 4:
                state = {"linear_speed": .015}
            elif step == 6 and last_event == "terminated":
                state = {"x": 3.1}
            elif step == 10:
                state = {"yaw_offset_deg": 1}
            elif step >= 6 or (step == 5 and last_event == "crossed"):
                state = {"x": .2}
            _state_for_next_decision(env, **state)
            _, _, terminated, truncated, info = env.step(ZERO)
            if step in (2, 4):
                assert info["in_target_position_range"] and not info["all_stability_conditions_met"]
                assert info["arrival_time_s"] is None
            if terminated or truncated:
                break
        episode = info["episode_metrics"]
        assert not episode["task_success"]
        assert episode["early_arrival_bonus"] == episode["sustained_hover_bonus"] == 0
        assert episode["tail_stable_s"] == 0
        assert episode["interrupted_stable_s"] > 0
        # Even these non-confirmed ranges were visited in separate, one-step intervals.
        assert episode["first_stable_start_s"] is None
        assert episode["stable_confirmation_s"] is None
        assert terminated == (last_event == "terminated")

        _reset(env, config)
        for _ in range(2):
            assert env.step(ZERO)[4]["in_target_position_range"]
        for _ in range(8):
            _state_for_next_decision(env, x=3.1 if last_event == "terminated" else .2)
            _, _, terminated, truncated, info = env.step(ZERO)
            if terminated or truncated:
                break
        confirmed = info["episode_metrics"]
        assert confirmed["first_stable_start_s"] == 0
        assert confirmed["stable_confirmation_s"] == .04
        assert not confirmed["task_success"] and confirmed["early_arrival_bonus"] == confirmed["sustained_hover_bonus"] == 0


def test_configured_position_weight_changes_the_exponential_and_limit_uses_the_frozen_horizon():
    config = resolve_pair()
    settings = {"scoring": {"position_weight": 2.5, "early_arrival_max": 3, "sustained_hover_max": 6},
                "max_episode_steps": 4, "success": {"hold_s": .02}}
    with ExitStack() as stack:
        revised = stack.enter_context(closing(PositionYawEnv(configuration=config, task=settings)))
        legacy = stack.enter_context(closing(PositionYawEnv(
            configuration=config, task={key: value for key, value in settings.items() if key != "scoring"},
        )))
        _reset(revised, config)
        _reset(legacy, config)
        for env in (revised, legacy):
            _state_for_next_decision(env, x=.2)
        _, reward, _, _, info = revised.step(ZERO)
        _, old_reward, _, _, old_info = legacy.step(ZERO)
        assert info["reward_costs"]["position"] == pytest.approx(.1)
        assert reward == pytest.approx(exp(-.1))
        assert old_reward == pytest.approx(exp(-.04))
        assert "scoring" not in legacy.v2_task and "reward_costs" not in old_info
        assert score_summary(legacy.v2_task, legacy.control_dt_s)["limits"]["episode_return_upper_bound"] == 4
        summary = score_summary(revised.v2_task, revised.control_dt_s)
        assert summary == draft_score_summary(
            scoring=settings["scoring"], yaw_weight=revised.v2_task["yaw_weight"],
            max_episode_steps=settings["max_episode_steps"], control_dt_s=revised.control_dt_s,
        )
        preview = draft_score_summary(
            scoring=settings["scoring"], yaw_weight=revised.v2_task["yaw_weight"],
            max_episode_steps=settings["max_episode_steps"], control_dt_s=revised.control_dt_s,
            example_position_error_m=info["position_error_m"],
        )["position_error_example"]
        assert preview["position_cost"] == pytest.approx(info["reward_costs"]["position"])
        assert preview["base_step_reward"] == pytest.approx(reward)
        assert summary["version"] == SCORING_REWARD_VERSION
        assert (summary["nominal_duration_s"], summary["control_hz"]) == (.08, 50)
        assert [summary["limits"][key] for key in (
            "base_step_max", "base_episode_max", "early_arrival_max", "sustained_hover_max", "episode_return_upper_bound",
        )] == [1, 4, 3, 6, 13]

        _reset(revised, config)
        achieved = sum(revised.step(ZERO)[1] for _ in range(4))
        assert achieved <= summary["limits"]["episode_return_upper_bound"]
        assert achieved == pytest.approx(13, abs=1e-12)


def test_scoring_config_rejects_invalid_fields_and_freezes_defaults():
    airframe = resolve_pair().airframe
    assert freeze_goal_task_v2(airframe, {"scoring": {}})["scoring"] == DEFAULT_SCORING
    for invalid in (None, {"arbitrary": 1}, {"position_weight": -1},
                    {"early_arrival_max": True}, {"sustained_hover_max": float("inf")}):
        with pytest.raises(ValueError):
            freeze_goal_task_v2(airframe, {"scoring": invalid})


@pytest.mark.parametrize("mode,failed", [("strict", False), ("segments", False), ("segments", True)])
def test_precision_segment_settlement_keeps_strict_end_gate(mode, failed):
    config = resolve_pair()
    task = dict(precision={"bonus_mode": mode}, scoring={}, success={"hold_s": .04}, max_episode_steps=10)
    with closing(PositionYawEnv(configuration=config, task=task)) as env:
        _reset(env, config)
        total = 0
        for i in range(10):
            stable = i in (1, 2, 3, 5, 7, 8)
            _state_for_next_decision(env, x=3.1 if failed and i == 9 else 0 if stable else .2)
            _, reward, terminated, truncated, info = env.step(ZERO)
            total += reward
            if i < 9:
                assert not terminated and not truncated
                assert not info["reward_components"]["early_arrival"]
                assert not info["reward_components"]["sustained_hover"]
        m = info["episode_metrics"]
        assert not m["task_success"] and m["tail_stable_s"] == 0
        assert bool(terminated) == failed
        assert sum(m["reward_components"].values()) == pytest.approx(total)
        if mode == "segments" and not failed:
            assert m["confirmed_segments_s"] == pytest.approx(.1)
            assert m["early_arrival_bonus"] == pytest.approx(4.5)
            assert m["sustained_hover_bonus"] == pytest.approx(5)
        else:
            assert m["early_arrival_bonus"] == m["sustained_hover_bonus"] == 0
