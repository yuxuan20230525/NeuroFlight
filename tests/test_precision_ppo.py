from contextlib import closing
from copy import deepcopy
import json
from math import radians

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.envs.precision import penalty, PROFILE, REWARD_VERSION
from neuroflight.training.managed import _model, train_managed
from neuroflight.training.managed_config import (freeze_config, freeze_fork_config, new_v2_task,
                                                  resolve_frozen_configuration, fork_weights_compatible)
from neuroflight.training.precision_review import review_course
from neuroflight.workbench.server import create_app


def config(**task):
    return freeze_config(algo="ppo", steps=512, seed=42, cpu_threads=1, checkpoint_interval=256,
                         goal_task_v2=new_v2_task(task, algo="ppo"))


def environment(c):
    return PositionYawEnv(configuration=resolve_frozen_configuration(c), task=c["goal_task_v2"])


def test_preview_freeze_and_return_identity(tmp_path):
    with TestClient(create_app(data_dir=tmp_path)) as client:
        endpoint = "/api/training/goal-task"
        d = client.get(endpoint+"/defaults?version=v2&algo=ppo").json()
        c = config(**d)
        assert c["net_arch"] == [64, 32] and c["contract"]["reward_version"] == REWARD_VERSION
        assert d["precision"] == PROFILE
        assert "precision" not in client.get(endpoint+"/defaults?version=v2&algo=sac").json()
        for error in (.01, .10, .2):
            reply = client.post(endpoint+"/scoring", json={
                "scoring": d["scoring"], "max_episode_steps": 500, "yaw_weight": d["yaw_weight"],
                "example_position_error_m": error, "precision_position_m": .01,
            }).json()
            example = reply.pop("position_error_example")
            assert c["reward_scoring"] == reply
            with closing(environment(c)) as env:
                env.reset(seed=85, options={"initial_position_m": [0., 0., 1.],
                          "target_position_m": [error, 0., 1.], "target_yaw_rad": .24,
                          "initial_linear_velocity_world_m_s": [0.,0.,0.]})
                _, reward, _, _, info = env.step(np.zeros(4))
                assert reward == pytest.approx(example["base_step_reward"], abs=1e-9)
                assert reward == pytest.approx(sum(info["reward_components"].values()))
                assert info["reward_costs"]["precision_position"] == pytest.approx(penalty("position",error,.01))
        assert penalty("position",.10,.01) > penalty("position",.01,.01) > 0
        bad = deepcopy(c)
        bad["goal_task_v2"]["precision"]["noise"]["near_std"] = 0
        with pytest.raises(ValueError):
            resolve_frozen_configuration(bad)


def test_frozen_course_window_and_reset():
    c = config()
    with closing(environment(c)) as env:
        for stage, limit in [("A",30), ("B",45), ("B",60), ("B",90), ("C",120), ("C",150), ("C",180)]:
            env.reset(seed=3)
            env._course_results.clear()
            env._course_results.extend([True]*90 + [False]*9)
            env.reset(seed=3)
            assert env.curriculum_state()["yaw_limit_deg"] == limit
            env._course_results.append(False)
            _, info = env.reset(seed=4)
            s = info["episode_sample"]
            assert s["yaw_limit_deg"] == limit and s["course_stage"] == stage
            assert abs(s["target_yaw_delta_rad"]) <= radians(limit)
            saved = env.curriculum_state()
            with closing(environment(c)) as other:
                other.restore_curriculum(saved)
                assert other.reset()[1]["episode_sample"] == s
                assert other.curriculum_state() == saved
            env._course_results.clear()
            env._course_results.extend([False]*9+[True]*91)
        env.reset(seed=9)
        assert env.curriculum_state()["yaw_limit_deg"] == 180


def test_log_prob_and_hover_origin():
    c = config()
    with closing(environment(c)) as env:
        policy = _model(c,env,42).policy
        ob,_ = env.reset(seed=8,options={"initial_position_m":[0.,0.,1.],"target_position_m":[0.,0.,1.],
                            "initial_linear_velocity_world_m_s":[0.,0.,0.],"target_yaw_rad":.24})
        x = torch.tensor(np.stack([ob]*3))
        x[1,0],x[2,0] = .12,.6
        std = policy.state_std(x)[:,0]
        assert std[0].item() == pytest.approx(.00001) and std[0]<std[1]<std[2]
        assert policy.get_distribution(x).mode()[0].abs().max() < 1e-7
        a,_,lp = policy(x)
        assert torch.allclose(lp,policy.evaluate_actions(x,a)[1],atol=1e-5)
        assert torch.isfinite(lp).all()
        for i in range(500):
            _,_,term,trunc,info = env.step(np.zeros(4))
        assert not term and trunc and info["episode_metrics"]["hold_gate_passes"]==5
        assert info["episode_metrics"]["task_success"]
        assert info["episode_metrics"]["sustained_hover_bonus"]>0


def test_precision_checkpoint_and_review(tmp_path):
    c = config()
    events=[]
    for attempt in [1,2]:
        train_managed(tmp_path,c,attempt_id=attempt,resume=attempt>1,emit=events.append,
                      stop_requested=lambda: attempt==1 and any(e.get("step")==256 for e in events))
    assert any(e["type"]=="restored" and e["step"]==256 for e in events)
    cp = tmp_path/"checkpoints"/"00000002-000000000512"/"manifest.json"
    raw = cp.read_bytes()
    assert json.loads(raw)["config"]==c
    a = review_course(tmp_path,c,seeds=[581001])
    b = review_course(tmp_path,c,seeds=[581001])
    assert raw==cp.read_bytes() and a==b and a["step"]==512
    assert [v["yaw_limit_deg"] for v in a["stages"].values()]==[30,90,180]
    assert not fork_weights_compatible(c,freeze_fork_config(c,steps=256,seed=2,changes={"net_arch":[32,32]}))


def test_terminal_noise_budget_and_failure_separation():
    # A 1 s probe at exact trim isolates exploration from controller error.
    c = config(max_episode_steps=50)
    with closing(environment(c)) as env:
        for seed in range(591101, 591111):
            env.reset(seed=seed, options={"initial_position_m": [0., 0., 1.],
                      "target_position_m": [0., 0., 1.], "target_yaw_rad": .24,
                      "initial_linear_velocity_world_m_s": [0., 0., 0.]})
            rng = np.random.default_rng(seed)
            for i in range(50):
                _, _, term, trunc, info = env.step(rng.normal(0, PROFILE["noise"]["near_std"], 4))
            assert not term and trunc and info["episode_metrics"]["task_success"]
        env.reset(seed=8, options={"initial_position_m": [0., 0., 1.],
                  "target_position_m": [0., 0., 1.], "target_yaw_rad": .27,
                  "initial_linear_velocity_world_m_s": [0., 0., 0.]})
        for i in range(50):
            _, _, _, _, info = env.step(np.zeros(4))
        metrics = info["episode_metrics"]
        assert metrics["hold_gate_passes"] == 4 and not metrics["yaw_success"]
        assert metrics["position_success"] and not metrics["task_success"]
        assert not metrics["early_arrival_bonus"] and not metrics["sustained_hover_bonus"]
        assert not env.curriculum_state()["course_results"]


def test_heading_features_remove_common_rotation():
    from neuroflight.training.precision_policy import HeadingFeatures
    c = config()
    with closing(environment(c)) as env:
        features = HeadingFeatures(env.observation_space)
        obs = torch.zeros((2, 19))
        obs[0, 0:3] = torch.tensor([.1, .2, .3])
        obs[1, 0:3] = torch.tensor([-.2, .1, .3])
        obs[0, 7:10] = torch.tensor([.4, -.5, .6])
        obs[1, 7:10] = torch.tensor([.5, .4, .6])
        obs[0, 6] = 1.
        obs[1, 5:7] = 2 ** -.5
        obs[:, 17:] = torch.tensor([.6, .8])
        a, b = features(obs)
        torch.testing.assert_close(a, b)
        assert torch.equal(a[17:], obs[0, 17:])


def test_panel_time_grid_skips_power_outages():
    from pathlib import Path
    from runpy import run_path
    select = run_path(str(Path(__file__).resolve().parents[1]/"scripts"/"precision-review.py"))["select"]
    saves = [(10, "start"), (1790, "half"), (3590, "hour"), (7201, "restart"), (7250, "last")]
    assert select(saves, 0, 7250, 1800) == (["start", "half", "hour", "last"], [5400, 7200])
    assert select(saves, 0, 7250, 3600) == (["start", "hour", "last"], [7200])


def test_precision_edits_match_preview_frozen_task_and_fork(tmp_path):
    base = config()
    settings = {"cost_caps": {"position": .24, "tilt": 0},
                "half_cost_multiples": {"position": 2}, "bonus_mode": "segments"}
    changed = freeze_fork_config(base, steps=256, seed=9, changes={"goal_task_v2": {"precision": settings}})
    assert fork_weights_compatible(base, changed)
    assert base["goal_task_v2"]["precision"] == PROFILE
    assert changed["goal_task_v2"]["precision"]["cost_caps"]["position"] == .24
    assert changed["contract"]["reward_version"].endswith("segments-v5")
    with TestClient(create_app(data_dir=tmp_path)) as client, closing(environment(changed)) as env:
        task = changed["goal_task_v2"]
        req = dict(precision=task["precision"], precision_position_m=.01, example_position_error_m=.02,
                   scoring=task["scoring"], yaw_weight=task["yaw_weight"], max_episode_steps=500)
        endpoint = "/api/training/goal-task/scoring"
        result = client.post(endpoint, json=req).json()
        costs = result.pop("precision_at_limit")
        assert costs["position"] == pytest.approx(.048) and costs["tilt"] == 0
        example = result.pop("position_error_example")
        assert result == changed["reward_scoring"]
        assert example["position_cost"] == pytest.approx(.1204)
        env.reset(seed=4, options={"initial_position_m":[0.,0.,1.],"target_position_m":[.02,0.,1.],
                                   "initial_linear_velocity_world_m_s":[0.,0.,0.],"target_yaw_rad":.24})
        _,reward,_,_,info = env.step(np.zeros(4))
        assert reward == pytest.approx(example["base_step_reward"])
        assert info["reward_costs"]["precision_position"] == pytest.approx(.12)
        for invalid in [{"half_cost_multiples":{"yaw":0}},{"cost_caps":{"position":-1}},
                        {"cost_caps":{"tilt":True}},{"cost_caps":{"roll":.3}},
                        {"noise":{}},{"bonus_mode":"typo"}]:
            assert client.post(endpoint, json={**req, "precision":invalid}).status_code==422
            with pytest.raises(ValueError):
                config(precision=invalid)
