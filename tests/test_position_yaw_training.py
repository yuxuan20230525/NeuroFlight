"""Real v2 worker boundaries without a shared registry or a training slot."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from neuroflight.training.checkpoints import verify_fork_checkpoint
from neuroflight.training.goal_v2_evaluation import evaluate_goal_v2_run
from neuroflight.training.managed import train_managed
from neuroflight.training.managed_config import (
    effective_episode_steps, fork_weights_compatible, freeze_config, freeze_fork_config, resolve_frozen_configuration,
)


def task(*, second=16, third=64, horizon=8):
    schedule = {"stage_b_step": second, "stage_c_step": third}
    return {"max_episode_steps": horizon, "success": {"hold_s": 0.04}, "yaw_weight": 0.05,
            "yaw_curriculum": schedule, "speed_curriculum": schedule}


def config(algo="ppo", *, second=16, third=64, steps=512):
    return freeze_config(
        algo=algo, seed=42, steps=steps, cpu_threads=1, checkpoint_interval=256 if algo == "ppo" else 128,
        buffer_size=None if algo == "ppo" else 192, goal_task_v2=task(second=second, third=third),
    )


def start(path, settings, *, attempt=1, limit=None, fork=None):
    events = []
    result = train_managed(
        path, settings, attempt_id=attempt, resume=attempt > 1,
        emit=events.append, fork=fork,
        stop_requested=lambda: any(e["type"] == "progress" and e["step"] >= limit for e in events)
        if limit is not None else False,
    )
    checkpoint = Path(path) / result["checkpoint"]["path"]
    return events, checkpoint, json.loads((checkpoint / "manifest.json").read_text())


def parameters(checkpoint, member="policy.pth"):
    with ZipFile(checkpoint / "model.zip") as archive, archive.open(member) as data:
        return torch.load(data, weights_only=True, map_location="cpu")


@pytest.mark.parametrize(("algo", "stage", "limit", "third"), [("ppo", "B", 256, 1000), ("sac", "C", 128, 64)])
def test_goal_v2_restores_stages_rng_and_reward_trace(tmp_path, algo, stage, limit, third):
    settings = config(algo, third=third)
    events, directory, saved = start(tmp_path, settings, limit=limit)
    assert saved["format_version"] == 2 and saved["step"] == limit
    assert saved["curriculum_state"]["environment_steps"] == limit
    assert saved["curriculum_state"]["speed_stage"] == saved["curriculum_state"]["yaw_stage"] == stage
    assert saved["runtime_rng"]["action_space"]["bit_generator"] == "PCG64"
    before = sha256((directory / "model.zip").read_bytes()).hexdigest()
    second, _, final = start(tmp_path, settings, attempt=2)
    assert final["step"] == 512 and final["updates"] > saved["updates"]
    assert second[0]["type"] == "restored" and second[0]["curriculum_state"] == saved["curriculum_state"]
    assert final["config"]["goal_task_v2"]["success"]["angular_speed_rad_s"] == 0.001
    assert sha256((directory / "model.zip").read_bytes()).hexdigest() == before
    if algo == "sac":
        assert final["replay"]["full"] and final["replay"]["pos"] == 512 % 192
    if pending := saved["curriculum_state"]["pending_episode"]:
        resumed = next(e["sample"] for e in second if e["type"] == "episode_open")
        assert resumed["sample_seeds"] == pending["sample_seeds"]
        assert resumed["target_position_m"] == pending["target_position_m"]
    data = []
    for artifact in sorted(tmp_path.glob("reward-trace/*.jsonl.gz")):
        with gzip.open(artifact, "rt") as file:
            data.extend(json.loads(line) for line in file)
    assert [row["step"] for row in data] == list(range(1, 513))
    assert all(sum(row["components"].values()) == pytest.approx(row["reward"], abs=1e-12) for row in data)
    assert any(e["sample"]["speed_stage"] == stage for e in events if e["type"] == "episode_open")


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_goal_v2_fork_starts_from_zero_weights_only(tmp_path, algo):
    source = config(algo, steps=256)
    source_dir, child_dir = tmp_path / "source", tmp_path / "child"
    _, checkpoint, old = start(source_dir, source)
    before = {p.relative_to(source_dir): sha256(p.read_bytes()).hexdigest()
              for p in source_dir.rglob("*") if p.is_file()}
    child = freeze_fork_config(
        source, steps=256, seed=17, changes={"goal_task_v2": {"success": {"yaw_error_deg": 2.5}}},
        inherited_stage="B",
    )
    assert child["goal_task_v2"]["success"]["yaw_error_deg"] == 2.5
    assert fork_weights_compatible(source, child) and resolve_frozen_configuration(child)
    verified = verify_fork_checkpoint(source_dir, source, checkpoint.name)
    _, baseline, saved = start(child_dir, child, limit=0, fork={
        "source_dir": source_dir, "source_run_id": "source", "source_config": source,
        "source_checkpoint_id": checkpoint.name, "source_model_sha256": verified["model_sha256"],
        "weight_initialization": "weights", "inherit_curriculum_stage": True,
    })
    assert saved["step"] == saved["updates"] == 0
    assert saved["fork"]["source_step"] == old["step"]
    assert saved["curriculum_state"]["yaw_stage"] == "B"
    assert saved["curriculum_state"]["course_stage"] == "B"
    assert saved["curriculum_state"]["course_results"] == []
    source_weights, child_weights = parameters(checkpoint), parameters(baseline)
    for key in child_weights:
        reference = key.replace("critic_target.", "critic.") if algo == "sac" else key
        torch.testing.assert_close(child_weights[key], source_weights[reference], atol=0, rtol=0)
    optimizers = ("actor.optimizer.pth", "critic.optimizer.pth", "ent_coef_optimizer.pth") if algo == "sac" else ("policy.optimizer.pth",)
    assert all(not parameters(baseline, name)["state"] for name in optimizers)
    if algo == "sac":
        assert saved["log_entropy_coefficient"] == 0
        assert saved["replay"]["rows"] == 0
    assert {p.relative_to(source_dir): sha256(p.read_bytes()).hexdigest()
            for p in source_dir.rglob("*") if p.is_file()} == before


def test_v2_frozen_evaluation_uses_full_caps_and_configured_horizon(tmp_path):
    settings = config(steps=256)
    _, checkpoint, _ = start(tmp_path, settings)
    result = evaluate_goal_v2_run(tmp_path, settings, seeds=[1001], checkpoint_id=checkpoint.name)
    assert result["max_episode_steps"] == 8 and result["success"]["hold_s"] == 0.04
    assert len(result["episodes"]) == 32
    assert len({episode["target_yaw_rad"] for episode in result["episodes"]}) == 8
    assert result["speed_bands"][-1]["speed_norm_range_m_s"] == pytest.approx([0.35, 0.35])
    assert all(episode["length"] == 8 and episode["truncated"] for episode in result["episodes"])
    assert result == evaluate_goal_v2_run(tmp_path, settings, seeds=[1001], checkpoint_id=checkpoint.name)
    old = freeze_config(algo="ppo", steps=256, seed=1, goal_task={})
    assert effective_episode_steps(old) == 500 and not fork_weights_compatible(old, settings)
    changed = freeze_fork_config(old, steps=256, seed=2, changes={"goal_task_v2": task()})
    assert changed["contract"]["observation_dimensions"] == 19
    assert not fork_weights_compatible(old, changed)


def test_malformed_v2_rng_falls_back_to_older_checkpoint(tmp_path):
    settings = config(steps=768)
    _, newest, saved = start(tmp_path, settings, limit=512)
    saved["runtime_rng"]["python"] = []
    (newest / "manifest.json").write_text(json.dumps(saved))
    resumed, _, final = start(tmp_path, settings, attempt=2)
    assert final["step"] == 768
    assert any(event["type"] == "invalid_checkpoint" and newest.name in event["path"] for event in resumed)
    recovered = next(event for event in resumed if event["type"] == "restored")
    assert recovered["step"] == 256


def test_v2_evaluation_skips_component_axes_outside_the_configured_envelope(tmp_path):
    yaw_task = task()
    yaw_task["speed_curriculum"] = {**yaw_task["speed_curriculum"], "stages": [
        {"max_speed_m_s": cap, "max_horizontal_m_s": cap, "max_vertical_m_s": 0.0}
        for cap in (0.02, 0.06, 0.35)
    ]}
    settings = freeze_config(algo="ppo", steps=256, seed=42, checkpoint_interval=256, goal_task_v2=yaw_task)
    _, checkpoint, _ = start(tmp_path, settings)
    result = evaluate_goal_v2_run(tmp_path, settings, seeds=[1001], checkpoint_id=checkpoint.name)
    assert result["speed_bands"][-1]["speed_norm_range_m_s"] == pytest.approx([0.35, 0.35])
    assert len(result["rejected_probes"]) == 6
    assert {probe["velocity_direction"] for probe in result["rejected_probes"]} == {"up", "down"}


def test_unified_v2_restores_window_and_reports_the_same_progress(tmp_path):
    settings = freeze_config(algo="ppo", steps=512, seed=42, checkpoint_interval=256, cpu_threads=1, goal_task_v2={
        "max_episode_steps": 8, "success": {"hold_s": 0.04},
        "curriculum": {"window_episodes": 100, "success_threshold": 0.9},
    })
    first, _, saved = start(tmp_path, settings, limit=256)
    second, _, final = start(tmp_path, settings, attempt=2)
    before = saved["curriculum_state"]
    after = final["curriculum_state"]

    def process_events(events):
        return [event for event in events if event["type"] == "progress"]

    first_report = process_events(first)[-1]["curriculum_progress"]
    resumed_report = process_events(second)[0]["curriculum_progress"]
    assert first_report == resumed_report == {
        "stage": "A", "max_stage": "C", "window_episodes": 100, "success_threshold": 0.9,
        "success_count": sum(before["course_results"]), "sample_count": saved["episode_count"],
    }
    assert saved["episode_count"] > 0
    new_results = [episode["task_success"] for event in process_events(second) for episode in event["episodes"]]
    assert after["course_results"] == before["course_results"] + new_results
    assert len(after["course_results"]) == final["episode_count"]
    assert final["updates"] > saved["updates"]


def test_stable_scoring_resume_keeps_frozen_weights_and_records_step_gates(tmp_path):
    scoring = {"position_weight": 2.0, "early_arrival_max": 3.0, "sustained_hover_max": 7.0}
    settings = freeze_config(algo="ppo", steps=512, seed=42, cpu_threads=1, checkpoint_interval=256, goal_task_v2={
        "max_episode_steps": 16,
        "success": {"position_m": 1.0, "linear_speed_m_s": 10.0, "tilt_deg": 75.0, "yaw_error_deg": 180.0,
                    "angular_speed_rad_s": 10.0, "hold_s": 0.02},
        "scoring": scoring,
    })
    first, _, saved = start(tmp_path, settings, limit=256)
    resumed, _, latest = start(tmp_path, settings, attempt=2)
    assert saved["config"] == latest["config"] == settings
    assert saved["config_sha256"] == latest["config_sha256"]
    assert settings["goal_task_v2"]["scoring"] == scoring
    assert resumed[0]["type"] == "restored" and resumed[0]["step"] == 256
    assert latest["step"] == 512 and latest["updates"] > saved["updates"]
    episodes = [episode for events in (first, resumed) for event in events if event["type"] == "progress"
                for episode in event["episodes"]]
    assert any(episode["task_success"] and episode["sustained_hover_bonus"] > 0 for episode in episodes)
    for episode in episodes:
        assert episode["return"] == pytest.approx(episode["base_return"] + episode["early_arrival_bonus"]
                                                 + episode["sustained_hover_bonus"])
    traces = []
    for path in sorted(tmp_path.glob("reward-trace/*.jsonl.gz")):
        with gzip.open(path, "rt") as file:
            traces.extend(json.loads(line) for line in file)
    assert [row["step"] for row in traces] == list(range(1, 513))
    assert all(type(row["in_target_position_range"]) is bool and type(row["all_stability_conditions_met"]) is bool
               and isinstance(row["costs"], dict) for row in traces)
    assert all(row["reward"] == pytest.approx(sum(row["components"].values()), abs=1e-12) for row in traces)
