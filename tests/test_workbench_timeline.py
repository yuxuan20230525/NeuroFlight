import json

from neuroflight.training.registry import Registry
from neuroflight.workbench.training_timeline import _record_courses, _status, _timeline


def _episode(db, index, attempt, start, stage, level, success):
    sample = json.dumps({"course_stage": stage, "speed_level": level, "task_kind": "hover"})
    metrics = None if success is None else json.dumps({"step": start + 10, "length": 10, "task_success": success})
    db.execute("INSERT INTO episodes(run_id,attempt_id,episode_index,start_step,sample,metrics) VALUES(?,?,?,?,?,?)",
               ("course", attempt, index, start, sample, metrics))


def test_timeline_recovers_steps_without_double_counting_replayed_episodes(tmp_path):
    registry = Registry(tmp_path)
    config = {
        "resolved_physics": {"physics_dt_s": .004, "control_substeps": 5},
        "goal_task_v2": {"curriculum": {"initial_stage": "A", "max_stage": "C"},
                         "precision": {"yaw_levels_deg": {"A": [90], "B": [150], "C": [180]}},
                         "unified": {"mix_percent": {"A": {"race": 0}, "B": {"race": 20}, "C": {"race": 40}},
                                     "race_multiplier": 1.5,
                                     "speeds_m_s": {"A": [.5], "B": [.7, .8], "C": [.9, 1.]}}},
    }
    registry.create("course", config)
    with registry.connect() as db:
        db.execute("""INSERT INTO attempts(run_id,attempt_id,status,started_at,start_step)
                      VALUES('course',2,'running',10,10)""")
        _episode(db, 1, 1, 0, "A", 0, True)
        _episode(db, 2, 1, 10, "B", 0, False)
        _episode(db, 3, 1, 20, "B", 0, None)
        _episode(db, 2, 2, 10, "B", 0, True)
        db.execute("""UPDATE runs SET status='paused',step=20,attempt_id=2 WHERE id='course'""")
    gears = _timeline(tmp_path, "course", 0)["gears"]
    assert [(a["state"], a["first_step"], a["last_step"], a["episodes"]) for a in gears] == [
        ("passed", 0, 10, 1), ("current", 10, 20, 1),
        ("future", None, None, 0), ("future", None, None, 0), ("future", None, None, 0)]
    assert gears[1]["successes"] == 1 and gears[1]["sim_seconds"] == .2
    assert gears[1]["tasks"] == {"hover": {"successes": 1, "episodes": 1}}
    assert _status(registry)["run"] is None


def test_empty_and_legacy_timeline(tmp_path):
    registry = Registry(tmp_path)
    registry.create("legacy", {})
    assert _timeline(tmp_path, "legacy", 0) == {"available": False, "gears": []}
    with registry.connect() as db:
        rows, current = _record_courses(db, "legacy", {"A": [.5]}, .02, {})
    assert rows[0]["first_step"] is None and current is None
