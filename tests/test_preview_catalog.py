"""Verify selection without running a simulator or mutating training artifacts."""
from hashlib import sha256
import json
import sqlite3

import pytest

from neuroflight.configuration import config_sha256
from neuroflight.training.managed_config import freeze_config, new_v2_task
from neuroflight.training.registry import Registry
from neuroflight.training.review_selection import PANEL_SIZE, SCREENING_SEED
from neuroflight.workbench.policy_preview import best_candidate
from neuroflight.workbench.preview_catalog import catalog, reviewed_candidate


def _run(registry, name, created, *, unified=True):
    cfg = freeze_config(algo="ppo", steps=768, seed=42, cpu_threads=1, checkpoint_interval=256,
                        goal_task_v2=new_v2_task({"unified": {}} if unified else {}, algo="ppo"))
    registry.create(name, cfg, metadata={"display_name": "模型 " + name})
    with registry.connect() as db:
        db.execute("UPDATE runs SET created_at=? WHERE id=?", (created, name))
    return cfg


def _publish(registry, name, cfg, step, successes=None, **overrides):
    """The catalog reads and checks bytes, but never deserializes the actor."""
    folder = registry.run_path(name)
    cp = f"00000001-{step:012d}"
    path = folder / "checkpoints" / cp
    path.mkdir(parents=True)
    model = (name + cp).encode()
    (path / "model.zip").write_bytes(model)
    digest = sha256(model).hexdigest()
    manifest = dict(config=cfg, config_sha256=config_sha256(cfg), step=step, checkpoint_id=cp,
                    files={"model.zip": {"sha256": digest}})
    raw = json.dumps(manifest).encode()
    (path / "manifest.json").write_bytes(raw)
    registry.event(name, 1, dict(type="checkpoint", path="checkpoints/" + cp, step=step, bytes=len(model)))
    if successes is None:
        return path

    task = cfg["goal_task_v2"]
    seeds = list(range(SCREENING_SEED, SCREENING_SEED + PANEL_SIZE))
    stages = {}
    for stage, count in zip("ABC", successes, strict=True):
        row = dict(episodes=PANEL_SIZE, successes=count, completed=PANEL_SIZE,
                   mean_return=1., mean_hold_s=1., mean_steady_m_full=.01,
                   yaw_limit_deg=task["precision"]["yaw_levels_deg"][stage][-1],
                   rows=[dict(seed=seed, completed_horizon=True, task_success=i < count)
                         for i, seed in enumerate(seeds)])
        if "unified" in task:
            group = dict(success_rate=count / PANEL_SIZE, passed=count >= .9 * PANEL_SIZE)
            row.update(speed_level=len(task["unified"]["speeds_m_s"][stage]) - 1,
                       task_groups={t: group for t in task["unified"]["mix_percent"][stage]},
                       heading_modes={m: group for m in task["trajectory"]["motion"]["yaw_modes"]})
        stages[stage] = row
    review = dict(policy="deterministic", simulation="PyBullet DIRECT", run_id=name, stages=stages,
                  config_sha256=config_sha256(cfg), evaluation_task_sha256=config_sha256(task),
                  checkpoint="checkpoints/" + cp, step=step, seeds=seeds,
                  manifest_sha256=sha256(raw).hexdigest(), model_sha256=digest)
    reviews = folder / "precision-review"
    reviews.mkdir(exist_ok=True)
    (reviews / f"{SCREENING_SEED}-{cp}.json").write_text(json.dumps({**review, **overrides}))
    return path


def test_catalog_chronology_baseline_and_latest_are_distinct(tmp_path):
    assert catalog(tmp_path) == {"models": []}
    assert not (tmp_path / "experiments.sqlite3").exists()
    db = Registry(tmp_path)
    # Insert in neither creation nor lexical order.
    _publish(db, "a", _run(db, "a", 30), 256)
    _publish(db, "z", _run(db, "z", 10, unified=False), 256, [100, 100, 100])
    cfg = _run(db, "b", 20)
    _publish(db, "b", cfg, 256, [97, 97, 97])
    _publish(db, "b", cfg, 512, [100, 100, 92])
    _publish(db, "b", cfg, 768)
    a, b, hover = catalog(tmp_path)["models"]
    assert [(m["number"], m["run_id"]) for m in (a, b, hover)] == [(3, "a"), (2, "b"), (1, "z")]
    assert a["best"] is None and a["latest"]["step"] == 256
    assert hover["kind"] == "hover" and hover["dimensions"] == 19 and hover["latest"] is None
    assert hover["best"]["step"] == 256 and hover["best"]["screening_passed"]
    assert b["display_name"] == "模型 b" and b["kind"] == "trajectory" and b["unified"]
    assert b["best"]["step"] == 256 and b["latest"]["step"] == 768
    assert b["best"]["stages"]["C"] == {"successes": 97, "episodes": PANEL_SIZE}
    assert set(b["presets"]) == set("ABC")
    assert reviewed_candidate(tmp_path, "b").review["checkpoint"] == b["best"]["checkpoint"]
    with pytest.raises(ValueError):
        reviewed_candidate(tmp_path, "a")
    _publish(db, "d", _run(db, "d", 40), 256)
    assert catalog(tmp_path)["models"][1:] == [a, b, hover]


def test_invalid_and_unrelated_reviews_never_become_best(tmp_path):
    db = Registry(tmp_path)
    cfg = _run(db, "route", 1)
    winner = _publish(db, "route", cfg, 256, [80, 81, 82])
    _publish(db, "route", cfg, 512, [100] * 3, diagnostic_level=0)
    _publish(db, "route", cfg, 768, [100] * 3, evaluation_task_sha256="wrong-task")
    model, = catalog(tmp_path)["models"]
    assert model["best"]["step"] == 256 and not model["best"]["screening_passed"]
    assert model["latest"]["step"] == 768
    (winner / "model.zip").write_bytes(b"corrupt")
    assert catalog(tmp_path)["models"][0]["best"] is None
    with pytest.raises(ValueError):
        reviewed_candidate(tmp_path, "route")
    with pytest.raises(ValueError):
        reviewed_candidate(tmp_path, "../route")


def test_deleted_or_invalidated_checkpoint_cannot_be_used(tmp_path):
    db = Registry(tmp_path)
    cfg = _run(db, "run", 1)
    _publish(db, "run", cfg, 256, [95] * 3)
    bad = _publish(db, "run", cfg, 512, [99] * 3)
    db.event("run", 1, dict(type="invalid_checkpoint", path="checkpoints/" + bad.name, message="invalid"))
    model, = catalog(tmp_path)["models"]
    assert model["latest"]["step"] == model["best"]["step"] == 256
    with db.connect() as conn:
        conn.execute("UPDATE run_metadata SET deleted_at=1 WHERE run_id='run'")
    assert catalog(tmp_path) == {"models": []}
    with pytest.raises(ValueError):
        reviewed_candidate(tmp_path, "run")


def test_pinning_latest_survives_new_checkpoint_without_falling_forward(tmp_path):
    from neuroflight.workbench.policy_preview import select_preview

    registry = Registry(tmp_path)
    config = _run(registry, 'dynamic', 1)
    old = _publish(registry, 'dynamic', config, 256)
    model = select_preview(tmp_path, 'trajectory', 'C', run_id='dynamic', preset='race-fixed', seed=0)
    _publish(registry, 'dynamic', config, 512)
    assert catalog(tmp_path)['models'][0]['latest']['step'] == 512
    reused = select_preview(tmp_path, 'trajectory', 'C', run_id='dynamic', preset='race-fixed', seed=0, reuse=model)
    assert reused == model and reused.review['step'] == 256
    with pytest.raises(ValueError):
        select_preview(tmp_path, 'trajectory', 'A', run_id='dynamic', preset='race-fixed', seed=0, reuse=model)
    (old/'manifest.json').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match="检查点"):
        select_preview(tmp_path, 'trajectory', 'C', run_id='dynamic', preset='race-fixed', seed=0, reuse=model)


def test_first_launch_preview_during_schema_install(tmp_path):
    database = tmp_path / "experiments.sqlite3"
    with sqlite3.connect(database) as initial:
        initial.execute("PRAGMA journal_mode=WAL")
        initial.execute("BEGIN IMMEDIATE")
        initial.execute("CREATE TABLE pending (id INTEGER)")
        assert best_candidate(tmp_path) is None
        assert catalog(tmp_path) == {"models": []}
        initial.rollback()
        assert initial.execute("PRAGMA user_version").fetchone() == (0,)
        assert initial.execute("SELECT name FROM sqlite_master").fetchall() == []
        initial.execute("CREATE TABLE unrelated (id INTEGER)")
        with pytest.raises(sqlite3.OperationalError):
            best_candidate(tmp_path)
