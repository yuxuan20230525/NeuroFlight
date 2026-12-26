from contextlib import closing
import json
import sqlite3

from neuroflight.workbench.training_curves import BUCKETS, Envelope, episode_curve


def test_envelope_retains_peak_and_low_without_publishing_every_point():
    envelope = Envelope(0, 10_000)
    for x in range(10_000):
        y = {45: -7, 1345: 15}.get(x, 0)
        envelope.add(x, y, 1)
    points = envelope.points()
    assert len(points) <= BUCKETS * 4
    assert min(point["y"] for point in points) == -7
    assert max(point["y"] for point in points) == 15
    assert [point["x"] for point in points] == sorted(point["x"] for point in points)


def test_curve_excludes_steps_dropped_by_restore_and_averages_before_sampling():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE attempts(run_id TEXT, attempt_id INTEGER, start_step INTEGER, status TEXT, end_step INTEGER);
            CREATE TABLE restorations(run_id TEXT, attempt_id INTEGER, step INTEGER);
            CREATE TABLE episodes(id INTEGER PRIMARY KEY, run_id TEXT, attempt_id INTEGER, metrics TEXT);
            INSERT INTO attempts VALUES('run',1,0,'interrupted',20),('run',2,10,'paused',18),('run',3,15,'failed',15);
            INSERT INTO restorations VALUES('run',2,10),('run',3,15);
        """)
        # The first restoration discards a 20-step sample. A subsequent failed
        # startup never loaded an earlier checkpoint and must not clip again.
        db.execute("DELETE FROM restorations WHERE attempt_id=3")
        for attempt, step, value, stage in ((1, 5, 1, "A"), (1, 10, 3, "A"), (1, 20, 90, "B"),
                                             (2, 12, 7, "A"), (2, 18, 9, "B")):
            db.execute("INSERT INTO episodes(run_id,attempt_id,metrics) VALUES('run',?,?)",
                       (attempt, json.dumps({"step": step, "return": value, "course_stage": stage, "speed_level": 0})))
        data = episode_curve(db, "run", "returns", 9, 20, 2)
        assert [(point["x"], point["y"]) for point in data["points"]] == [(10, 2), (12, 7), (18, 8)]
        assert data["markers"] == [
            {"x": 5, "label": "A 阶段 · 第 1 档"},
            {"x": 10, "label": "恢复训练"},
            {"x": 18, "label": "B 阶段 · 第 1 档"},
            {"x": 18, "label": "已暂停"},
        ]


def test_curve_route_uses_the_workstation_data_directory(tmp_path):
    from fastapi.testclient import TestClient

    from neuroflight.training.registry import Registry
    from neuroflight.workbench.server import create_app

    registry = Registry(tmp_path)
    with registry.connect() as db:
        db.execute("""INSERT INTO runs(id,config,status,attempt_id,step,created_at,updated_at)
                      VALUES('archived','{}','completed',1,42,100,200)""")
        db.execute("INSERT INTO attempts VALUES('archived',1,'completed',100,200,0,42)")
        db.execute("INSERT INTO episodes VALUES(1,'archived',1,1,0,'{}',?)",
                   (json.dumps({"step": 42, "return": 3.5}),))
        db.execute("INSERT INTO resource_samples VALUES(1,'archived',1,200,23.5,1024,2048)")
    with TestClient(create_app(data_dir=tmp_path)) as client:
        assert client.get("/api/training/runs/archived/curve?metric=returns").json()["points"] == [
            {"x": 42, "y": 3.5, "segment": "1"}
        ]
        assert client.get("/api/training/runs/archived/curve?metric=cpu").json()["points"] == [
            {"x": 0, "y": 23.5, "segment": "1"}
        ]
        assert client.get("/api/training/runs/archived/curve?metric=returns&start=46&end=47").json()["points"] == []
        assert client.get("/api/training/runs/archived/curve?metric=unknown").status_code == 422
        assert client.get("/api/training/runs/archived/curve?metric=returns&start=42&end=41").status_code == 422
