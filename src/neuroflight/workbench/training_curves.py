"""Bounded historical curves built from recorded episode and resource metrics."""

from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
import json
from math import degrees, isfinite
import sqlite3

from fastapi import APIRouter, HTTPException, Query, Request

from neuroflight.training.artifacts import training_data_directory

router = APIRouter()
RATE_WINDOW = 20
BUCKETS = 300

NUMERIC = {
    "returns": "return", "length": "length", "position": "position_rmse_m",
    "path95": "tracking_p95_m", "tracking": "tracking_rmse_m", "tracking_peak": "tracking_peak_m",
    "waypointPeak": "tracking_waypoint_peak_m", "tracking_speed": "tracking_speed_rmse_m_s",
    "along": "tracking_along_rmse_m", "lateral": "tracking_lateral_rmse_m", "height": "tracking_height_rmse_m",
    "motionYaw": "tracking_yaw_rmse_rad", "motionYawPeak": "tracking_yaw_peak_rad",
    "arrival": "arrival_time_s", "stable_arrival": "stable_confirmation_s", "tail_hover": "tail_stable_s",
    "early_bonus": "early_arrival_bonus", "hover_bonus": "sustained_hover_bonus", "steady": "steady_state_error_m",
    "saturation": "action_saturation_rate",
}
RATES = {
    "route": "route_completed", "tracking_pass": "tracking_precision_success", "terminal": "hover_success",
    "success": "task_success", "precision": "position_precision_success", "angular": "angular_speed_success",
    "linear_hold": "linear_speed_success", "tilt_hold": "tilt_success", "position_hold": "position_success",
    "yaw_success": "yaw_success", "yaw_precision": "yaw_precision_success",
    "tracking_position": ("rmse_m", "p95_m", "peak_m", "waypoint_m"),
    "tracking_yaw": ("yaw_rmse_deg", "yaw_peak_deg"),
    "fixed": "task_success", "tangent": "task_success", "independent": "task_success",
}
RESOURCES = {"cpu": "cpu_percent", "rss": "rss_bytes", "disk": "bytes", "speed": "step"}
METRICS = NUMERIC.keys() | RATES.keys() | RESOURCES.keys()


def finite(value):
    return type(value) in (float, int) and isfinite(value)


def metric_value(episode, metric):
    if metric in NUMERIC:
        value = episode.get(NUMERIC[metric])
        if finite(value):
            if metric in ("motionYaw", "motionYawPeak"):
                return degrees(value)
            return value * 100 if metric == "saturation" else value
        return None
    key = RATES[metric]
    if isinstance(key, tuple):
        if "tracking_gate_results" not in episode:
            return None
        gates = episode["tracking_gate_results"]
        if gates is None:
            return False
        return all(gates[name] for name in key) if all(type(gates.get(name)) is bool for name in key) else None
    flag = episode.get(key)
    return flag if type(flag) is bool else None


@dataclass
class Envelope:
    lower: float
    upper: float
    buckets: dict = field(default_factory=dict)
    count: int = 0

    def add(self, x, y, segment):
        if not self.lower <= x <= self.upper or not finite(y):
            return
        index = min(BUCKETS - 1, int(BUCKETS * (x - self.lower) / max(1, self.upper - self.lower)))
        point = (self.count, x, y, str(segment))
        self.count += 1
        if index not in self.buckets:
            self.buckets[index] = [point] * 4
        else:
            bucket = self.buckets[index]
            if y < bucket[1][2]:
                bucket[1] = point
            if y > bucket[2][2]:
                bucket[2] = point
            bucket[3] = point

    def points(self):
        return [
            dict(x=x, y=y, segment=segment)
            for bucket in self.buckets.values()
            for _, x, y, segment in sorted(set(bucket))
        ]


def episode_rows(db, run_id):
    cursor = db.execute(
        "SELECT attempt_id, metrics FROM episodes WHERE run_id=? AND metrics IS NOT NULL ORDER BY id", (run_id,)
    )
    first = cursor.fetchone()
    if first is not None:
        yield first[0], json.loads(first[1])
        for attempt, payload in cursor:
            yield attempt, json.loads(payload)
        return

    for attempt, step, payload in db.execute(
        """SELECT attempt_id, step, payload FROM metrics WHERE run_id=?
           AND (json_array_length(json_extract(payload,'$.episodes'))>0
                OR json_extract(payload,'$.episode_return') IS NOT NULL
                OR json_extract(payload,'$.position_rmse_m') IS NOT NULL) ORDER BY id""", (run_id,)
    ):
        row = json.loads(payload)
        if row.get("episodes"):
            for episode in row["episodes"]:
                yield attempt, episode
        elif row.get("type") == "progress":
            yield attempt, {"step": step, "return": row.get("episode_return"), "position_rmse_m": row.get("position_rmse_m")}


def accepted_attempts(db, run_id, upper):
    """Earlier steps beyond a later restoration belong to a superseded trajectory."""
    cutoff = upper
    accepted = {}
    for attempt, start, restored in db.execute(
        """SELECT a.attempt_id,a.start_step,r.step FROM attempts a LEFT JOIN restorations r
           ON r.run_id=a.run_id AND r.attempt_id=a.attempt_id WHERE a.run_id=? ORDER BY a.attempt_id DESC""", (run_id,)
    ):
        accepted[attempt] = start, cutoff, restored
        if restored is not None:
            cutoff = min(cutoff, restored)
    return accepted


def episode_curve(db, run_id, metric, lower, upper, average):
    result = Envelope(lower, upper)
    rates, smoothing = deque(maxlen=RATE_WINDOW), deque(maxlen=average or 1)
    segment = gear = None
    markers = []
    accepted = accepted_attempts(db, run_id, upper)
    for attempt, episode in episode_rows(db, run_id):
        step = episode.get("step")
        start, cutoff, restored = accepted.get(attempt, (0, upper, None))
        if not finite(step) or not start <= step <= cutoff:
            continue
        if segment != attempt:
            if restored is not None or segment is not None:
                markers.append(dict(x=restored if restored is not None else start, label="恢复训练"))
            rates.clear()
            smoothing.clear()
            segment = attempt
        stage, level = episode.get("course_stage"), episode.get("speed_level")
        if stage is not None and type(level) is int and gear != (stage, level):
            marker_step = episode.get("start_step", step)
            markers.append(dict(x=marker_step, label=f"{stage} 阶段 · 第 {level + 1} 档"))
            gear = stage, level
        if metric in ("fixed", "tangent", "independent") and (
                episode.get("task_kind") not in ("track", "race") or episode.get("yaw_mode") != metric):
            continue
        value = metric_value(episode, metric)
        if metric in RATES:
            rates.append(value)
            if value is not None:
                recorded = [flag for flag in rates if flag is not None]
                value = 100 * sum(recorded) / len(recorded)
        if value is not None:
            smoothing.append(value)
            result.add(step, sum(smoothing) / len(smoothing), attempt)
    finished_status = {"paused": "已暂停", "stopped": "已停止", "interrupted": "已中断"}
    for attempt, status, step in db.execute(
        """SELECT attempt_id,status,end_step FROM attempts WHERE run_id=? AND end_step IS NOT NULL
           AND status IN ('paused','stopped','interrupted')""", (run_id,)
    ):
        _, cutoff, _ = accepted[attempt]
        if step <= cutoff:
            markers.append(dict(x=step, label=finished_status[status]))
    return dict(points=result.points(), scanned=result.count,
                markers=sorted((m for m in markers if m["x"] <= upper), key=lambda m: m["x"]))


def checkpoint_curve(db, folder, run_id, metric, lower, upper, average):
    from .training_timeline import _manifest_time

    result = Envelope(lower, upper)
    cursor = db.execute(
        """SELECT attempt_id,step,bytes,path FROM checkpoints WHERE run_id=? AND step<=?
           ORDER BY attempt_id,step""", (run_id, upper)
    )
    total = highest = 0
    previous = None
    accepted = accepted_attempts(db, run_id, upper)
    values = deque(maxlen=average or 1)
    for attempt, step, amount, path in cursor:
        if metric == "disk":
            total += amount or 0
            highest = max(highest, step)
            result.add(highest, total / 2**20, attempt)
            continue
        _, cutoff, _ = accepted.get(attempt, (0, upper, None))
        if step > cutoff:
            continue
        timestamp = _manifest_time(folder, path)
        if timestamp is None:
            continue
        if previous is not None:
            previous_attempt, previous_step, previous_time = previous
            if previous_attempt != attempt:
                values.clear()
            elif timestamp > previous_time and step > previous_step:
                values.append((step - previous_step) / (timestamp - previous_time))
                result.add(step, sum(values) / len(values), attempt)
        previous = attempt, step, timestamp
    return dict(points=result.points(), scanned=result.count, markers=[])


def resource_curve(db, run_id, metric, lower, upper, average):
    field = RESOURCES[metric]
    origin = db.execute(
        "SELECT measured_at FROM resource_samples WHERE run_id=? ORDER BY id LIMIT 1", (run_id,)
    ).fetchone()
    if not origin:
        return dict(points=[], scanned=0, markers=[])
    origin = origin[0]
    result = Envelope(lower, upper)
    values = deque(maxlen=average or 1)
    prev = None
    for attempt, stamp, value in db.execute(
        f"""SELECT attempt_id,measured_at,{field} FROM resource_samples
            WHERE run_id=? AND measured_at<=? ORDER BY id""", (run_id, origin + upper)
    ):
        if attempt != prev:
            values.clear()
            prev = attempt
        values.append(value if metric == "cpu" else value / 2**20)
        result.add(stamp - origin, sum(values) / len(values), attempt)
    return dict(points=result.points(), scanned=result.count, markers=[])


@router.get("/runs/{run_id}/curve")
def training_curve(run_id: str, request: Request, metric: str,
                   start: int = Query(ge=0, default=0),
                   end: int | None = Query(ge=0, default=None),
                   average: int = Query(ge=0, le=100, default=0)):
    if metric not in METRICS or end is not None and end < start:
        raise HTTPException(422, "曲线指标或范围无效。")
    try:
        root = training_data_directory(request.app.state.data_directory_override)
        with closing(sqlite3.connect((root / "experiments.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
            run = db.execute("SELECT step FROM runs WHERE id=?", (run_id,)).fetchone()
            if run is None:
                raise HTTPException(404, "找不到指定实验。")
            upper = run[0] if end is None else min(end, run[0])
            if metric in ("cpu", "rss"):
                upper = end if end is not None else db.execute(
                    "SELECT COALESCE(MAX(measured_at)-MIN(measured_at),0) FROM resource_samples WHERE run_id=?",
                    (run_id,),
                ).fetchone()[0]
            if metric in ("disk", "speed"):
                return checkpoint_curve(db, root / "experiments" / run_id, run_id, metric, start, upper, average)
            if metric in RESOURCES:
                return resource_curve(db, run_id, metric, start, upper, average)
            return episode_curve(db, run_id, metric, start, upper, average)
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(503, "实验曲线暂时不可读。") from error
