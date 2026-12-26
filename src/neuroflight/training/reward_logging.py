"""Publish reward trace artifacts without changing the training reward."""

from collections import deque
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


_FIRST = 4
_LAST = 8
_STRIDE = 50
_CONTEXT = 4
_DENSE_EPISODE_INTERVAL = 100
_FIELDS = {
    "time_s": "time_s",
    "physics_step": "physics_step",
    "position_error_m": "position_error_m",
    "target_yaw_rad": "target_yaw_rad",
    "yaw_rad": "yaw_rad",
    "yaw_error_rad": "yaw_error_rad",
    "in_target_position_range": "in_target_position_range",
    "all_stability_conditions_met": "all_stability_conditions_met",
}
_VECTOR_FIELDS = {
    "position_world_m": "position_world",
    "orientation_xyzw": "orientation_xyzw",
    "linear_velocity_world_m_s": "linear_velocity_world",
    "angular_velocity_body_rad_s": "angular_velocity_body",
    "action": "action",
    "thrust_commands_n": "thrust_commands_n",
    "actual_thrusts_n": "actual_thrusts_n",
}
_REVIEW_FIELDS = _FIELDS | _VECTOR_FIELDS


def annotate_review_row(trace: dict, info: dict) -> None:
    """Attach the environment's diagnostics before a vectorized auto-reset."""
    if "flight_phase" in info:
        for key in ("flight_phase", "target_position_m", "reference_velocity_world_m_s", "tracking_rmse_m"):
            trace[key] = info[key]
        if "reference_yaw_rate_rad_s" in info:
            trace["reference_yaw_rate_rad_s"] = info["reference_yaw_rate_rad_s"]
            trace["yaw_mode"] = info["yaw_mode"]
        if info.get("guidance_position_m") is not None and info["guidance_position_m"] != info["target_position_m"]:
            trace["guidance_position_m"] = info["guidance_position_m"]
            trace["guidance_limited"] = info["guidance_limited"]
    if info.get("first_peak_breach"):
        trace["first_peak_breach"] = True
    trace["arrival_event"] = bool(info.get("arrival_event"))
    trace["end_reason"] = info["end_reason"]
    for name, key in _REVIEW_FIELDS.items():
        if key in info:
            trace[name] = info[key]


def _json(value, *, scalar_converter=None) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"), default=scalar_converter)


def _publish(path: Path, write) -> None:
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".reward-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        write(staged)
        with staged.open("rb") as stream:
            os.fsync(stream.fileno())
        staged.rename(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish_reward_rows(root: Path, attempt_id: int, rows: list[dict], *, scalar_converter=None) -> None:
    if not rows:
        return

    def write(path):
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=4) as stream:
            for row in rows:
                stream.write(_json(row, scalar_converter=scalar_converter) + "\n")

    name = f"{attempt_id:08d}-{rows[0]['step']:012d}-{rows[-1]['step']:012d}.jsonl.gz"
    _publish(root / name, write)
    rows.clear()


def record_reward_logging(run_dir: Path, attempt_id: int, mode: str, start_step: int, configuration_sha256: str, *, unified=False) -> Path:
    """Record the policy in an attempt artifact, outside the learning contract."""
    roots = ("reward-samples", "reward-trace") if mode == "review" else ("reward-trace", "reward-samples")
    root = run_dir / roots[0]
    metadata = {
        "format_version": 1,
        "attempt_id": attempt_id,
        "start_step": start_step,
        "configuration_sha256": configuration_sha256,
        "mode": mode,
        "coverage": "sparse" if mode == "review" else "every_decision",
    }
    if mode == "review":
        metadata["sampling"] = {
            "first_decisions": _FIRST, "last_decisions": _LAST, "periodic_decisions": _STRIDE,
            "event_context_each_side": _CONTEXT,
            "event_fields": ["position_entry", "joint_entry", "arrival"] + (["first_peak_breach"] if unified else []),
            "dense_episode_interval": _DENSE_EPISODE_INTERVAL,
            "dense_episode_rule": "episode_index % interval == 0",
            "max_context_decisions_pending_at_checkpoint": _LAST,
            "vector_telemetry_at": ["first_decision", "terminal", "last_interrupted_decision",
                                    "periodic", "event_markers", "dense_episode"],
        }
    name = f"attempt-{attempt_id:08d}.json"
    path = root / name
    if (run_dir / roots[1] / name).exists():
        raise ValueError(f"奖励日志记录方式与已有恢复段不一致：{name}")
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != metadata:
            raise ValueError(f"奖励日志记录方式与已有恢复段不一致：{path.name}")
    else:
        _publish(path, lambda staged: staged.write_text(_json(metadata) + "\n", encoding="utf-8"))
    return root


class RewardReview:
    """Keep a bounded prefix, suffix, periodic samples, and event windows."""

    def __init__(self, root: Path, attempt_id: int):
        self.root = root
        self.attempt_id = attempt_id
        self._tail = deque()
        self._ready = []
        self._events = {}

    def _release_oldest(self, *, last_interrupted_decision: bool = False) -> None:
        row, reasons, markers = self._tail.popleft()
        if not reasons:
            return
        sample = {**row, "attempt_id": self.attempt_id, "sample_reasons": sorted(reasons)}
        if markers:
            sample["event_markers"] = sorted(markers)
        if (row["decision_step"] != 1 and not markers and not last_interrupted_decision
                and reasons.isdisjoint({"terminal", "periodic", "dense_episode"})):
            for name in _VECTOR_FIELDS:
                sample.pop(name, None)
        self._ready.append(sample)

    def _finish_tail(self, reason: str) -> None:
        for _, reasons, _ in self._tail:
            reasons.add(reason)
        while self._tail:
            self._release_oldest(last_interrupted_decision=reason == "attempt_end" and len(self._tail) == 1)
        self._events.clear()

    def _consume(self, row: dict) -> None:
        decision = row["decision_step"]
        reasons = set()
        if decision <= _FIRST:
            reasons.add("episode_start")
        if decision % _STRIDE == 0:
            reasons.add("periodic")
        if row["episode_index"] % _DENSE_EPISODE_INTERVAL == 0:
            reasons.add("dense_episode")

        events = ("position_entry", "joint_entry", "arrival")
        triggers = (row.get("in_target_position_range"), row.get("all_stability_conditions_met"), row["arrival_event"])
        if row.get("first_peak_breach") or "first_peak_breach" in self._events:
            events += ("first_peak_breach",)
            triggers += (row.get("first_peak_breach", False),)
        if len(self._tail) == _LAST:
            self._release_oldest()
        markers = set()
        self._tail.append((row, reasons, markers))
        for event, triggered in zip(events, triggers, strict=True):
            if triggered and event not in self._events:
                markers.add(event)
                self._events[event] = decision + _CONTEXT
                for previous, previous_reasons, _ in reversed(self._tail):
                    if previous["decision_step"] < decision - _CONTEXT:
                        break
                    previous_reasons.add(event)
            if decision <= self._events.get(event, 0):
                reasons.add(event)

        if row["end_reason"] is not None:
            reasons.add("terminal")
            if row["components"].get("early_arrival") or row["components"].get("sustained_hover"):
                reasons.add("bonus")
            self._finish_tail("episode_end")

    def consume(self, rows: list[dict]) -> None:
        """Read rows after their surrounding training wrappers finish decorating them."""
        for row in rows:
            self._consume(row)
        rows.clear()

    def flush(self, *, finished: bool = False) -> None:
        if finished:
            self._finish_tail("attempt_end")
        # Convert NumPy telemetry scalars only in rows selected for publication.
        publish_reward_rows(self.root, self.attempt_id, self._ready, scalar_converter=float)
