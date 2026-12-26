"""独立 DIRECT 预览和单槽快照传输。"""

import asyncio
from contextlib import closing
import sqlite3
from multiprocessing import get_context
from time import monotonic
from uuid import uuid4

from neuroflight.configuration import ResolvedConfiguration, builtin_vehicle, resolve_pair
from neuroflight.training.managed_config import resolve_frozen_configuration
from .policy_preview import (
    Candidate, END_REASONS, FINAL_FIELDS, FLIGHT_WIDTH, GATE_WIDTH, PHASES, TRACK_WIDTH,
    gate_slots, policy_frames, select_preview,
)


VECTOR_FIELDS = (
    ("position_world", 3),
    ("orientation_xyzw", 4),
    ("linear_velocity_world", 3),
    ("angular_velocity_body", 3),
    ("rotor_speeds_rad_s", 4),
)
SAMPLE_WIDTH = 4 + sum(size for _, size in VECTOR_FIELDS)
POLICY_WIDTH = 12


def publish_sample(shared, sequence, tick, state, dt, extra):
    lock = shared.get_lock()
    if not lock.acquire(block=False):
        return False
    try:
        shared.get_obj()[:] = [
            sequence, tick, tick * dt, float(state.ground_contact),
            *(value for field, _ in VECTOR_FIELDS for value in getattr(state, field)), *extra,
        ]
    finally:
        lock.release()
    return True


def trim_frames(configuration):
    import pybullet as bullet
    from neuroflight.sim.pybullet.world import QuadrotorSimulation

    scene = configuration.scene
    with QuadrotorSimulation(configuration.airframe, trim_thrusts=configuration.trim_thrusts) as sim:
        state = sim.reset(position=scene["initial_position_m"],
                          orientation=bullet.getQuaternionFromEuler(scene["initial_rpy_rad"]))
        while True:
            yield state.step, state, (), configuration.airframe.physics_dt
            state = sim.step(configuration.trim_thrusts)


def preview_worker(configuration, shared, stop, pause, pause_confirmed, finished, candidate, stage):
    frames = policy_frames(candidate, configuration, stage) if candidate else trim_frames(configuration)
    with closing(frames):
        deadline = None
        for sequence, (tick, state, extra, delay) in enumerate(frames, 1):
            if stop.is_set():
                break
            def publish():
                return publish_sample(shared, sequence, tick, state, configuration.airframe.physics_dt, extra)

            published = publish()
            if delay is None:
                # Hold even a failed episode so the browser can inspect the final sample.
                while not published and not stop.wait(.01):
                    published = publish()
                finished.set()
                pause_confirmed.set()
                stop.wait()
                return
            if pause.is_set():
                while pause.is_set() and not stop.is_set():
                    if not pause_confirmed.is_set() and (published or publish()):
                        pause_confirmed.set()
                    stop.wait(0.01)
                pause_confirmed.clear()
                deadline = None
            if stop.is_set():
                break
            now = monotonic()
            deadline = max((deadline or now) + delay, now)
            while not stop.is_set() and not pause.is_set() and (remaining := deadline - monotonic()) > 0:
                stop.wait(min(remaining, 0.02))


class Preview:
    def __init__(self, configuration: ResolvedConfiguration, *, paused: bool = False,
                 candidate: Candidate | None = None, stage="C"):
        self.configuration = configuration
        self.policy = {**candidate.describe(), "stage": stage} if candidate else None
        self.profile = configuration.airframe.name
        self.session_id = uuid4().hex
        self.replaced = asyncio.Event()
        context = get_context("spawn")
        width = POLICY_WIDTH if candidate else 0
        if candidate and candidate.fixed_seed is not None:
            width += len(FINAL_FIELDS)
        if self.policy and "trajectory" in self.policy:
            width += TRACK_WIDTH
            task = candidate.review.get("preview_task", candidate.config["goal_task_v2"])
            if "unified" in task:
                width += FLIGHT_WIDTH + GATE_WIDTH * gate_slots(task, stage)
        self._samples = context.Array("d", SAMPLE_WIDTH + width)
        self._stop = context.Event()
        self._pause = context.Event()
        self._pause_confirmed = context.Event()
        self._finished = context.Event()
        if paused:
            self._pause.set()
        self._started = False
        self._closed = False
        self._process = context.Process(
            target=preview_worker,
            args=(configuration, self._samples, self._stop, self._pause, self._pause_confirmed, self._finished, candidate, stage),
            name="neuroflight-preview", daemon=True,
        )

    def start(self):
        self._process.start()
        self._started = True

    @property
    def alive(self) -> bool:
        return self._started and not self._closed and self._process.is_alive()

    @property
    def paused(self) -> bool:
        return self._pause_confirmed.is_set()

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    def request_pause(self, paused: bool) -> None:
        if paused:
            self._pause.set()
        else:
            self._pause.clear()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._started:
            self._stop.set()
            self._process.join(timeout=2)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2)
            if self._process.is_alive():
                self._process.kill()
                self._process.join()
        self._process.close()

    def latest(self) -> dict | None:
        if not self.alive:
            return None
        lock = self._samples.get_lock()
        if not lock.acquire(block=False):
            return None
        try:
            sequence, tick, sim_time, contact, *values = self._samples.get_obj()[:]
        finally:
            lock.release()
        if sequence == 0:
            return None
        airframe = self.configuration.airframe
        frame = {
            "schema_version": 1,
            "session_id": self.session_id,
            "sequence": int(sequence),
            "tick": int(tick),
            "sim_time_s": sim_time,
            "profile": self.profile,
            "ground_contact": bool(contact),
            "rotor_max_speeds_rad_s": [rotor.max_speed for rotor in airframe.rotors],
            "rotor_positions_body_m": [list(rotor.position) for rotor in airframe.rotors],
            "rotor_spin_directions": [rotor.spin for rotor in airframe.rotors],
            "collision_template": self.configuration.vehicle["collision_template"],
            "center_of_mass_body_m": list(airframe.com),
        }
        offset = 0
        for field, size in VECTOR_FIELDS:
            frame[field] = values[offset:offset + size]
            offset += size
        if self.policy:
            episode, seed, decision, x, y, z, yaw, error, yaw_error, hold, end, success = values[offset:offset + POLICY_WIDTH]
            frame["policy"] = {
                "episode": int(episode), "seed": int(seed), "decision_step": int(decision),
                "target_position_m": [x, y, z], "target_yaw_rad": yaw, "position_error_m": error,
                "yaw_error_rad": yaw_error, "hold_s": hold, "end_reason": END_REASONS[int(end)],
                "task_success": None if success < 0 else bool(success),
            }
            if self.policy["fixed_seed"] is not None:
                scores = values[-len(FINAL_FIELDS):]
                del values[-len(FINAL_FIELDS):]
                if success >= 0:
                    frame["policy"]["result"] = {key: score for key, score in zip(FINAL_FIELDS, scores, strict=True)
                                                  if score >= 0}
            if "trajectory" in self.policy:
                start = offset + POLICY_WIDTH
                phase, vx, vy, vz, rmse, passed, total, ax, ay, az, limited, *points = values[start:start+TRACK_WIDTH]
                frame["policy"]["tracking"] = {
                    "phase": PHASES[int(phase)], "velocity_m_s": [vx, vy, vz],
                    "rmse_m": rmse if rmse >= 0 else None, "passed": int(passed), "total": int(total),
                    "guidance_position_m": [ax, ay, az], "guidance_limited": bool(limited),
                    "guide_m": [points[i:i+3] for i in range(0, len(points), 3)],
                }
                flight = values[start+TRACK_WIDTH:]
                if flight:
                    from neuroflight.envs.motion import MODES
                    horizon, speed, mode, crossed, gates, radius = flight[:FLIGHT_WIDTH]
                    planes = flight[FLIGHT_WIDTH:FLIGHT_WIDTH + int(gates) * GATE_WIDTH]
                    frame["policy"]["tracking"].update(
                        horizon=int(horizon), speed_cap_m_s=speed, yaw_mode=MODES[int(mode)],
                        crossed_gates=int(crossed), space_gates=int(gates), gate_radius_m=radius,
                        gate_planes=[{"center_m": planes[i:i+3], "normal": planes[i+3:i+GATE_WIDTH]}
                                     for i in range(0, len(planes), GATE_WIDTH)],
                    )
        return frame


class PreviewConflict(RuntimeError):
    """当前预览状态无法执行操作。"""


async def _wait_for(preview: Preview, condition, operation: str) -> None:
    try:
        async with asyncio.timeout(25 if preview.policy and operation == "启动" else 8):
            while preview.alive and not condition():
                await asyncio.sleep(0.01)
    except TimeoutError as error:
        raise RuntimeError(f"等待预览{operation}超时。") from error
    if not preview.alive:
        raise RuntimeError(f"预览进程在{operation}时退出。")


class PreviewController:
    """保持旧预览运行，直到已验证的新会话可以接替它。"""

    def __init__(self, profile: str, data_dir=None):
        self.data_dir = data_dir
        self._source = "auto"
        self._route_options = {}
        self._candidate = None
        self._stage = "C"
        self._notice = None
        self.current: Preview | None = None
        self._last = resolve_pair(builtin_vehicle(profile))
        self._operations = asyncio.Lock()
        self._revision = uuid4().hex

    def status(self) -> dict:
        preview = self.current
        if preview is None:
            return {"status": "stopped", "session_id": None, "profile": None,
                    "vehicle": None, "scene": None, "message": None, "source": self._source,
                    "policy": None, "revision": self._revision, "finished": False,
                    "last_policy": {**self._candidate.describe(), "stage": self._stage} if self._candidate else None,
                    "fixed_seed": self._route_options.get("seed")}
        status = ("paused" if preview.paused else "running") if preview.alive else "failed"
        return {
            "status": status, "session_id": preview.session_id, "profile": preview.profile,
            "vehicle": preview.configuration.vehicle, "scene": preview.configuration.scene,
            "source": self._source, "policy": preview.policy, "notice": self._notice,
            "finished": preview.finished, "fixed_seed": self._route_options.get("seed"),
            "message": "预览进程已退出。" if status == "failed" else None,
            "revision": self._revision,
        }

    async def change(self, action: str, *, vehicle: dict | None = None, scene: dict | None = None,
                     revision: str | None = None, source: str | None = None, stage: str | None = None,
                     run_id: str | None = None, route: dict | None = None, selection: str | None = None,
                     preset: str | None = None, seed: int | None = None, reuse_model: bool = False) -> dict:
        async with self._operations:
            if revision is not None and revision != self._revision:
                raise PreviewConflict("预览已由其他操作更改，请刷新状态后重试。")
            current = self.current
            initial_snapshot = None
            if action in ("start", "reset"):
                running = current is not None and current.alive
                if action == "start" and running:
                    raise PreviewConflict("预览已启动，可使用重置应用配置。")
                if action == "reset" and not running:
                    raise PreviewConflict("请先启动预览，再执行重置。")
                mode = source or ("trim" if vehicle is not None or scene is not None else self._source)
                candidate = None
                notice = None
                options = dict(run_id=run_id, route=route, selection=selection, preset=preset, seed=seed)
                if mode != "trim":
                    if source is None:
                        options = self._route_options
                        reuse_model = options.get("seed") is not None
                    if reuse_model and self._candidate is None:
                        raise PreviewConflict("没有可以沿用的模型，请先选择实验。")
                    try:
                        candidate = await asyncio.to_thread(
                            select_preview, self.data_dir, mode, stage or self._stage, **options,
                            reuse=self._candidate if reuse_model else None)
                    except (ValueError, OSError, sqlite3.Error, RuntimeError) as error:
                        if mode != "auto":
                            if isinstance(error, ValueError):
                                raise
                            raise RuntimeError("无法读取已选检查点。") from error
                        notice = "无法读取评估记录，当前仅显示配平仿真。"
                    if not candidate and mode != "auto":
                        raise PreviewConflict("没有通过完整性校验的精度 PPO 评估记录。")
                    if not candidate and not notice:
                        notice = "尚无可用的精度 PPO 评估记录，当前仅显示配平仿真。"
                paused = action == "reset" and current.paused and not current.finished
                pair = resolve_frozen_configuration(candidate.config) if candidate else resolve_pair(
                    self._last.vehicle if vehicle is None else vehicle, self._last.scene if scene is None else scene)
                try:
                    initial_snapshot = await self._replace(pair, paused=paused, candidate=candidate, stage=stage or self._stage)
                except RuntimeError:
                    if mode != "auto" or not candidate:
                        raise
                    candidate = None
                    notice = "已评估的模型加载失败，当前仅显示配平仿真。"
                    initial_snapshot = await self._replace(self._last, paused=paused)
                self._source = "trajectory" if mode == "trajectory" else "best" if candidate else "trim"
                self._route_options = options if candidate else {}
                self._candidate = candidate
                self._stage = stage or self._stage
                self._notice = notice
            elif action in ("pause", "resume"):
                paused = action == "pause"
                if current is not None and current.finished:
                    raise PreviewConflict("冻结测试已结束，请重跑或解除冻结。")
                if current is None or not current.alive or current.paused == paused:
                    raise PreviewConflict("当前状态无法暂停。" if paused else "当前状态无法继续。")
                current.request_pause(paused)
                try:
                    await _wait_for(current, lambda: current.paused == paused, "暂停" if paused else "继续")
                except (RuntimeError, asyncio.CancelledError):
                    current.request_pause(not paused)
                    raise
            elif action == "stop":
                if current is None:
                    raise PreviewConflict("预览已经停止。")
                await self._remove()
            else:
                raise PreviewConflict("未知预览操作。")
            self._revision = uuid4().hex
            result = self.status()
            if initial_snapshot is not None:
                result["initial_snapshot"] = initial_snapshot
            return result

    async def _replace(self, configuration: ResolvedConfiguration, *, paused: bool, candidate=None, stage="C") -> dict:
        replacement = Preview(configuration, paused=True, candidate=candidate, stage=stage)
        try:
            replacement.start()
            await _wait_for(replacement, lambda: replacement.paused, "启动")
            initial_snapshot = replacement.latest()
            if initial_snapshot is None:
                raise RuntimeError("无法取得预览的初始状态。")
            if not paused:
                replacement.request_pause(False)
                await _wait_for(replacement, lambda: not replacement.paused, "启动")
        except BaseException:
            await asyncio.to_thread(replacement.close)
            raise
        previous = self.current
        self.current = replacement
        if not candidate:
            self._last = configuration
        if previous is not None:
            previous.replaced.set()
            await asyncio.to_thread(previous.close)
        return initial_snapshot

    async def _remove(self) -> None:
        previous = self.current
        self.current = None
        if previous is not None:
            previous.replaced.set()
            await asyncio.to_thread(previous.close)

    async def close(self) -> None:
        async with self._operations:
            await self._remove()
