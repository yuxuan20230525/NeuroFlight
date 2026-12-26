"""Simulation-only reference generation. Time is the integer control step, never wall time."""
from dataclasses import dataclass
from math import ceil, cos, dist, hypot, isclose, radians, sin, sqrt, tau

import numpy as np

from .goal_task import _fields, _integer, _number
from .hover import HORIZONTAL_LIMIT_M
from .motion import VERSION as MOTION_VERSION, RandomRoute, freeze_motion, random_leg

STRICT_FIELDS = {"p95_m", "yaw_rmse_deg", "yaw_peak_deg"}
TRACKING_WEIGHTS = ("joint", "waypoint", "tail", "position_peak", "yaw_peak")
MSE_WEIGHTS = ("position_mse", "yaw_mse")
MSE_CLIP_RATIO = 4.0


def tracking_mse_penalties(weights, position_ratio, yaw_ratio):
    """Per-decision square loss in units of the two RMS gates, capped for outliers."""
    return {
        "tracking_position_mse": -weights["position_mse"] * min(abs(position_ratio), MSE_CLIP_RATIO)**2,
        "tracking_yaw_mse": -weights["yaw_mse"] * min(abs(yaw_ratio), MSE_CLIP_RATIO)**2,
    }


TRACKING_VERSION = "trajectory-v1"
TRACKING_OBS = "position-yaw-reference-velocity-v1"
STAGES = ("A", "B", "C")
SHAPES = ("line", "circle", "eight")
DEFAULT_HORIZON = 1500
DEFAULT_ROUTES = (
    {"shape": "line", "span_m": 1., "segment_steps": 300, "repeats": 1},
    {"shape": "line", "span_m": 2., "segment_steps": 350, "repeats": 2},
    {"shape": "line", "span_m": 5., "segment_steps": 600, "repeats": 1},
)
DEFAULTS = {
    "version": TRACKING_VERSION, "variant": "velocity", "settle_steps": 100,
    "rmse_m": .50, "peak_m": 1., "waypoint_m": .30,
    "velocity_weight": 0.1, "stages": DEFAULT_ROUTES,
}


GUIDANCE_VERSION = "velocity-lead-v1"
# Calibration on a frozen hover checkpoint. Deliberately opt-in for every new task.
GUIDANCE_PRESET = {
    "version": GUIDANCE_VERSION, "enabled": False,
    "forward_s": .88, "lateral_s": .22, "max_offset_m": 1.,
}
WORKBENCH_DEFAULTS = {**DEFAULTS, "circle_placement": "centered", "guidance": GUIDANCE_PRESET}


def freeze_guidance(raw):
    g = _fields(raw, GUIDANCE_PRESET.keys(), "速度补偿")
    if g.keys() != GUIDANCE_PRESET.keys() or g["version"] != GUIDANCE_VERSION or type(g["enabled"]) is not bool:
        raise ValueError("请指定版本、启用状态和完整的速度补偿参数。")
    return {**g, "forward_s": _number(g["forward_s"], 0., 3., "前向补偿（秒）"),
            "lateral_s": _number(g["lateral_s"], -3., 3., "侧向补偿（秒）"),
            "max_offset_m": _number(g["max_offset_m"], 1e-6, HORIZONTAL_LIMIT_M, "引导偏移上限（米）")}


def guidance_point(position, velocity, settings):
    """Policy target from the current planned velocity only. Keep the scoring point intact."""
    if not settings or not settings["enabled"]:
        return position, False
    vx, vy, _ = velocity
    a, b = settings["forward_s"], settings["lateral_s"]
    dx, dy = a*vx - b*vy, a*vy + b*vx
    size = hypot(dx, dy)
    if size == 0:
        return position, False
    scale = min(1., settings["max_offset_m"]/size)
    x, y, z = position
    px, py = x + scale*dx, y + scale*dy
    limit = HORIZONTAL_LIMIT_M
    return ((min(limit, max(-limit, px)), min(limit, max(-limit, py)), z),
            scale < 1. or max(abs(px), abs(py)) > limit)


def freeze_trajectory(raw, horizon, hold_s, dt):
    # Absent placement preserves existing frozen tasks and their configuration hashes.
    allowed = DEFAULTS.keys() | {"circle_placement", "guidance", "motion", "tracking_rewards"} | STRICT_FIELDS
    cfg = {**DEFAULTS, **_fields(raw, allowed, "轨迹跟踪")}
    if "guidance" in cfg:
        cfg["guidance"] = freeze_guidance(cfg["guidance"])
    if cfg.get("circle_placement", "nearest") not in ("nearest", "centered"):
        raise ValueError("圆形航线放置方式无效。")
    moving = cfg["version"] == MOTION_VERSION
    if moving:
        if cfg["variant"] != "velocity" or cfg.get("guidance", {}).get("enabled"):
            raise ValueError("随机航线需要参考速度，禁止开启补偿。")
        cfg["motion"] = freeze_motion(cfg.get("motion", {}))
    elif "motion" in cfg or cfg["version"] != TRACKING_VERSION or cfg["variant"] not in ("velocity", "position"):
        raise ValueError("不支持的轨迹或观测版本。")
    _integer(cfg["settle_steps"], 0, horizon, "准备步数")
    for key in ("rmse_m", "peak_m", "waypoint_m"):
        cfg[key] = _number(cfg[key], 1e-6, 10., key)
    cfg["velocity_weight"] = _number(cfg["velocity_weight"], 0., 100., "飞行速度误差权重")
    if cfg["peak_m"] < cfg["rmse_m"]:
        raise ValueError("轨迹峰值门槛不得小于 RMSE 门槛。")
    # Absence of all three new fields preserves the exact v1/v2 contracts and hashes.
    strict = bool(STRICT_FIELDS & raw.keys()) or "tracking_rewards" in raw
    if strict:
        required = STRICT_FIELDS | {"rmse_m", "peak_m", "waypoint_m"}
        if not moving or not required <= raw.keys():
            raise ValueError("三维轨迹严格验收需要完整的六项途中门槛及 23 维观测。")
        cfg["p95_m"] = _number(raw["p95_m"], 1e-6, cfg["peak_m"], "位置误差 P95（m）")
        cfg["yaw_peak_deg"] = _number(raw["yaw_peak_deg"], 1e-6, 180., "途中航向峰值（°）")
        cfg["yaw_rmse_deg"] = _number(raw["yaw_rmse_deg"], 1e-6, cfg["yaw_peak_deg"], "途中航向 RMSE（°）")
        # Keep dense precision costs synchronized with the RMS acceptance scales.
        cfg["motion"].update(position_scale_m=cfg["rmse_m"], yaw_scale_deg=cfg["yaw_rmse_deg"])
        weights = _fields(raw.get("tracking_rewards"), set(TRACKING_WEIGHTS + MSE_WEIGHTS), "途中奖惩")
        # Never introduce new terms when reopening a v3 snapshot.
        keys = TRACKING_WEIGHTS + (MSE_WEIGHTS if set(MSE_WEIGHTS) & weights.keys() else ())
        if set(weights) != set(keys):
            raise ValueError("请填写完整的途中奖惩，位置和航向均方扣分系数须同时提供。")
        cfg["tracking_rewards"] = {key: _number(weights[key], 0., 1., key) for key in keys}
    stages = cfg["stages"]
    if not isinstance(stages, (list, tuple)) or len(stages) != len(STAGES):
        raise ValueError("请填写 A、B、C 三组航线。")
    frozen = []
    for stage, defaults, edits in zip(STAGES, DEFAULT_ROUTES, stages, strict=True):
        if moving:
            leg = random_leg(edits, horizon, cfg["settle_steps"], dt, cfg["motion"])
            if cfg["settle_steps"] + leg["segment_steps"]*leg["repeats"] + ceil(hold_s/dt-1e-12) > horizon:
                raise ValueError("随机航线的终点保持时间不足。")
            if frozen and leg["repeats"]*leg["segment_steps"] != frozen[0]["repeats"]*frozen[0]["segment_steps"]:
                raise ValueError("各阶段应留出相同的终点悬停时间。")
            if strict and cfg["waypoint_m"] > leg["span_m"]*.4:
                raise ValueError("严格验收的航点容差不能超过每段弧长的 40%。")
            frozen.append(leg)
            continue
        leg = {**defaults, **_fields(edits, defaults.keys(), f"{stage} 航线")}
        if leg["shape"] not in SHAPES:
            raise ValueError("支持直线折返、圆形和八字形航线。")
        leg["span_m"] = _number(leg["span_m"], .1, 5., "航线跨度")
        steps = _integer(leg["segment_steps"], 4, horizon, "单段步数")
        n = _integer(leg["repeats"], 1, 1000, "段数")
        if cfg["settle_steps"] + steps*n + ceil(hold_s/dt - 1e-12) > horizon:
            raise ValueError(f"{stage} 航线准备和移动后，剩余步数不足以完成终点悬停。")
        frozen.append(leg)
    return {**cfg, "stages": frozen}


def quintic(u):
    """Progress and derivative. Both ends have zero velocity and acceleration."""
    return u**3 * (10 + u*(-15 + 6*u)), 30*u*u*(1-u)**2


@dataclass(frozen=True)
class Route:
    origin: tuple
    angle: float
    spec: dict
    settle: int
    dt: float

    @property
    def duration(self):
        return self.spec["segment_steps"] * self.spec["repeats"]

    @property
    def end(self):
        return self.settle + self.duration

    def at(self, step):
        """World position and analytic velocity. Curves never stop between laps."""
        t = min(self.duration, max(0, step - self.settle))
        length, count = self.spec["segment_steps"], self.spec["repeats"]
        shape, span = self.spec["shape"], self.spec["span_m"]
        if shape == "line":
            i = min(count-1, int(t // length))
            u, du = quintic((t-i*length)/length)
            if i % 2:
                u, du = 1-u, -du
            x, y, vx, vy = span*u, 0., span*du/(length*self.dt), 0.
        else:
            u, du = quintic(t/self.duration)
            a = tau*count*u if t < self.duration else 0.
            omega = tau*du/(length*self.dt)
            r = span/2
            x, vx = r*sin(a), r*cos(a)*omega
            if shape == "circle":
                y, vy = r*(1-cos(a)), r*sin(a)*omega
            else:
                y, vy = r*sin(2*a)/2, r*cos(2*a)*omega
        c, s = cos(self.angle), sin(self.angle)
        ox, oy, oz = self.origin
        return (ox+c*x-s*y, oy+s*x+c*y, oz), (c*vx-s*vy, s*vx+c*vy, 0.)

    def markers(self):
        # Test turns on the line and both sides of each loop, even when start == finish.
        count = self.spec["repeats"]
        if self.spec["shape"] == "line":
            return [self.settle + i*self.spec["segment_steps"] for i in range(1, count+1)]
        markers = []
        for i in range(count*2):
            target = (i+.5)/(2*count)
            lo, hi = 0, self.duration
            while lo < hi:
                mid = (lo+hi)//2
                if quintic(mid/self.duration)[0] < target:
                    lo = mid+1
                else:
                    hi = mid
            markers.append(self.settle+lo)
        return [*markers, self.end]

    def polyline(self, points=65):
        # The visual guide only needs one traversal, irrespective of repeat count.
        single = Route(self.origin, self.angle, {**self.spec, "repeats": 1}, 0, self.dt)
        return [single.at(i*single.duration/(points-1))[0] for i in range(points)]


def route_for(sample, cfg, dt):
    if "task_kind" in sample:
        from .unified_route import UnifiedRoute
        return UnifiedRoute(sample, cfg, dt)
    if "motion" in cfg:
        return RandomRoute(sample, cfg, dt)
    spec = cfg["stages"][STAGES.index(sample["course_stage"])]
    angle = tau * sample["sample_seeds"]["target_position"] / 2**32
    return Route(tuple(sample["target_position_m"]), angle, spec, cfg["settle_steps"], dt)


def fit_route(sample, cfg, dt, airframe, limits, *, route_factory=route_for):
    """Translate route and initial state together. Preserve offsets and validate the new pose."""
    from .goal_v2_task import safe_velocity
    from .hover import validate_target_position
    route = route_factory(sample, cfg, dt)
    span = route.spec["span_m"]
    c, s = cos(route.angle), sin(route.angle)
    if isinstance(route, RandomRoute):
        limits_xy = [(float(p.min()), float(p.max())) for p in (route.xy.real,route.xy.imag)]
    elif route.spec["shape"] == "line":
        dx, dy = span*c, span*s
        limits_xy = [(min(0., d), max(0., d)) for d in (dx, dy)]
    else:
        # Both curves fit in a disk of radius span/2.
        center = (-s, c) if route.spec["shape"] == "circle" else (0., 0.)
        limits_xy = [((v-1)*span/2, (v+1)*span/2) for v in center]
    start, origin = sample["initial_position_m"], sample["target_position_m"]
    for axis, (low, high) in enumerate(limits_xy):
        offset = start[axis]-origin[axis]
        extent = HORIZONTAL_LIMIT_M - .05
        left, right = -extent-min(low, offset), extent-max(high, offset)
        if left > right:
            raise ValueError("初始偏移和航线跨度无法同时放入仿真边界。")
        preferred = origin[axis]
        if isinstance(route, RandomRoute):
            # Leave tracking margin on both sides, including the sampled initial offset.
            preferred = (left+right)/2
        if route.spec["shape"] == "circle" and cfg.get("circle_placement") == "centered":
            preferred = -(low + high) / 2
        origin[axis] = min(right, max(left, preferred))
        start[axis] = origin[axis]+offset
    validate_target_position(airframe, origin)
    if not safe_velocity(airframe, start, sample["initial_rpy_rad"],
                         sample["initial_linear_velocity_world_m_s"], limits):
        from .goal_v2_task import draw_velocity
        rng = np.random.default_rng(sample["sample_seeds"]["initial_speed"])
        velocity = draw_velocity(airframe, rng, start, sample["initial_rpy_rad"], limits)
        sample.update(initial_linear_velocity_world_m_s=list(map(float, velocity)),
                      initial_speed_m_s=hypot(*velocity))


class TrackingEpisode:
    def __init__(self, route, cfg):
        self.route, self.cfg = route, cfg
        self.remaining = set(route.markers())
        self.markers = len(self.remaining)
        self.strict = "yaw_peak_deg" in cfg
        self.yaw_peak = self.waypoint_peak = 0.
        self.passed = self.n = self.saturated = 0
        self.sum2 = self.speed2 = self.peak = self.max_cross = 0.
        self.along2 = self.side2 = self.height2 = 0.
        self.limited_steps = 0
        self.guidance = cfg.get("guidance")
        self.moving = isinstance(route, RandomRoute)
        if self.moving:
            self.errors = []
            self.yaw2 = 0.
            self.over = self.worst = 0
        self.set_reference(0)

    def set_reference(self, k):
        self.position, self.velocity = self.route.at(k)
        self.aim, self.limited = guidance_point(self.position, self.velocity, self.guidance)
        self.phase = "settle" if k <= self.route.settle else "track" if k <= self.route.end else "hold"

    def telemetry(self):
        return {"reference_velocity_world_m_s": self.velocity, "flight_phase": self.phase,
                "guidance_position_m": self.aim, "guidance_limited": self.limited,
                "tracking_rmse_m": sqrt(self.sum2/self.n) if self.n else None}

    def score_step(self, k, error, yaw_error):
        """Signed shaping before record consumes the timed waypoint. Yaw is wrapped in radians."""
        if not self.strict or self.phase != "track":
            return {}
        cfg = self.cfg
        w = cfg["tracking_rewards"]
        yaw = abs(yaw_error)
        position_ratio = error / cfg["rmse_m"]
        yaw_ratio = yaw / radians(cfg["yaw_rmse_deg"])
        ratio = max(position_ratio, yaw_ratio)
        # A smooth per-sample tail loss; exact P95 remains a full-window statistic.
        tail = 1.-(cfg["p95_m"]/error)**2 if error > cfg["p95_m"] else 0.
        return {
            **(tracking_mse_penalties(w, position_ratio, yaw_ratio) if "yaw_mse" in w else {}),
            "tracking_joint": w["joint"]*max(0., 1.-ratio*ratio),
            "tracking_waypoint": (w["waypoint"]*(1.-(error/cfg["waypoint_m"])**2)
                                  / (1.+(error/cfg["waypoint_m"])**2) if k in self.remaining else 0.),
            "tracking_tail": -w["tail"]*tail,
            "tracking_position_peak": -w["position_peak"] if error > cfg["peak_m"] else 0.,
            "tracking_yaw_peak": -w["yaw_peak"] if yaw > radians(cfg["yaw_peak_deg"]) else 0.,
        }

    def record(self, k, state, command, error, yaw_error=0.):
        if self.phase != "track":
            return
        self.n += 1
        self.limited_steps += int(self.limited)
        self.sum2 += error**2
        self.speed2 += dist(self.velocity, state.linear_velocity_world)**2
        self.peak = max(error, self.peak)
        self.saturated += int(np.max(np.abs(command)) >= .99999)
        if self.moving:
            self.errors.append(error)
            # The environment provides the shortest signed yaw residual in radians.
            self.yaw2 += yaw_error**2
            self.yaw_peak = max(self.yaw_peak, abs(yaw_error))
            self.over = self.over+1 if error > self.cfg["rmse_m"] else 0
            self.worst = max(self.over,self.worst)
        if self.moving or self.route.spec["shape"] == "line":
            x, y, z = (p-q for p, q in zip(state.position_world, self.position, strict=True))
            angle = self.route.heading[self.route.index(k)] if self.moving else self.route.angle
            c, s = cos(angle), sin(angle)
            along, side = c*x+s*y, -s*x+c*y
            self.along2 += along*along
            self.side2 += side*side
            self.height2 += z*z
            self.max_cross = max(self.max_cross, hypot(side, z))
        if k in self.remaining:
            self.remaining.remove(k)
            # Never let a stationary aircraft pass a short out-and-back course.
            tolerance = min(self.cfg["waypoint_m"], self.route.spec["span_m"]*.4)
            self.waypoint_peak = max(self.waypoint_peak, error)
            self.passed += int(error <= tolerance)

    def metrics(self, truncated, hover):
        rmse = self.telemetry()["tracking_rmse_m"]
        line = self.n and (self.moving or self.route.spec["shape"] == "line")
        complete = truncated and self.passed == self.markers and self.n == self.route.duration
        accurate = (self.n == self.route.duration and rmse is not None and rmse <= self.cfg["rmse_m"]
                    and self.peak <= self.cfg["peak_m"])
        yaw_rmse = sqrt(self.yaw2/self.n) if self.moving and self.n else None
        p95 = float(np.percentile(self.errors,95)) if self.moving and self.n else None
        strict_metrics = {}
        if self.strict:
            # Missing steps cannot count as zero error or a passed gate.
            gates = None
            if self.n == self.route.duration:
                def within(value, limit):
                    return value <= limit or isclose(value, limit, rel_tol=1e-12)
                gates = {
                    "rmse_m": within(rmse, self.cfg["rmse_m"]),
                    "p95_m": within(p95, self.cfg["p95_m"]),
                    "peak_m": within(self.peak, self.cfg["peak_m"]),
                    "waypoint_m": self.passed == self.markers,
                    "yaw_rmse_deg": within(yaw_rmse, radians(self.cfg["yaw_rmse_deg"])),
                    "yaw_peak_deg": within(self.yaw_peak, radians(self.cfg["yaw_peak_deg"])),
                }
            accurate = gates is not None and all(gates.values())
            strict_metrics = {
                "tracking_gate_results": gates, "tracking_steps": self.n,
                "tracking_yaw_peak_rad": self.yaw_peak if self.n else None,
                "tracking_waypoint_peak_m": self.waypoint_peak if self.markers > len(self.remaining) else None,
            }
        return {
            **strict_metrics,
            **({"tracking_yaw_rmse_rad": yaw_rmse,
                "tracking_p95_m": p95,
                "tracking_longest_excess_s": self.worst*self.route.dt,
                "tracking_rmse_pass_cm": {str(cm): self.n == self.route.duration and rmse <= cm/100
                                           for cm in (10,8,5,3)}} if self.moving else {}),
            "waypoints_passed": self.passed, "waypoints_total": self.markers,
            "route_completed": complete, "tracking_precision_success": accurate,
            "hover_success": hover, "task_success": complete and accurate and hover,
            "tracking_rmse_m": rmse, "tracking_peak_m": self.peak if self.n else None,
            "tracking_speed_rmse_m_s": sqrt(self.speed2/self.n) if self.n else None,
            "tracking_along_rmse_m": sqrt(self.along2/self.n) if line else None,
            "tracking_lateral_rmse_m": sqrt(self.side2/self.n) if line else None,
            "tracking_height_rmse_m": sqrt(self.height2/self.n) if line else None,
            "guidance_limited_steps": self.limited_steps,
            "max_cross_track_m": self.max_cross if self.n and self.route.spec["shape"] == "line" else None,
            "action_saturation_rate": self.saturated/self.n if self.n else None,
        }


def evaluation_task(task, resolved, overrides):
    """An evaluation-only course; load model weights against the original config first."""
    from .goal_v2_task import freeze_goal_task_v2
    if "unified" in task:
        # Only the environment is replaced. The learner/actor is always built from
        # its own checkpoint, never from a baseline policy or control branch.
        baseline = _fields(overrides, {"baseline_task"}, "统一 Actor 基准复测").get("baseline_task")
        if not isinstance(baseline, dict) or "unified" in baseline:
            raise ValueError("统一 Actor 旧航线复测需要完整冻结的历史任务。")
        checked = freeze_goal_task_v2(resolved.airframe, baseline,
                                      initial_rpy_rad=resolved.scene["initial_rpy_rad"])
        route = checked.get("trajectory", {})
        strict = ("settle_steps", "rmse_m", "p95_m", "peak_m", "waypoint_m", "yaw_rmse_deg", "yaw_peak_deg")
        if (checked != baseline or "motion" not in route or route.get("variant") != "velocity"
                or route.get("guidance", {}).get("enabled") or checked["success"] != task["success"]
                or any(route.get(k) != task["trajectory"][k] for k in strict)
                or any(leg["repeats"] != 11 or leg["shape"] != "weave-v1" for leg in route["stages"])):
            raise ValueError("须使用同一 23 维契约、关闭补偿和相同严格标准的历史换向航线。")
        return checked
    edits = _fields(overrides, {"trajectory", "max_episode_steps"}, "航线评估")
    if not isinstance(edits.get("trajectory"), dict) or not task.get("precision"):
        raise ValueError("请为精度 PPO 提供轨迹评估配置。")
    if edits["trajectory"].get("variant", "position") not in ("position", "velocity"):
        raise ValueError("不支持的轨迹观测方式。")
    # Never claim the historical 19-D actor saw a reference velocity.
    variant = task.get("trajectory", {}).get("variant", "position")
    fallback = task["max_episode_steps"] if "trajectory" in task else DEFAULT_HORIZON
    # An explicit override can turn compensation off. A route-only edit keeps the trained adapter.
    route = {**edits["trajectory"], "variant": variant}
    if "guidance" in task.get("trajectory", {}):
        route.setdefault("guidance", task["trajectory"]["guidance"])
    if (route.get("version") == MOTION_VERSION) != ("motion" in task.get("trajectory", {})):
        raise ValueError("参考航向角速度观测契约不同，请选择匹配的评估航线。")
    settings = {**task, "max_episode_steps": edits.get("max_episode_steps", fallback), "trajectory": route}
    return freeze_goal_task_v2(resolved.airframe, settings, initial_rpy_rad=resolved.scene["initial_rpy_rad"])
