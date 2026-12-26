"""Unified tracking reward. Each signed contribution is added exactly once."""
from math import acos, cos, dist, hypot, radians, sin

from .goal_task import _fields, _number
from .motion import rate_error

VERSION = "unified-reference-v1"
WEIGHTS = {
    "along": .30, "lateral": .34, "height": .36, "velocity": .15, "yaw": .18,
    "rate": .08, "tilt": .06, "smooth": .035, "saturation": .025, "waypoint": .08,
    "pace": 2.,
}


def freeze_weights(raw):
    values = {**WEIGHTS, **_fields(raw, WEIGHTS.keys(), "统一奖励权重")}
    weights = {k: _number(v, 0., 10. if k=="pace" else 1., k) for k,v in values.items()}
    if min(weights[k] for k in ("along","lateral","height","yaw","velocity")) <= 0:
        raise ValueError("统一奖励的位置、速度和航向项须为正数。")
    return weights


def _loss(ratio):
    return ratio**2 / (1. + ratio**2)


def costs(task, *, error, heading, velocity_error, yaw_error, rate_residual, tilt,
          action_delta2, max_command, waypoint=False, tracking=False):
    """Return non-negative actual deductions. SI units, radians and normalized actions."""
    w = task["unified"]["weights"]
    cfg, hold = task["trajectory"], task["success"]
    x,y,z = error
    directional = tracking and heading is not None
    c, s = (cos(heading), sin(heading)) if directional else (1., 0.)
    axes = (c*x+s*y, -s*x+c*y, z)
    radius2 = x*x+y*y+z*z
    scale = cfg["rmse_m"] if tracking else hold["position_m"]
    yaw_scale = radians(cfg["yaw_rmse_deg"] if tracking else hold["yaw_error_deg"])
    # Increase slope at the tail without charging a second 3-D position term.
    tail = max(0., radius2/cfg["p95_m"]**2 - 1.) if tracking else 0.
    denom = radius2 + scale**2/(1.+tail)
    # There is no preferred horizontal direction while stationary. In particular
    # do not let a random, unobserved route angle affect hover or initial recovery.
    horizontal = (w["along"] + w["lateral"]) / 2
    # With only the 1 cm scale the 0.5 m recovery signal is almost flat.
    # Allocate part of the same budget to the peak-error scale, never add a second penalty.
    gain = 1./denom if tracking else .70/denom + .30/(radius2 + cfg["peak_m"]**2)
    result = {
        "along": (w["along"] if directional else horizontal)*axes[0]**2*gain,
        "lateral": (w["lateral"] if directional else horizontal)*axes[1]**2*gain,
        "height": w["height"]*axes[2]**2*gain,
    }
    yaw_ratio = abs(yaw_error)/yaw_scale
    if tracking:
        yaw_ratio *= max(1., abs(yaw_error)/radians(cfg["yaw_peak_deg"]))
    result.update(
        velocity=w["velocity"]*_loss(velocity_error/(.20 if tracking else hold["linear_speed_m_s"]*4)),
        yaw=w["yaw"]*_loss(yaw_ratio),
        rate=w["rate"]*_loss(rate_residual/(.3 if tracking else hold["angular_speed_rad_s"]*8)),
        tilt=w["tilt"]*_loss(max(0., tilt-radians(20. if tracking else 0.))/radians(10. if tracking else 2.)),
        smooth=w["smooth"]*action_delta2/4,
        saturation=w["saturation"]*(max(0., max_command-.95)/.05)**2,
        waypoint=w["waypoint"]*_loss(hypot(x,y,z)/cfg["waypoint_m"]) if waypoint else 0.,
    )
    return result


def step_score(task, flight, step, state, command, delta2, yaw_error, up, terminated):
    if terminated:
        return {"failure": task["position_task"]["reward"]["failure_reward"]}, {}
    route = flight.route
    index = route.index(step)
    values = costs(task,
        error=tuple(a-b for a,b in zip(flight.position, state.position_world, strict=True)),
        heading=route.heading[index] if hypot(*flight.velocity[:2]) > 1.e-8 else None,
        velocity_error=dist(flight.velocity, state.linear_velocity_world),
        yaw_error=yaw_error, rate_residual=rate_error(state.orientation_xyzw, state.angular_velocity_body,
                                                       route.yaw_at(step)[1]),
        tilt=acos(up), action_delta2=delta2, max_command=max(map(abs, command)),
        waypoint=step in flight.remaining, tracking=flight.phase=="track")
    return {"baseline": 1., **{k:-v for k,v in values.items()}}, values


def score_summary(task, dt):
    horizon, scoring = task["max_episode_steps"],task["scoring"]
    w = task["unified"]["weights"]
    early, hold = scoring["early_arrival_max"], scoring["sustained_hover_max"]
    return {
        "version": VERSION, "max_episode_steps": horizon, "control_dt_s": dt, "control_hz": 1./dt,
        "nominal_duration_s": horizon*dt, "weights": dict(w, early_arrival_max=early, sustained_hover_max=hold),
        "formulas": {
            "base_step": "正常步 1 分减各项实际扣分。沿线、横向和高度共享三维误差分母，不叠加总位置扣分。",
            "recovery": "准备和末段的位置代价按 70% 精度尺度、30% 峰值尺度分配。静止时水平两轴等权。",
            "tracking": "速度与角速度扣除对应参考。移动时允许正常倾斜，停稳时按悬停精度评分。",
            "settlement": "失败步只计失败分。联合成功后才结算早到和持续悬停。按序穿门并通过精度验收才计速度分。",
            "pace": "速度分上限 × min(1, 按序通过的有效均速 / 本档速度上限)。",
        },
        "limits": {"base_step_max": 1., "base_episode_max": float(horizon),
                   "early_arrival_max": early, "sustained_hover_max": hold,
                   "episode_return_upper_bound": horizon+early+hold+w["pace"],
                   "attainability": "这是最长回合的保守上界。各任务按实际步数、航线及适用加分计算。"},
    }
