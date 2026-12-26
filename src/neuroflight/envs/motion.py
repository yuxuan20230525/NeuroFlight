"""Reproducible, bounded 3-D and legacy planar paths and heading commands for DIRECT only."""
from math import cos, hypot, pi, radians, sin, tau

import numpy as np

from . import weave
from .goal_task import _fields, _integer, _number

VERSION = "trajectory-v2"
OBSERVATION = "position-yaw-reference-rate-v2"
MODES = ("fixed", "tangent", "independent")
DEFAULT_MOTION = {
    "position_scale_m": .08, "angular_scale_rad_s": .12, "yaw_scale_deg": 4.,
    "hold_anchor": False, "blend_speed_m_s": .12, "blend_rate_rad_s": .15,
    "mode_min_fraction": .15, "mode_success_floor": .75,
    "yaw_modes": list(MODES), "yaw_amplitude_deg": 40.,
    "max_speed_m_s": .65, "max_acceleration_m_s2": .8, "max_jerk_m_s3": 1.5,
    "max_yaw_rate_rad_s": .85, "ramp_s": 3.,
}


def freeze_motion(raw):
    m = {**DEFAULT_MOTION, **_fields(raw, DEFAULT_MOTION.keys(), "连续机动")}
    if type(m["hold_anchor"]) is not bool:
        raise ValueError("悬停保护须为布尔值。")
    modes = m["yaw_modes"]
    if (not isinstance(modes, list) or not modes or any(k not in MODES for k in modes)
            or len(set(modes)) != len(modes)):
        raise ValueError("航向模式不能为空或重复。")
    m["yaw_modes"] = list(modes)
    for key in DEFAULT_MOTION.keys() - {"yaw_modes", "hold_anchor"}:
        hi = {"mode_min_fraction": 1 / len(modes), "mode_success_floor": 1., "yaw_amplitude_deg": 180.}.get(key, 100.)
        m[key] = _number(m[key], 0. if key.startswith("mode_") else 1e-6, hi, key)
    return m


def random_leg(spec, horizon, settle, dt, settings):
    fields = {"shape", "segment_steps", "repeats", "span_m"}
    if not isinstance(spec, dict) or spec.get("shape") not in ("random", weave.SHAPE):
        raise ValueError("23 维随机轨迹不支持直线、整圆或八字模板。请刷新工作站后使用随机航线预览。")
    spatial = spec["shape"] == weave.SHAPE
    fields |= weave.FIELDS if spatial else {"bend", "waves"}
    s = _fields(spec, fields, "随机航线")
    if missing := fields - s.keys():
        raise ValueError("随机航线缺少参数：" + "、".join(sorted(missing)))
    steps = _integer(s["segment_steps"], 10, horizon, "单段步数")
    n = _integer(s["repeats"], 1, 1000, "段数")
    span = _number(s["span_m"], .5, 10., "每段弧长")
    ramp = settings["ramp_s"]
    if (n*steps + settle >= horizon or n*steps*dt <= 2*ramp
            or n*span/(n*steps*dt-ramp) > settings["max_speed_m_s"]):
        raise ValueError("随机航线的时长不足或速度超限。")
    if spatial:
        extra = weave.freeze_weave(s, n*span, n*span/(n*steps*dt-ramp), settings)
        return dict(shape=weave.SHAPE, span_m=span, segment_steps=steps, repeats=n, **extra)
    return dict(shape="random", span_m=span, segment_steps=steps, repeats=n,
                bend=_number(s["bend"], .001, .26, "弯曲幅度"),
                waves=_number(s["waves"], 1., 6., "弯曲频率"))


def rate_error(orientation, omega, target_rate):
    """World vertical rotation expressed in FLU. Penalize tilt rates and excess spin."""
    x, y, z, w = orientation
    up = (2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))
    return hypot(*(a-target_rate*b for a, b in zip(omega, up, strict=True)))


def _progress(seconds, total, ramp):
    # Integral of a quintic speed ramp at both ends, constant speed in between.
    t = np.minimum(seconds, total-seconds)
    u = np.clip(t/ramp, 0., 1.)
    v = u**3*(10 + u*(-15 + 6*u))
    x = np.where(t < ramp, ramp*u**4*(2.5 + u*(-3 + u)), t-ramp*.5)
    return np.where(seconds <= total/2, x, total-ramp-x)/(total-ramp), v/(total-ramp)


class RandomRoute:
    """Sample a bounded curve using the frozen generator and independent heading seed."""
    def __init__(self, sample, cfg, dt):
        self.spec = cfg["stages"]["ABC".index(sample["course_stage"])]
        self.origin = tuple(sample["target_position_m"])
        self.settle, self.dt = cfg["settle_steps"], dt
        self.duration = self.spec["segment_steps"]*self.spec["repeats"]
        self.end = self.settle+self.duration
        m = cfg["motion"]
        self.seed = sample["sample_seeds"]["target_position"]
        rng = np.random.default_rng([self.seed, 23])
        mode_rng = np.random.default_rng([sample["sample_seeds"]["target_yaw"], 23])
        self.mode = str(mode_rng.choice(m["yaw_modes"]))
        self.yaw0 = sample["target_yaw_rad"]
        self.angle = float(rng.uniform(-pi, pi))
        length = self.spec["span_m"]*self.spec["repeats"]
        progress, speed = _progress(np.arange(self.duration+1)*dt, self.duration*dt, m["ramp_s"])
        distance = progress*length
        if self.spec["shape"] == weave.SHAPE:
            angle = self.yaw0 if self.mode == "tangent" else self.angle
            self.xy, self.heading, self.height, self.velocity, self.vz = weave.spatial_curve(
                self.spec, self.seed, distance, length*speed, dt, angle, m)
            self.angle = float(self.heading[0])
            self.curvature = float(np.max(np.abs(np.diff(self.heading)/np.maximum(np.diff(distance),1e-7))))
            if self.mode == "tangent":
                yaw = self.heading
            elif self.mode == "independent":
                sign = mode_rng.choice([-1., 1.])
                yaw = self.yaw0+sign*radians(m["yaw_amplitude_deg"])*np.sin(distance*tau/9.)
            else:
                yaw = np.full_like(distance, self.yaw0)
            self.rates = np.gradient(yaw, dt)
            self.rates[0] = self.rates[-1] = 0.
            if np.max(np.abs(self.rates)) > m["max_yaw_rate_rad_s"]:
                raise ValueError("随机航线的航向速率超限。")
            self.yaw = (yaw+pi)%tau-pi
            return
        self.height = self.vz = np.zeros_like(distance)
        # Historical radial generator. Preserve its random stream and numeric results.
        theta = np.linspace(0., length/1.18+1., max(4096, int(160*length)))
        for _ in range(40):
            direction = rng.choice([-1., 1.])
            a, b = rng.uniform(0., tau, 2)
            f = self.spec["waves"]*rng.uniform(.94, 1.06)
            k = self.spec["bend"]*rng.uniform(.88, 1.)
            base = 2.26/(1+k)
            r = base*(1+k*(.7*np.sin(f*theta+a)+.3*np.sin(1.47*f*theta+b)))
            curve = r*np.exp(1j*direction*theta)
            arc = np.r_[0.,np.abs(np.diff(curve)).cumsum()]
            if arc[-1] < length:
                continue
            path = np.interp(distance, arc, curve)
            heading = np.interp(distance, arc, np.unwrap(np.angle(np.gradient(curve))))
            rotation = self.yaw0-heading[0] if self.mode == "tangent" else self.angle
            path = (path-path[0])*np.exp(1j*rotation)
            heading += rotation
            velocity = length*speed*np.exp(1j*heading)
            acceleration = np.diff(velocity)/dt
            if (np.max(np.abs(acceleration)) > m["max_acceleration_m_s2"]
                    or np.max(np.abs(np.diff(acceleration)/dt)) > m["max_jerk_m_s3"]):
                continue
            if self.mode == "tangent":
                yaw = heading
            elif self.mode == "independent":
                sign = mode_rng.choice([-1., 1.])
                yaw = self.yaw0+sign*radians(m["yaw_amplitude_deg"])*np.sin(distance*tau/9.)
            else:
                yaw = np.full_like(distance, self.yaw0)
            rates = np.gradient(yaw, dt)
            rates[0] = rates[-1] = 0.
            if max(abs(rates.min()),abs(rates.max())) > m["max_yaw_rate_rad_s"]:
                continue
            self.xy, self.velocity, self.heading = path, velocity, heading
            self.yaw, self.rates = (yaw+pi)%tau-pi, rates
            self.angle = float(heading[0])
            self.curvature = float(np.max(np.abs(np.gradient(heading)/np.maximum(np.gradient(distance),1e-7))))
            break
        else:
            raise ValueError("未找到满足速度、加速度、加加速度及航向速率的曲线。")

    def index(self, step):
        return min(self.duration, max(0, int(step)-self.settle))

    def at(self, step):
        i = self.index(step)
        p, v = self.xy[i], self.velocity[i]
        x,y,z = self.origin
        return (x+float(p.real), y+float(p.imag), z+float(self.height[i])), (float(v.real), float(v.imag), float(self.vz[i]))

    def yaw_at(self, step):
        i = self.index(step)
        return float(self.yaw[i]), float(self.rates[i])

    def markers(self):
        return list(range(self.settle+self.spec["segment_steps"],self.end+1,self.spec["segment_steps"]))

    def polyline(self, points=65):
        return [self.at(round(i))[0] for i in np.linspace(self.settle,self.end,points)]


class VirtualPosition:
    """Simulation-only position stick adapter. No device access, no actuation."""
    def __init__(self, position, velocity, yaw, *, speed=.45, acceleration=.5, turn_rate=.5):
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.yaw, self.speed, self.accel, self.turn = yaw, speed, acceleration, turn_rate
        if (self.position.shape != (3,) or self.velocity.shape != (3,) or
                not np.isfinite([*self.position,*self.velocity,yaw,speed,acceleration,turn_rate]).all()
                or min(speed, acceleration, turn_rate) <= 0):
            raise ValueError("虚拟摇杆的初始参考和限制无效。")

    def advance(self, sticks, heading, dt):
        cmd = np.asarray(sticks, dtype=float)
        if (cmd.shape != (4,) or not np.isfinite(cmd).all() or max(abs(cmd)) > 1
                or not np.isfinite([heading, dt]).all() or dt <= 0):
            raise ValueError("需要有效的四路虚拟指令、航向和时间步。")
        forward,left,up,turn = cmd
        c,s = cos(heading),sin(heading)
        level = np.array([c*forward-s*left,s*forward+c*left])
        v = self.velocity.copy()
        change = self.accel*dt
        if np.any(level):
            v[:2] += level*change/max(1.,hypot(*level))
            v[:2] /= max(1.,hypot(*v[:2])/self.speed)
        else:
            v[:2] *= max(0.,1-change/max(hypot(*v[:2]),1.e-12))
        v[2] += np.clip(up*self.speed-v[2],-change,change)
        p = self.position+.5*(v+self.velocity)*dt
        if max(abs(p[:2])) > 2.95 or not .3 <= p[2] <= 2.95:
            raise ValueError("虚拟指令超出仿真范围。")
        self.position,self.velocity = p,v
        self.yaw = (self.yaw+turn*self.turn*dt+pi)%tau-pi
        return tuple(p),tuple(v),self.yaw,float(turn*self.turn)
