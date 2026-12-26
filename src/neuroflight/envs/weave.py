"""Bounded random S-turns parameterized by 3-D arc length, for DIRECT simulation."""
from math import ceil, cos, pi, sin, tau

import numpy as np

from .goal_task import _number

SHAPE = "weave-v1"
FIELDS = {"curvature_max_m_inv", "turn_span_m", "height_amplitude_m", "height_wavelength_m"}
_DS = .025  # metres along the reference curve
_RAMP = .28  # smooth curvature transitions at both ends of each steering pulse


def freeze_weave(raw, length, speed, settings):
    if not FIELDS <= raw.keys():
        raise ValueError("三维随机航线缺少曲率、转向间距、高度振幅或波长。")
    curvature = _number(raw["curvature_max_m_inv"], 1.3, 1.9, "曲率上限（1/m）")
    span = _number(raw["turn_span_m"], 1., 1.8, "转向间距（m）")
    amplitude = _number(raw["height_amplitude_m"], 0., 1.5, "高度振幅（m）")
    wavelength = _number(raw["height_wavelength_m"], 5., 20., "高度波长（m）")
    if length < max(12., wavelength) or amplitude*tau*1.32/wavelength > .6:
        raise ValueError("三维随机航线须留出左右换向和完整升降的距离，且高度坡度不得超过 0.6。")
    if speed*curvature > settings["max_yaw_rate_rad_s"]:
        raise ValueError("转向过快，请增加每段步数或减小曲率。")
    return dict(curvature_max_m_inv=curvature, turn_span_m=span,
                height_amplitude_m=amplitude, height_wavelength_m=wavelength)


def _steering(rng, spec, length):
    """Join random signed curvature pulses. Backtrack at edges, never clip positions."""
    n = round(spec["turn_span_m"] * rng.uniform(.95, 1.05) / _DS)
    s = np.arange(n+1)*_DS
    u = np.minimum(1., np.minimum(s, s[-1]-s)/_RAMP)
    pulse = u*u*(3-2*u)
    integral = np.r_[0., np.cumsum(pulse[1:]+pulse[:-1])*_DS/2]
    levels = rng.uniform(.05, 1., 48)*spec["curvature_max_m_inv"]
    angles = np.r_[levels, -levels][:, None]*integral
    turns = angles[:, -1]
    target = ceil(length/s[-1])
    return s, angles, turns, target


def _headings(rng, spec, length, horizontal):
    """A bounded depth-first walk. No centre of rotation or predefined circuit."""
    s, angles, turns, count = _steering(rng, spec, length)
    tangent = np.exp(1j*angles)
    # The same vertical profile is used for planning and for the final integration.
    # Sample a few intermediate points as well as the end of each candidate.
    checks = np.arange(len(s)-2, -1, -6)
    stack = []
    chosen = []
    for _ in range(35*count):
        i = len(chosen)
        if i == count:
            break
        if len(stack) == i:
            pos, heading, sweep = chosen[-1][:3] if i else (0j, 0., 0.)
            scale = horizontal[i*(len(s)-1):i*(len(s)-1)+len(s)]
            v = tangent * scale
            offsets = np.cumsum((v[:, 1:]+v[:, :-1])*(_DS/2), axis=1)
            endpoints = pos + offsets*complex(cos(heading), sin(heading))
            # No uninterrupted turn may complete a revolution.
            viable = (abs(endpoints[:, checks]).max(axis=1) < 2.38)
            viable &= abs(sweep+turns) < 5.7
            candidates = np.flatnonzero(viable)
            rng.shuffle(candidates)
            stack.append([(endpoints[k, -1], heading+turns[k],
                           turns[k]+(sweep if sweep*turns[k] > 0 else 0.), k)
                          for k in candidates[:8]])
        if stack[-1]:
            chosen.append(stack[-1].pop())
        else:
            stack.pop()
            if not chosen:
                return None
            chosen.pop()
    if len(chosen) != count:
        return None
    selected = [k for _, _, _, k in chosen]
    starts = np.r_[0., np.cumsum(turns[selected])[:-1]]
    return np.r_[0., (starts[:, None]+angles[selected, 1:]).ravel()]


def spatial_curve(spec, seed, distance, speed, dt, rotation, settings):
    """Return horizontal path, heading, height offset and synchronized 3-D velocity."""
    length = spec["span_m"]*spec["repeats"]
    rng = np.random.default_rng([seed, 31])
    z_rng = np.random.default_rng([seed, 32])
    a = spec["height_amplitude_m"]*z_rng.choice([-1., 1.])
    w = tau/spec["height_wavelength_m"]*z_rng.uniform(.90, 1.1)
    q = w*z_rng.uniform(1.35, 1.8)

    def vertical(s):
        height = a*(.76*np.sin(w*s)+.24*np.sin(q*s))
        slope = a*(.76*w*np.cos(w*s)+.24*q*np.cos(q*s))
        return height, slope, np.sqrt(1.-slope**2)

    grid = np.arange(ceil((length+2.)/_DS)+1)*_DS
    horizontal = vertical(grid)[2]
    height, slope, fraction = vertical(distance)
    vz = speed*slope
    for _ in range(40):
        theta = _headings(rng, spec, length, horizontal)
        if theta is None:
            continue
        arc = grid[:len(theta)]
        # Integrate the interpolated turn rate, avoiding derivative jumps at grid knots.
        curvature = np.gradient(theta, _DS)
        k = np.interp(distance, arc, curvature)
        heading = rotation + np.r_[0., np.cumsum(np.diff(distance)*(k[1:]+k[:-1])/2)]
        turn = np.diff(heading)
        # A change of sign alone could be a tiny wiggle. Require meaningful turns both ways.
        if min(turn[turn > 0].sum(), -turn[turn < 0].sum()) < max(pi, .32*np.abs(turn).sum()):
            continue
        tangent = fraction*np.exp(1j*heading)
        path = np.r_[0j, np.cumsum(np.diff(distance)*(tangent[1:]+tangent[:-1])/2)]
        velocity = speed*tangent
        v = np.column_stack((velocity.real, velocity.imag, vz))
        acc = np.diff(v, axis=0)/dt
        jerk = np.diff(acc, axis=0)/dt
        if (np.max(np.abs(path)) < 2.42
                and np.linalg.norm(v, axis=1).max() <= settings["max_speed_m_s"]+1e-10
                and np.linalg.norm(acc, axis=1).max() <= settings["max_acceleration_m_s2"]
                and np.linalg.norm(jerk, axis=1).max() <= settings["max_jerk_m_s3"]
                and np.abs(turn).max()/dt <= settings["max_yaw_rate_rad_s"]):
            return path, heading, height, velocity, vz
    raise ValueError("无法生成符合换向、边界及三维运动限制的航线，请检查时长和转向设置。")
