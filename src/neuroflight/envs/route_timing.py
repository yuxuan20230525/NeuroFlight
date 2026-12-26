"""Offline time parametrization of virtual routes, independent of policy outputs."""
import numpy as np

VERSION = "yaw-envelope-v1"


def envelope(frame, motion):
    """Static rotor reserve for pure yaw about COM, including asymmetric vehicles."""
    arms = np.array([r.position for r in frame.rotors]) - frame.com
    mixer = np.array([np.ones(4), arms[:, 1], -arms[:, 0],
                      [r.yaw_sign*r.yaw_moment_per_thrust for r in frame.rotors]])
    # Solve once for N per unit of resultant acceleration and N per rad/s².
    rhs = np.zeros((4, 2))
    rhs[0, 0] = frame.mass
    rhs[1:, 1] = np.asarray(frame.inertia)[:, 2]
    try:
        lift, yaw = np.linalg.solve(mixer, rhs).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("机型不能独立分配偏航力矩。") from exc
    limits = dict(version=VERSION, gravity=frame.gravity, lift=lift.tolist(), yaw=np.abs(yaw).tolist(),
                  thrust=[r.max_thrust for r in frame.rotors], utilization=.8)
    limit = min(motion["max_yaw_acceleration_rad_s2"], float(authority(limits, frame.gravity)))
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("悬停时无可用的偏航力矩余量。")
    # Keep the envelope below both the user limit and 80% of trim authority.
    tau = max(max(r.time_constant_up, r.time_constant_down) for r in frame.rotors)
    limits.update(yaw_acceleration_rad_s2=limit, yaw_jerk_rad_s3=limit/max(4*tau, .10))
    return limits


def authority(limits, resultant):
    trim = np.asarray(resultant)[..., None] * limits["lift"]
    reserve = np.minimum(trim, limits["thrust"] - trim)
    return limits["utilization"] * np.min(reserve / np.maximum(limits["yaw"], 1e-12), axis=-1)


def budget_seconds(spec, length, motion):
    """Preflight estimate for the sharpest smoothstep turn, verified again per route."""
    from .weave import _RAMP
    timing = motion["timing"]
    k = spec["curvature_max_m_inv"]
    # At constant speed the maxima of dκ/ds and d²κ/ds² scale as 1/ramp and 1/ramp².
    speed = min((timing["yaw_acceleration_rad_s2"] * _RAMP/(1.5*k))**.5,
                (timing["yaw_jerk_rad_s3"] * _RAMP**2/(6*k))**(1/3),
                (motion["max_acceleration_m_s2"]/k)**.5,
                (motion["max_jerk_m_s3"]/(k*k+1.5*k/_RAMP))**(1/3))
    return length/speed


def _yaw_ratio(rates, dt, cap, motion):
    alpha = np.diff(rates, prepend=0.)/dt
    yaw_jerk = np.diff(alpha, append=0.)/dt
    return np.maximum.reduce((
        np.abs(rates)/motion["max_yaw_rate_rad_s"],
        np.sqrt(np.abs(alpha)/np.maximum(cap, 1e-12)),
        np.cbrt(np.abs(yaw_jerk)/motion["timing"]["yaw_jerk_rad_s3"]),
    ))


def ratios(velocity, vz, rates, dt, motion, heading=None):
    """Dimensionless local time stretch required at each actual control sample."""
    limits = motion["timing"]
    v = np.column_stack((velocity.real, velocity.imag, vz))
    acc = np.diff(v, axis=0, prepend=v[:1])/dt
    jerk = np.diff(acc, axis=0, append=np.zeros((1, 3)))/dt
    total = np.linalg.norm(acc + [0., 0., limits["gravity"]], axis=1)
    available = authority(limits, total)
    cap = np.minimum(available, limits["yaw_acceleration_rad_s2"])
    yaw = _yaw_ratio(rates, dt, cap, motion)
    if heading is not None:
        # The central gradient can conceal a short reversal. Check the actual
        # unwrapped angle increments as well, including the transition to rest.
        increments = np.diff(heading, prepend=heading[0])/dt
        demand = _yaw_ratio(np.append(increments, 0.), dt, np.append(cap, cap[-1]), motion)
        yaw = np.maximum(yaw, np.maximum(demand[:-1], demand[1:]))
    return np.maximum.reduce((
        np.sqrt(np.linalg.norm(acc, axis=1)/motion["max_acceleration_m_s2"]),
        np.cbrt(np.linalg.norm(jerk, axis=1)/motion["max_jerk_m_s3"]),
        yaw,
        np.where(available <= 0, 1.25, 0.),
    ))


def inverse_clock(grid, timeline, density, x):
    """Invert the integrated linear time density with continuous velocity."""
    ds = grid[1]
    i = np.clip(np.searchsorted(timeline, x, side="right")-1, 0, len(grid)-2)
    delta = x - timeline[i]
    value = np.sqrt(density[i]**2 + 2*(density[i+1]-density[i])*delta/ds)
    return np.clip(grid[i] + 2*delta/(density[i]+value), 0., grid[-1]), value


def _expand(grid, distance, ratio):
    # Spread local peaks upstream and downstream, including before a reversal.
    # Smooth the time density, never filter or clip the actual heading target.
    ds = grid[1]
    width = max(1, round(.07/ds))
    bins = np.zeros(len(grid))
    np.maximum.at(bins, np.rint(distance/ds).astype(int), np.where(ratio > .98, ratio*1.06-1, 0.))
    peaks = np.maximum.reduceat(bins, np.arange(0,len(grid),width))
    padded = np.pad(peaks, 2, mode="edge")
    spread = np.lib.stride_tricks.sliding_window_view(padded, 5).max(axis=1)
    extra = np.repeat(spread, width)[:len(grid)]
    kernel = np.hanning(8*width+1)
    return np.convolve(np.pad(extra, 4*width, mode="edge"), kernel/kernel.sum(), "valid")


def retime(grid, slow, evaluate, *, return_density=False):
    """Retry the same path at locally reduced speed until the discrete plan passes."""
    for attempt in range(12):
        result, ratio = evaluate(slow)
        if np.isfinite(ratio).all() and ratio.max() <= 1.:
            return slow if return_density else result
        if not np.isfinite(ratio).all():
            break
        if attempt >= 8:
            # Local dilation can move the limiting transition to the next bin.
            # Bound retries with a uniform time stretch of the same route.
            slow = slow * min(1.6, 1.05 * ratio.max())
            continue
        slow = slow * (1 + _expand(grid, result[0], np.minimum(ratio, 1.6)))
    raise ValueError("同一条航线重定时后仍超出机型动力学余量。")
