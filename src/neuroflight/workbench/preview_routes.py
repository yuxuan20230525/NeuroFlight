"""Independent DIRECT test missions. No preview geometry enters a training config."""

from functools import partial
from math import ceil, tau
from typing import NamedTuple

import numpy as np

from neuroflight.envs.unified_route import UnifiedRoute


class _Preset(NamedTuple):
    label: str
    description: str
    kind: str
    mode: str = "fixed"


_PRESETS = {
    "hover": _Preset("定点恢复", "从扰动初态回到悬停点，保持初始航向。", "hover"),
    "yaw": _Preset("原地转向", "恢复到目标点，同时完成大角度航向调整。", "yaw"),
    "transfer": _Preset("斜向转移", "固定航向，沿三维直线加速、减速，最终悬停。", "transfer"),
    "slalom": _Preset("波浪蛇形", "固定航向，沿起伏的 S 弯左右交替穿门。", "track"),
    "overpass": _Preset("立体八字", "两次通过交叉点时高度不同，机头沿航线转动。", "track", "tangent"),
    "helix": _Preset("双层螺旋", "沿椭圆螺旋先升后降，航向独立变化。", "track", "independent"),
    "restart": _Preset("中途悬停再起步", "三维随机换向，途中刹停并以固定航向再次起步。", "track"),
    "race-fixed": _Preset("高速穿越 · 固定航向", "以所选阶段的最高穿越档飞行，机头方向不变。", "race"),
    "race-tangent": _Preset("高速穿越 · 切向航向", "以最高穿越档飞行，机头指向航线切线。", "race", "tangent"),
    "race-independent": _Preset("高速穿越 · 独立航向", "以最高穿越档飞行，机头按独立指令转动。", "race", "independent"),
}


def preview_presets(config, stage):
    """Only offer missions supported by this stage and frozen observation contract."""
    settings = (config.get("goal_task_v2") or {}).get("unified")
    if not settings:
        return []
    mix = settings["mix_percent"][stage]
    return [dict(id=key, label=row.label, description=row.description)
            for key, row in _PRESETS.items() if mix[row.kind]]


def _shape(key, t, amplitude):
    if key == "slalom":
        return 3.8*t/tau + .38j*np.sin(1.5*t), amplitude*np.sin(t)
    if key == "overpass":
        return 2.15*np.sin(t) + .8j*np.sin(2*t), amplitude*(1-np.cos(t))/2
    if key == "helix":
        return 1.5*(np.cos(2*t)-1) + 1.15j*np.sin(2*t), amplitude*np.sin(t)
    raise ValueError("未知的三维测试航线。")


class _TestRoute(UnifiedRoute):
    """Replace only the spatial curve. The course planner still decides its clock."""

    def __init__(self, sample, cfg, dt, *, key):
        self.key = key
        sample["stop_steps"] = 0  # Separate continuous test paths from the restart probe.
        super().__init__(sample, cfg, dt)

    def _weave(self, rng, cfg, sample):
        xy, z = _shape(self.key, np.linspace(0., tau, 8193), self.spec["height_amplitude_m"])
        # Align the first tangent with the sampled heading on tangent missions.
        xy *= np.exp(1j*(self.angle - np.angle(xy[1]-xy[0])))
        arc = np.r_[0., np.cumsum(np.hypot(abs(np.diff(xy)), np.diff(z)))]
        length = arc[-1]
        grid = np.linspace(0., length, ceil(length/.01)+1)
        p, height = np.interp(grid, arc, xy), np.interp(grid, arc, z)
        tangent = np.interp(grid, arc, np.gradient(xy, arc))
        vertical = np.interp(grid, arc, np.gradient(z, arc))
        norm = np.hypot(abs(tangent), vertical)
        self.spec.update(shape=self.key, span_m=float(length/self.spec["repeats"]))
        # d(position)/d(arc length) is the unit velocity, before time scaling.
        self._schedule(rng, cfg["motion"], sample, grid, 1., p, np.unwrap(np.angle(tangent)), height,
                       tangent/norm, vertical/norm)


def _restart(sample, cfg, dt, *, duration):
    sample["stop_steps"] = ceil(duration/dt)
    return UnifiedRoute(sample, cfg, dt)


def reset_preview(env, *, seed, yaw_limit, preset):
    """Reset an isolated policy preview, preserving the original sampler for the default."""
    if preset is None:
        return env.reset(seed=seed, evaluation_yaw_deg=yaw_limit)
    task = env.v2_task
    stage = task.get("curriculum", {}).get("initial_stage")
    settings = task.get("unified")
    row = _PRESETS.get(preset) if isinstance(preset, str) else None
    if row is None or not settings or not settings["mix_percent"][stage][row.kind]:
        raise ValueError("测试航线不适用于该模型或课程阶段。")
    factory = None
    if preset in ("slalom", "overpass", "helix"):
        factory = partial(_TestRoute, key=preset)
    elif preset == "restart":
        factory = partial(_restart, duration=settings["pause_s"])
    level = len(settings["speeds_m_s"][stage])-1
    return env.reset(seed=seed, evaluation_yaw_deg=yaw_limit, mission=(row.kind, row.mode, level),
                     evaluation_route=factory)
