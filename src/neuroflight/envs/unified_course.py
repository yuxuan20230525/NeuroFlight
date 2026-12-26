"""Episode quotas, independent acceptance gates and resumable speed levels."""
from collections import Counter
from copy import deepcopy
from math import ceil, gcd

from .goal_task import _fields, _integer, _number
from .motion import MODES

VERSION = "unified-actor-v1"
TASKS = ("hover", "yaw", "transfer", "track", "race")
TRACKS = ("track", "race")
STAGES = ("A", "B", "C")
DEFAULT_MIX = {
    label: dict(zip(TASKS, counts, strict=True)) for label, counts in zip(
        STAGES, ((30, 20, 20, 30, 0), (20, 15, 15, 35, 15), (15, 10, 10, 25, 40)), strict=True)
}
DEFAULTS = {
    "version": VERSION, "mix_percent": DEFAULT_MIX,
    "speeds_m_s": {"A": [.43, .55], "B": [.60, .75], "C": [.85, 1.05]},
    "race_multiplier": 1.45, "task_min_samples": 5, "task_success_floor": .90,
    "mode_min_fraction": .15, "mode_success_floor": .75,
    "pause_probability": .35, "pause_s": 1., "endpoint_s": 8.,
    "max_acceleration_m_s2": 5., "max_jerk_m_s3": 48.,
    "max_yaw_rate_rad_s": 3., "max_yaw_acceleration_rad_s2": 24.,
    "gate_radius_m": .10,
    "yaw_practice_deg": {"A": 90., "B": 150., "C": 180.},
}


def freeze_course(raw, course):
    from .unified_reward import freeze_weights
    from .route_timing import VERSION as TIMING
    options = _fields(raw, DEFAULTS.keys() | {"weights", "timing"}, "统一 Actor 配置")
    settings = deepcopy({**DEFAULTS, **options})
    if "timing" in settings and settings["timing"] != TIMING:
        raise ValueError("未知的航线重定时版本。")
    if settings["version"] != VERSION:
        raise ValueError("统一 Actor 版本不兼容。")
    for key, bounds in {
        "race_multiplier": (1.01, 2.), "task_success_floor": (.75, 1.),
        "mode_min_fraction": (.15, 1 / len(MODES)), "mode_success_floor": (.75, 1.),
        "pause_probability": (0., 1.), "pause_s": (.1, 5.), "endpoint_s": (1., 15.),
        "max_acceleration_m_s2": (.1, 10.), "max_jerk_m_s3": (.1, 100.),
        "max_yaw_rate_rad_s": (.1, 6.), "max_yaw_acceleration_rad_s2": (.1, 60.),
        "gate_radius_m": (.01, .2),
    }.items():
        settings[key] = _number(settings[key], *bounds, key)
    from .goal_v2_task import DEFAULT_COURSE
    window = course["window_episodes"]
    if window != DEFAULT_COURSE["window_episodes"] or course["success_threshold"] != DEFAULT_COURSE["success_threshold"]:
        raise ValueError("统一 Actor 须按最近 100 回合联合成功率严格超过 90% 推进。")
    minimum = _integer(settings["task_min_samples"], 5, window, "任务最少回合")
    last = 0.
    for field in ("mix_percent", "speeds_m_s", "yaw_practice_deg"):
        if _fields(settings[field], set(STAGES), field).keys() != set(STAGES):
            raise ValueError("必须给出 A、B、C 三阶段设置。")
    for stage in STAGES:
        previous = settings["yaw_practice_deg"][STAGES[STAGES.index(stage)-1]] if stage!="A" else 30.
        settings["yaw_practice_deg"][stage] = _number(settings["yaw_practice_deg"][stage], previous, 180., "航向专项范围")
        mix = _fields(settings["mix_percent"][stage], set(TASKS), "任务百分比")
        required = TASKS[:-1] if stage == "A" else TASKS
        if mix.keys() != set(TASKS) or sum(_integer(x, 0, 100, "任务百分比") for x in mix.values()) != 100:
            raise ValueError("五类任务百分比之和须为 100。")
        if (stage == "A" and mix["race"]) or any(mix[k]*window < 100*minimum for k in required):
            raise ValueError("A 不启用穿越，所有启用任务须满足窗口最少样本数。")
        n = window * sum(mix[t] for t in TRACKS) // 100
        if ceil(n*settings["mode_min_fraction"])*len(MODES) > n:
            raise ValueError("轨迹子集不足以覆盖三种航向。")
        speeds = settings["speeds_m_s"][stage]
        if not isinstance(speeds, list) or not 1 <= len(speeds) <= 12:
            raise ValueError("每阶段须有 1 至 12 个速度档。")
        for j, value in enumerate(speeds):
            last = speeds[j] = _number(value, max(.4, last + 1e-6), 1.5, "递增速度档")
        cap = last * (settings["race_multiplier"] if mix["race"] else 1.)
        if cap * route_specs()[STAGES.index(stage)]["curvature_max_m_inv"] > settings["max_yaw_rate_rad_s"]:
            raise ValueError("速度档与切向转弯速率上限不兼容。")
    settings["weights"] = freeze_weights(options.get("weights", {}))
    return settings


def route_specs():
    return [dict(shape="weave-v1", repeats=11, span_m=span, curvature_max_m_inv=bend,
                 turn_span_m=turn, height_amplitude_m=z, height_wavelength_m=wave)
            for span, bend, turn, z, wave in ((2., 1.36, 1.68, .10, 14.),
                                             (3., 1.58, 1.40, .20, 10.),
                                             (5., 1.85, 1.10, .35, 7.))]


def summary(settings, stage, results, tasks, modes):
    rows = list(zip(tasks, modes, results, strict=True))
    motion_count = sum(t in TRACKS for t in tasks)

    def metric(values, count, floor):
        n = len(values)
        rate = sum(values)/n if n else None
        return dict(episodes=n, successes=sum(values), success_rate=rate,
                    required=count, passed=bool(n and n >= count and rate >= floor))

    return {
        "task_groups": {t: metric([ok for kind, _, ok in rows if kind == t],
                                  settings["task_min_samples"], settings["task_success_floor"])
                        for t in TASKS if settings["mix_percent"][stage][t]},
        "heading_modes": {m: metric([ok for kind, mode, ok in rows if kind in TRACKS and mode == m],
                                    ceil(motion_count*settings["mode_min_fraction"]), settings["mode_success_floor"])
                          for m in MODES},
        "headings_by_task": {
            name: {mode: metric([ok for t, m, ok in rows if t == name and m == mode],
                                ceil(tasks.count(name)*settings["mode_min_fraction"]),
                                settings["mode_success_floor"]) for mode in MODES}
            for name in TRACKS if settings["mix_percent"][stage][name]
        },
        "trajectory_count": motion_count,
    }


def draw_block(mix, rng):
    # The shortest exact ratio block limits starvation while retaining random order.
    divisor = gcd(*mix.values())
    block = [task for task in TASKS for _ in range(mix[task]//divisor)]
    rng.shuffle(block)
    return block


class MixedCourse:
    def __init__(self, settings):
        self.settings = settings
        self.level = 0
        self.tasks = []
        self.remaining = []
        self.modes = {kind: [] for kind in TRACKS}

    def draw(self, stage, rng):
        if not self.remaining:
            self.remaining = draw_block(self.settings["mix_percent"][stage], rng)
        task = self.remaining[-1]
        if task not in TRACKS:
            return task, "fixed"
        if not self.modes[task]:
            self.modes[task] = list(MODES)
            rng.shuffle(self.modes[task])
        return task, self.modes[task][-1]

    def finish(self, task, mode, window):
        if not self.remaining or self.remaining[-1] != task:
            raise RuntimeError("采样队列与已结束任务不匹配。")
        self.remaining.pop()
        if task in TRACKS:
            if self.modes[task].pop() != mode:
                raise RuntimeError("航向采样队列与已结束任务不匹配。")
        self.tasks = (self.tasks+[task])[-window:]

    def advance(self, current, maximum, results, modes):
        stage = STAGES[current-1]
        stats = summary(self.settings, stage, results, self.tasks, modes)
        if not all(row["passed"] for k in ("task_groups", "heading_modes") for row in stats[k].values()):
            return current
        if self.level + 1 < len(self.settings["speeds_m_s"][stage]):
            self.level += 1
        elif current < maximum:
            current += 1
            self.level = 0
        else:
            return current
        results.clear()
        modes.clear()
        self.tasks.clear()
        self.remaining.clear()
        for group in self.modes.values():
            group.clear()
        return current

    def snapshot(self):
        return deepcopy(dict(speed_level=self.level, task_window=self.tasks,
                             remaining=self.remaining, remaining_modes=self.modes))

    def restore(self, state, stage, mode_window):
        if not isinstance(state, dict) or state.keys() != self.snapshot().keys():
            raise ValueError("混合课程检查点格式无效。")
        mix = self.settings["mix_percent"][stage]
        level, tasks = state["speed_level"], state["task_window"]
        remaining, modes = state["remaining"], state["remaining_modes"]
        _integer(level, 0, len(self.settings["speeds_m_s"][stage])-1, "速度档")
        if (not isinstance(tasks, list) or len(tasks) != len(mode_window)
                or not isinstance(remaining, list)
                or any(t not in TASKS or not mix[t] for t in tasks+remaining)
                or any(t not in TRACKS and m != "fixed" for t,m in zip(tasks, mode_window))
                or any(n > mix[t]//gcd(*mix.values()) for t,n in Counter(remaining).items())
                or not isinstance(modes, dict) or set(modes) != set(TRACKS)
                or any(not isinstance(v, list) or any(m not in MODES for m in v)
                       or len(set(v)) != len(v) for v in modes.values())):
            raise ValueError("混合课程窗口或剩余配额损坏。")
        self.level, self.tasks, self.remaining, self.modes = deepcopy((level,tasks,remaining,modes))


def evaluation_missions(settings, stage, seeds):
    """Seeded exact task quotas for each independent panel, always on the stage's last gear."""
    import numpy as np

    rng = np.random.default_rng([seeds[0], STAGES.index(stage), 813])
    deck = MixedCourse(settings)
    level = len(settings["speeds_m_s"][stage]) - 1
    probes = []
    for _ in seeds:
        name, mode = deck.draw(stage, rng)
        probes.append((name, mode, level))
        deck.finish(name, mode, len(seeds))
    return probes
