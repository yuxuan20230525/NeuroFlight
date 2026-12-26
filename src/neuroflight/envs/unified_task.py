"""Opt-in task contract. Frozen v2 configurations never enter this code."""
from copy import deepcopy
from math import ceil, radians

import numpy as np

from .goal_task import _fields
from .hover import validate_target_position
from .motion import MODES
from .unified_course import VERSION, STAGES, TRACKS, freeze_course, route_specs


def freeze_unified(airframe, raw, initial_rpy_rad):
    from .goal_v2_task import freeze_goal_task_v2
    allowed = {"unified","max_episode_steps","curriculum","position_task","success","speed_curriculum",
               "trajectory","precision","scoring","yaw_weight"}
    source = deepcopy(_fields(raw,allowed,"统一飞行"))
    supplied = source.pop("trajectory",None)
    settings = source.pop("unified")
    source.setdefault("max_episode_steps",12000)
    source.setdefault("precision",True)
    source.setdefault("scoring",{})
    source.setdefault("yaw_weight",0.)
    if source["yaw_weight"] != 0.:
        raise ValueError("请使用 unified.weights.yaw 设置航向项，不可叠加旧航向扣分。")
    if "initial_curriculum_stages" in source or (isinstance(source.get("speed_curriculum"), dict)
            and source["speed_curriculum"].keys() - {"stages"}):
        raise ValueError("统一 Actor 不支持旧式步数切换。")
    task = freeze_goal_task_v2(airframe,source,initial_rpy_rad=initial_rpy_rad)
    from .goal_task import _DEFAULT_REWARD
    from .precision import PROFILE
    if task["precision"] != PROFILE or task["position_task"]["reward"] != _DEFAULT_REWARD:
        raise ValueError("统一 Actor 只接受 unified.weights 奖励参数。")
    if task["precision"].get("bonus_mode")=="segments" or task["scoring"]["position_weight"] != 1.:
        raise ValueError("统一飞行仅支持严格成功结算和新版分轴权重。")
    u = task["unified"] = freeze_course(settings,task["curriculum"])
    period = airframe.physics_dt*airframe.control_substeps
    hold = u["endpoint_s"]
    if hold < task["success"]["hold_s"]:
        raise ValueError("末段需容纳完整保持时间。")
    motion = {k:u[k] for k in ("mode_min_fraction","mode_success_floor","max_acceleration_m_s2",
                                "max_jerk_m_s3","max_yaw_rate_rad_s","max_yaw_acceleration_rad_s2")}
    motion.update(yaw_modes=list(MODES),max_speed_m_s=u["speeds_m_s"]["C"][-1]*u["race_multiplier"],
                  turn_rates={k:min(motion["max_yaw_rate_rad_s"],r) for k,r in zip(STAGES,(.6,1.,1.6))})
    if "timing" in u:
        from .route_timing import envelope
        motion["timing"] = envelope(airframe, motion)
        motion["timing"]["maxima"] = {
            key: {k: u["speeds_m_s"][k][-1] * factor for k in STAGES}
            for key, factor in (("track", 1.), ("race", u["race_multiplier"]))
        }
    route = dict(version=VERSION,variant="velocity",settle_steps=100,
                 rmse_m=.05,p95_m=.10,peak_m=.20,waypoint_m=.10,yaw_rmse_deg=3.,yaw_peak_deg=10.,
                 motion=motion,stages=route_specs())
    if "trajectory" in raw and supplied!=route:
        raise ValueError("统一 Actor 航线由课程生成，不允许补偿、混合控制或修改严格判据。")
    task["trajectory"] = route
    for stage, spec, pos in zip(STAGES,route["stages"],task["position_task"]["stages"],strict=True):
        dz = max(.35,spec["height_amplitude_m"])
        lo,hi = pos["target_range_m"][2]
        for height in (lo-dz,hi+dz):
            validate_target_position(airframe,(0.,0.,height))
        # Conservative upper bound incl. two speed ramps, stop, settle and final hold.
        arc = spec["span_m"]*spec["repeats"]
        seconds = arc*(1+.32*spec["curvature_max_m_inv"])/u["speeds_m_s"][stage][0]
        if timing := motion.get("timing"):
            from .route_timing import budget_seconds
            seconds = max(seconds, budget_seconds(spec, arc, motion))
        if 100+ceil((seconds+10+u["pause_s"]+hold)/period) > task["max_episode_steps"]:
            raise ValueError("回合上限不足以容纳最慢档的航线和末段悬停。")
    return task


def set_mission(sample, settings, kind, mode, level, dt):
    stage = sample["course_stage"]
    rng = np.random.default_rng([sample["sample_seeds"]["initial_pose"], 532])
    if kind == "hover":
        sample["target_yaw_delta_rad"] = 0.
    elif kind == "yaw":
        # Recovery on both sides of pi is explicitly represented, even at low speed.
        cap = settings["yaw_practice_deg"][stage]
        lower = cap*(.94 if stage=="C" and rng.random()<.5 else .65)
        sample["target_yaw_delta_rad"] = float(rng.choice([-1.,1.])*radians(rng.uniform(lower,cap)))
    speed = settings["speeds_m_s"][stage][level]
    if kind=="race":
        speed *= settings["race_multiplier"]
    pause = kind in TRACKS and rng.random() < settings["pause_probability"]
    sample.update(task_kind=kind,reference_mode=mode,speed_level=level,speed_limit_m_s=speed,
                  stop_steps=ceil(settings["pause_s"]/dt) if pause else 0)


def validate_mission(sample, settings, mix, dt):
    check = dict(sample)
    stage = sample["course_stage"]
    if not mix.remaining:
        raise ValueError("待开始回合缺少对应任务配额。")
    kind = mix.remaining[-1]
    if kind in TRACKS and not mix.modes[kind]:
        raise ValueError("待开始回合缺少航向配额。")
    set_mission(check,settings,kind,mix.modes[kind][-1] if kind in TRACKS else "fixed",mix.level,dt)
    if check!=sample or not settings["mix_percent"][stage][kind]:
        raise ValueError("待开始回合与混合课程档位、采样队列不匹配。")
