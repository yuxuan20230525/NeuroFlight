"""Pair a published checkpoint with step zero on its own stage and speed level."""
from collections import Counter
import fcntl
from hashlib import sha256
import json
from math import degrees
from statistics import fmean

from .artifacts import write_json
from .checkpoints import config_sha256, verify_fork_checkpoint
from .goal_v2_evaluation import reference_sensitivity_summary
from .precision_review import review_course
from .review_selection import SCREENING_SEED, PANEL_SIZE


def summarize(rows):
    moving = [r for r in rows if r["route_completed"] is not None]
    valid = [r for r in moving if r.get("tracking_gate_results") is not None]
    def mean(key):
        values = [r[key] for r in valid if r.get(key) is not None]
        return fmean(values) if values else None
    yaw = mean("tracking_yaw_rmse_rad")
    reference_sensitivity = reference_sensitivity_summary(rows)
    return dict(episodes=len(rows), completed=sum(r["completed_horizon"] for r in rows),
                moving=len(moving), full_windows=len(valid),
                tracking_passes=sum(bool(r["tracking_precision_success"]) for r in valid),
                hover_passes=sum(r["hover_success"] for r in rows),
                successes=sum(r["task_success"] for r in rows),
                failed_gates=dict(Counter(k for r in valid for k, v in r["tracking_gate_results"].items() if not v)),
                missed_space_gates=sum(r.get("passed_space_gates", 0)<r.get("space_gates", 0) for r in moving),
                yaw_rmse_deg=None if yaw is None else degrees(yaw),
                **({"reference_input_sensitivity": reference_sensitivity} if reference_sensitivity else {}),
                **{k:mean(k) for k in ("tracking_rmse_m","tracking_p95_m","tracking_peak_m",
                   "tracking_along_rmse_m","tracking_lateral_rmse_m","tracking_height_rmse_m")})


def paired_results(first, last):
    keys = ("seed", "task_kind", "speed_level", "speed_limit_m_s", "course_stage",
            "sample_seeds", "yaw_mode", "initial_position_m", "initial_rpy_rad",
            "initial_linear_velocity_world_m_s", "initial_angular_velocity_body_rad_s",
            "target_position_m", "target_yaw_rad", "route_spec", "stop_interval")
    if not first or len(first) != len(last) or any(
            a.get(k) != b.get(k) for a,b in zip(first,last) for k in keys):
        raise ValueError("不同航线、档位或起始状态不可配对。")
    def groups(rows):
        tasks = sorted({r["task_kind"] for r in rows})
        return dict(total=summarize(rows),
                    tasks={t:summarize([r for r in rows if r["task_kind"]==t]) for t in tasks},
                    headings={m:summarize([r for r in rows if r["task_kind"] in ("track","race")
                                            and r["yaw_mode"]==m])
                              for m in ("fixed","tangent","independent")})
    return dict(zero=groups(first), current=groups(last),
                recovered=[a["seed"] for a,b in zip(first,last) if not a["task_success"] and b["task_success"]],
                new_failures=[a["seed"] for a,b in zip(first,last) if a["task_success"] and not b["task_success"]])


def current_gear(folder, config, zero, latest):
    """Diagnostic only. Never publish to the qualification cache or workbench selection."""
    if not config["goal_task_v2"].get("unified"):
        raise ValueError("同档复核仅适用于统一 Actor。")
    out = folder/"precision-review"/"gear"
    out.mkdir(parents=True, exist_ok=True)
    with (out/"review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = verify_fork_checkpoint(folder,config,latest)["curriculum_state"]
        stage, level = state["course_stage"], state["mixed"]["speed_level"]
        seeds = list(range(SCREENING_SEED, SCREENING_SEED+PANEL_SIZE))
        prefix = f"{stage}-{level}-{seeds[0]}"
        panels = []
        for name in (zero, latest):
            saved = verify_fork_checkpoint(folder,config,name)
            if name == zero and saved["step"] != 0:
                raise ValueError("缺少第零步权重，不能以其他检查点替代。")
            path = out/f"{prefix}-{name}.json"
            data = (json.loads(path.read_text()) if path.exists() else
                    review_course(folder,config,seeds=seeds,checkpoint_id=name,
                                  stages=(stage,),diagnostic_level=level))
            # Fresh seeds and poses are tuples. Cached panels use JSON arrays.
            if not path.exists():
                data = json.loads(json.dumps(data, allow_nan=False))
            rows = data["stages"][stage]["rows"]
            manifest = folder/"checkpoints"/name/"manifest.json"
            if (data["checkpoint"] != f"checkpoints/{name}" or data["skipped"]
                    or data["model_sha256"] != saved["model_sha256"]
                    or data["manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest()
                    or data["config_sha256"] != config_sha256(config) or data["run_id"] != folder.name
                    or data["policy"] != "deterministic" or data["simulation"] != "PyBullet DIRECT"
                    or data["seeds"] != seeds or [r["seed"] for r in rows] != seeds
                    or data.get("diagnostic_level") != level or data["step"] != saved["step"]
                    or any(r["speed_level"] != level or r["course_stage"] != stage for r in rows)):
                raise ValueError("同档复核记录不匹配，已保留原文件。")
            if not path.exists():
                write_json(path,data)
            panels.append(data)
        report = dict(stage=stage, diagnostic_level=level, config_sha256=config_sha256(config),
                      checkpoints=[{k:d[k] for k in ("checkpoint","model_sha256","step")} for d in panels],
                      seeds=seeds, **paired_results(*(d["stages"][stage]["rows"] for d in panels)))
        target = out/f"{prefix}-{latest}-pair.json"
        if not target.exists():
            write_json(target,report)
        elif json.loads(target.read_text()) != report:
            raise ValueError("同档汇总已变更，保留原文件。")
        return report
