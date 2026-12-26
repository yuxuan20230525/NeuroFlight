"""正式训练的配置冻结与契约校验，供 CLI 与调度器轻量加载。"""

from math import isfinite
import re

import numpy as np

from neuroflight.configuration import ResolvedConfiguration, config_sha256, resolve_pair
from neuroflight.envs.hover import (
    ACTION_CONTRACT_VERSION, ENVIRONMENT_VERSION, HOVER_TARGET_M, OBSERVATION_CONTRACT_VERSION,
    normalize_target_position, validate_target_position,
)
from neuroflight.sim.pybullet.airframe import Vec3

from .artifacts import runtime_versions
from . import reference_contract


LEGACY_CONFIG_VERSION = 1
CONFIG_VERSION = 2
RETARGET_CONFIG_VERSION = 3
EPISODE_CONFIG_VERSION = 4
V2_CONFIG_VERSION = 5
DEFAULT_PPO_EPISODE_STEPS = 500
SAC_POLICY_WARMUP = "policy"
PPO_ROLLOUT = 256
NETWORK = (32, 32)
PPO_SETTINGS = {"n_steps": PPO_ROLLOUT, "batch_size": 64, "n_epochs": 2, "learning_rate": 3e-4}
STABLE_ARRIVAL_PPO_RECIPE = "stable-arrival-undiscounted-v1"
STABLE_ARRIVAL_PPO_SETTINGS = {
    **PPO_SETTINGS, "n_steps": 1024, "learning_rate": 3e-6, "gamma": 0.99,
    "gae_lambda": 1.0, "clip_range": 0.2, "ent_coef": 0.0,
}
SAC_SETTINGS = {
    "batch_size": 64,
    "learning_starts": 128,
    "train_freq": 1,
    "gradient_steps": 1,
    "learning_rate": 3e-4,
    "ent_coef": "auto",
    "optimize_memory_usage": False,
}


def _int_between(value, lower: int, upper: int, field: str) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{field}必须是 {lower} 至 {upper} 之间的整数。")
    return value


def _contract() -> dict:
    return {
        "environment_version": ENVIRONMENT_VERSION,
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "action_contract_version": ACTION_CONTRACT_VERSION,
    }


def _configuration_revisions(revisions, frozen: dict) -> dict:
    if revisions is None:
        return {}
    if not isinstance(revisions, dict) or set(revisions) - {"vehicle", "scene"}:
        raise ValueError("机型或场景修订记录无效。")
    for kind, info in revisions.items():
        if (
            not isinstance(info, dict) or set(info) != {"id", "revision", "sha256"}
            or not isinstance(info["id"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", info["id"])
            or type(info["revision"]) is not int or info["revision"] < 1
            or info["sha256"] != frozen[f"{kind}_sha256"]
        ):
            raise ValueError("机型或场景修订记录与冻结配置不一致。")
    return {kind: dict(info) for kind, info in revisions.items()}


def freeze_config(
    *, algo: str, steps: int, seed: int, cpu_threads: int | None = None, buffer_size: int | None = None,
    checkpoint_interval: int = 4096, vehicle: dict | None = None, scene: dict | None = None,
    configuration_revisions: dict | None = None, target_position_m: object = None,
    goal_task: dict | None = None, max_episode_steps: int | None = None,
    actor_initialization: str = "fresh", goal_task_v2: dict | None = None,
    reference_observation_version: str | None = None,
) -> dict:
    """验证训练请求并冻结机型、场景、环境契约及软件版本。"""
    if goal_task is not None and (target_position_m is not None or max_episode_steps is not None):
        raise ValueError("目标条件训练的目标范围和回合长度请在 goal_task 内设置。")
    if goal_task_v2 is not None:
        if any(value is not None for value in (goal_task, target_position_m, max_episode_steps)):
            raise ValueError("位置与航向任务的目标和时限请在 goal_task_v2 内设置。")
        version = V2_CONFIG_VERSION
    else:
        version = EPISODE_CONFIG_VERSION if goal_task is not None or max_episode_steps is not None else CONFIG_VERSION
    frozen, resolved = _freeze_config(
        format_version=version, algo=algo, steps=steps, seed=seed, cpu_threads=cpu_threads,
        buffer_size=buffer_size, checkpoint_interval=checkpoint_interval, vehicle=vehicle, scene=scene,
        configuration_revisions=configuration_revisions,
        target_position_m=target_position_m if goal_task is not None or target_position_m is not None else HOVER_TARGET_M,
        goal_task=goal_task, max_episode_steps=max_episode_steps, actor_initialization=actor_initialization,
        goal_task_v2=goal_task_v2, reference_observation_version=reference_observation_version,
    )
    if goal_task is None and goal_task_v2 is None:
        validate_target_position(resolved.airframe, frozen["target_position_m"])
    return frozen


def training_seeds(seed: int, attempt: int) -> dict[str, int]:
    return {
        key: int(child.generate_state(1)[0])
        for key, child in zip(
            ("policy_seed", "environment_seed"), np.random.SeedSequence([seed, attempt]).spawn(2), strict=True,
        )
    }


def freeze_goal_transfer_config(source: dict, *, steps: int, goal_task: dict, seed: int | None = None) -> dict:
    resolve_frozen_configuration(source)
    if source["algo"] != "ppo" or source["contract"] != _contract() or source["net_arch"] != list(NETWORK):
        raise ValueError("策略迁移需要已完成的 17 维固定目标 PPO 实验和兼容的 32 × 32 控制网络。")
    return freeze_config(
        algo="ppo", steps=steps, seed=source["seed"] if seed is None else seed, cpu_threads=source["cpu_threads"],
        checkpoint_interval=source["checkpoint_interval"], vehicle=source["vehicle"], scene=source["scene"],
        configuration_revisions=source["configuration_revisions"], goal_task=goal_task,
        actor_initialization="legacy_ppo_actor",
    )


def freeze_retarget_config(source_config: dict, *, steps: int, target_position_m: object) -> dict:
    """Freeze a new task using the original experiment's simulation and algorithm settings."""
    resolved = resolve_frozen_configuration(source_config)
    if any(key in source_config for key in ("goal_task", "goal_task_v2")):
        raise ValueError("目标条件任务可直接评估新目标，继续训练请使用「从检查点续训」。")
    target = normalize_target_position(target_position_m)
    if target == effective_target_position(source_config):
        raise ValueError("悬停目标相同，请使用「从检查点续训」或命令 experiment continue。")
    validate_target_position(resolved.airframe, target)
    version = max(RETARGET_CONFIG_VERSION, source_config["format_version"])
    config, _ = _freeze_like(source_config, format_version=version, steps=steps, target=target, retarget=True)
    return config


def _algorithm_overrides(algo: str, overrides: dict | None) -> dict:
    if overrides is None:
        return {}
    integer_limits = {"batch_size": (2, 4096)}
    scalar_limits = {"learning_rate": (1e-9, 1.0), "gamma": (0.0, 1.0)}
    if algo == "ppo":
        integer_limits.update(n_steps=(2, 65536), n_epochs=(1, 64))
        scalar_limits.update(gae_lambda=(0.0, 1.0), clip_range=(1e-9, 1.0), ent_coef=(0.0, 10.0))
    else:
        integer_limits.update(learning_starts=(0, 1_000_000), train_freq=(1, 1024), gradient_steps=(1, 1024))
        scalar_limits["tau"] = (1e-9, 1.0)
    if not isinstance(overrides, dict) or overrides.keys() - integer_limits.keys() - scalar_limits.keys():
        raise ValueError("训练参数包含当前算法不支持的字段。")
    result = {}
    for name, value in overrides.items():
        if name in integer_limits:
            result[name] = _int_between(value, *integer_limits[name], name)
        else:
            low, high = scalar_limits[name]
            if type(value) not in (float, int) or not low <= value <= high or not isfinite(value):
                raise ValueError(f"{name} 必须是 {low} 至 {high} 之间的有限数值。")
            result[name] = float(value)
    return result


def _freeze_config(
    *, format_version: int, algo: str, steps: int, seed: int, cpu_threads: int | None, buffer_size: int | None,
    checkpoint_interval: int, vehicle: dict | None, scene: dict | None,
    configuration_revisions: dict | None, target_position_m: object,
    goal_task: dict | None = None, max_episode_steps: int | None = None,
    actor_initialization: str = "fresh", policy_warmup: bool = False,
    goal_task_v2: dict | None = None, algorithm_overrides: dict | None = None, net_arch: list | None = None,
    ppo_training_recipe: str | None = None,
    reference_observation_version: str | None = None,
) -> tuple[dict, ResolvedConfiguration]:
    if algo not in ("ppo", "sac"):
        raise ValueError("正式训练算法必须是 PPO 或 SAC。")
    steps = _int_between(steps, 1, 0xFFFFFFFF, "目标步数")
    seed = _int_between(seed, 0, 0xFFFFFFFF, "随机种子")
    checkpoint_interval = _int_between(checkpoint_interval, 1, 0xFFFFFFFF, "检查点间隔")
    default_threads = 2 if algo == "ppo" else 1
    cpu_threads = _int_between(default_threads if cpu_threads is None else cpu_threads, 1, 4, "CPU 线程数")
    overrides = _algorithm_overrides(algo, algorithm_overrides)
    if ppo_training_recipe is not None:
        if (ppo_training_recipe != STABLE_ARRIVAL_PPO_RECIPE or algo != "ppo" or format_version != V2_CONFIG_VERSION
                or not isinstance(goal_task_v2, dict) or "scoring" not in goal_task_v2):
            raise ValueError("稳定到达训练方案仅适用于具有新版评分的 PPO 位置与航向 v2 任务。")
        if any(value != STABLE_ARRIVAL_PPO_SETTINGS[key] for key, value in overrides.items()):
            raise ValueError("训练参数与已验证的稳定到达 PPO 方案不一致。")
        overrides = dict(STABLE_ARRIVAL_PPO_SETTINGS)
    unified = isinstance(goal_task_v2, dict) and "unified" in goal_task_v2
    reference_preview = reference_observation_version is not None
    if reference_preview:
        if reference_observation_version not in reference_contract.WIDTHS or not unified or algo != "ppo":
            raise ValueError("30 或 32 维预判观测仅适用于统一 Actor PPO。")
        overrides.setdefault("learning_rate", reference_contract.LEARNING_RATE)
    precision = unified or (isinstance(goal_task_v2, dict) and "precision" in goal_task_v2)
    if precision and (algo != "ppo" or ppo_training_recipe is not None):
        raise ValueError("精度训练仅适用于标准 PPO v2。")
    from neuroflight.envs.precision import NETWORK as PRECISION_NETWORK
    network = list(PRECISION_NETWORK if precision else NETWORK) if net_arch is None else net_arch
    if (not isinstance(network, list) or not 1 <= len(network) <= 4
            or any(type(width) is not int or not 1 <= width <= 256 for width in network)):
        raise ValueError("网络应包含 1 至 4 个隐藏层，每层宽度为 1 至 256。")
    if ppo_training_recipe is not None and network != list(NETWORK):
        raise ValueError("稳定到达 PPO 方案使用 32 × 32 策略网络。")
    if reference_preview and network != [64, 32]:
        raise ValueError("30 或 32 维预判 Actor 使用 64 × 32 网络。")
    if algo == "ppo":
        if buffer_size is not None:
            raise ValueError("SAC 回放容量仅可用于 SAC 训练。")
        hyperparameters = dict(PPO_SETTINGS)
        if format_version >= EPISODE_CONFIG_VERSION:
            hyperparameters.update(gamma=0.99, gae_lambda=0.95, clip_range=0.2)
        if format_version >= V2_CONFIG_VERSION:
            hyperparameters["ent_coef"] = 0.0
        hyperparameters.update(overrides)
        rollout = hyperparameters["n_steps"]
        if steps % rollout or checkpoint_interval % rollout:
            raise ValueError(f"PPO 目标步数和检查点间隔必须为 {rollout} 的正整数倍。")
        if rollout % hyperparameters["batch_size"]:
            raise ValueError("PPO 批大小必须整除每轮采样步数。")
    else:
        hyperparameters = {**SAC_SETTINGS, **overrides}
        if format_version >= V2_CONFIG_VERSION:
            hyperparameters = {"gamma": 0.99, "tau": 0.005, **hyperparameters}
        buffer_size = _int_between(
            100_000 if buffer_size is None else buffer_size, hyperparameters["batch_size"], 1_000_000, "SAC 回放容量",
        )
        hyperparameters["buffer_size"] = buffer_size
        if steps % hyperparameters["train_freq"] or checkpoint_interval % hyperparameters["train_freq"]:
            raise ValueError("SAC 目标步数和检查点间隔必须是采样频率的整数倍。")

    resolved = resolve_pair(vehicle, scene)
    frozen = {
        "vehicle": resolved.vehicle, "scene": resolved.scene,
        "vehicle_sha256": config_sha256(resolved.vehicle), "scene_sha256": config_sha256(resolved.scene),
    }
    config = {
        "format_version": format_version,
        "algo": algo,
        "steps": steps,
        "seed": seed,
        "cpu_threads": cpu_threads,
        "buffer_size": buffer_size,
        "checkpoint_interval": checkpoint_interval,
        "device": "cpu",
        "policy": "UnifiedPolicy" if unified else "PrecisionPolicy" if precision else "MlpPolicy",
        "net_arch": list(network),
        "env_count": 1,
        "hyperparameters": hyperparameters,
        "contract": _contract(),
        "runtime_versions": runtime_versions(),
        "configuration_revisions": _configuration_revisions(configuration_revisions, frozen),
        "resolved_physics": {
            "physics_dt_s": resolved.airframe.physics_dt,
            "control_substeps": resolved.airframe.control_substeps,
            "collision_frame": "body_origin_flu",
            "collision_boxes": [
                {"size_m": list(box.size), "position_m": list(box.position), "rpy_rad": list(box.rpy)}
                for box in resolved.airframe.collisions
            ],
            "trim_thrust_n": list(resolved.trim_thrusts),
        },
        **frozen,
    }
    if goal_task_v2 is not None:
        from neuroflight.envs.goal_v2 import (
            ENVIRONMENT_VERSION as YAW_ENV, OBSERVATION_CONTRACT_VERSION as YAW_OBS, OBSERVATION_DIMENSION,
            SUCCESS_CONTRACT_VERSION, freeze_goal_task_v2,
        )
        from neuroflight.envs.goal_v2_scoring import LEGACY_REWARD_VERSION, score_summary

        task = freeze_goal_task_v2(
            resolved.airframe, goal_task_v2, initial_rpy_rad=resolved.scene["initial_rpy_rad"],
        )
        config["goal_task_v2"] = task
        reward_version = LEGACY_REWARD_VERSION
        if "scoring" in task:
            if algo != "ppo":
                raise ValueError("稳定到达与持续悬停评分仅适用于位置与航向 PPO。")
            control_dt_s = resolved.airframe.physics_dt * resolved.airframe.control_substeps
            config["reward_scoring"] = score_summary(task, control_dt_s)
            reward_version = config["reward_scoring"]["version"]
        config["contract"].update(environment_version=YAW_ENV, observation_contract_version=YAW_OBS,
                                  observation_dimensions=OBSERVATION_DIMENSION, reward_version=reward_version,
                                  success_criteria_version=SUCCESS_CONTRACT_VERSION)
        if trajectory := task.get("trajectory"):
            from neuroflight.envs.trajectory import TRACKING_OBS, TRACKING_VERSION
            velocity = trajectory["variant"] == "velocity"
            if trajectory.get("guidance", {}).get("enabled"):
                config["contract"]["guidance_version"] = trajectory["guidance"]["version"]
            config["contract"].update(environment_version=TRACKING_VERSION,
                observation_contract_version=TRACKING_OBS if velocity else YAW_OBS,
                observation_dimensions=OBSERVATION_DIMENSION+(3 if velocity else 0),
                reward_version=config["reward_scoring"]["version"], success_criteria_version="route-and-hold-v1")
            if "motion" in trajectory:
                from neuroflight.envs.motion import VERSION, OBSERVATION
                config["contract"].update(environment_version=VERSION, observation_contract_version=OBSERVATION,
                    observation_dimensions=23, success_criteria_version=(
                        "route-and-hold-v3" if "yaw_peak_deg" in trajectory else "route-and-hold-v2"))
            if unified:
                config["contract"].update(environment_version=trajectory["version"],
                                          success_criteria_version="mixed-route-hold-v1")
                if reference_preview:
                    config["policy"] = "ReferenceAblationPolicy"
                    config["reference_observation_version"] = reference_observation_version
                    config["contract"].update(
                        observation_contract_version=reference_observation_version,
                        observation_dimensions=reference_contract.WIDTHS[reference_observation_version],
                        reference_lookahead_s=reference_contract.LOOKAHEAD_S,
                    )
                    if reference_observation_version == reference_contract.YAW_VERSION:
                        config["contract"]["yaw_lookahead_s"] = reference_contract.YAW_LOOKAHEAD_S
    elif goal_task is not None:
        from neuroflight.envs.goal import ENVIRONMENT_VERSION as GOAL_ENV, OBSERVATION_CONTRACT_VERSION as GOAL_OBS
        from neuroflight.envs.goal import freeze_goal_task

        if algo != "ppo":
            raise ValueError("目标条件任务当前仅支持 PPO。")
        if actor_initialization not in ("fresh", "legacy_ppo_actor"):
            raise ValueError("目标条件 PPO 的策略初始化方式无效。")
        config["goal_task"] = freeze_goal_task(
            resolved.airframe, goal_task, initial_rpy_rad=resolved.scene["initial_rpy_rad"],
        )
        config["actor_initialization"] = actor_initialization
        config["contract"].update(environment_version=GOAL_ENV, observation_contract_version=GOAL_OBS)
    elif format_version in (CONFIG_VERSION, RETARGET_CONFIG_VERSION, EPISODE_CONFIG_VERSION, V2_CONFIG_VERSION):
        config["target_position_m"] = list(normalize_target_position(target_position_m))
        if actor_initialization != "fresh":
            raise ValueError("旧 Actor 迁移仅适用于目标条件 PPO。")
    if format_version >= V2_CONFIG_VERSION:
        config["algorithm_overrides"] = overrides
    if ppo_training_recipe is not None:
        config["ppo_training_recipe"] = ppo_training_recipe
    if format_version >= EPISODE_CONFIG_VERSION:
        if goal_task is None and goal_task_v2 is None:
            config["max_episode_steps"] = _int_between(max_episode_steps, 1, 10_000, "单回合最大步数")
        period_s = resolved.airframe.physics_dt * resolved.airframe.control_substeps
        config["episode_timing"] = {
            "control_period_s": period_s, "control_hz": 1 / period_s,
            "nominal_duration_s": period_s * effective_episode_steps(config),
        }
    if algo == "sac" and (format_version == RETARGET_CONFIG_VERSION or policy_warmup):
        config["sac_warmup_action_source"] = SAC_POLICY_WARMUP
    return config, resolved


def effective_episode_steps(config: dict) -> int:
    task = config.get("goal_task_v2") or config.get("goal_task") or config
    return task.get("max_episode_steps", 250)


def effective_target_position(config: dict) -> Vec3 | None:
    """读取训练目标，兼容没有该字段的历史配置。"""
    version = config.get("format_version")
    if type(version) is int:
        if version == LEGACY_CONFIG_VERSION and "target_position_m" not in config:
            return HOVER_TARGET_M
        if version in (EPISODE_CONFIG_VERSION, V2_CONFIG_VERSION) and (
            "goal_task" in config or "goal_task_v2" in config
        ) and "target_position_m" not in config:
            return None
        if version in (CONFIG_VERSION, RETARGET_CONFIG_VERSION, EPISODE_CONFIG_VERSION, V2_CONFIG_VERSION) and "target_position_m" in config:
            return normalize_target_position(config["target_position_m"])
    raise ValueError("冻结配置的悬停目标字段或版本不兼容。")


def _freeze_like(config: dict, *, format_version: int, steps: int, target: Vec3 | None,
                 retarget: bool = False) -> tuple[dict, ResolvedConfiguration]:
    return _freeze_config(
        format_version=format_version, target_position_m=target,
        algo=config["algo"], steps=steps, seed=config["seed"], cpu_threads=config["cpu_threads"],
        buffer_size=config["buffer_size"], checkpoint_interval=config["checkpoint_interval"],
        vehicle=config["vehicle"], scene=config["scene"],
        configuration_revisions=config["configuration_revisions"],
        goal_task=config.get("goal_task"), max_episode_steps=config.get("max_episode_steps"),
        goal_task_v2=config.get("goal_task_v2"),
        algorithm_overrides=config.get("algorithm_overrides"),
        net_arch=config["net_arch"] if format_version >= V2_CONFIG_VERSION else None,
        ppo_training_recipe=config.get("ppo_training_recipe"),
        reference_observation_version=config.get("reference_observation_version"),
        actor_initialization=config.get("actor_initialization", "fresh"),
        policy_warmup=format_version >= EPISODE_CONFIG_VERSION
        and (retarget or config.get("sac_warmup_action_source") == SAC_POLICY_WARMUP),
    )


def resolve_frozen_configuration(config: dict) -> ResolvedConfiguration:
    target = effective_target_position(config)
    wanted, resolved = _freeze_like(config, format_version=config["format_version"], steps=config["steps"], target=target)
    if "unified_transfer" in config:
        from .unified_initial import validate_origin
        wanted["unified_transfer"] = validate_origin(config["unified_transfer"], wanted)
    if "reference_transfer" in config:
        from .reference_initial import validate_origin
        wanted["reference_transfer"] = validate_origin(config["reference_transfer"], wanted)
    if config != wanted:
        raise ValueError("冻结配置与当前运行时或训练契约不兼容。")
    # The original default can also come from a legacy checkpoint whose level clearance was never checked.
    if target is not None and (target != HOVER_TARGET_M or config["format_version"] >= EPISODE_CONFIG_VERSION):
        validate_target_position(resolved.airframe, target)
    return resolved


def _merge_task(source, changes):
    if not isinstance(changes, dict):
        return changes
    previous = source if isinstance(source, dict) else {}
    return {**previous, **{key: _merge_task(previous.get(key), value) for key, value in changes.items()}}


def _unified_v2_course(task: dict, *, initial_stage: str = "A") -> dict:
    """Carry task settings into a new run with one stage and a fresh success window."""
    task = {key: value for key, value in task.items() if key not in ("yaw_curriculum", "initial_curriculum_stages")}
    if isinstance(speed := task.get("speed_curriculum"), dict):
        task["speed_curriculum"] = {key: value for key, value in speed.items()
                                    if key not in ("stage_b_step", "stage_c_step")}
    if isinstance(position := task.get("position_task"), dict):
        task["position_task"] = {key: value for key, value in position.items()
                                  if key not in ("stage", "max_stage", "arrival", "curriculum", "max_episode_steps")}
        if isinstance(stages := position.get("stages"), list):
            task["position_task"]["stages"] = [
                {key: value for key, value in stage.items() if key != "initial_linear_velocity_range_m_s"}
                if isinstance(stage, dict) else stage for stage in stages
            ]
    course = task.get("curriculum", {})
    if isinstance(course, dict):
        task["curriculum"] = {**course, "initial_stage": initial_stage}
    return task


def new_v2_task(task: dict, *, algo: str) -> dict:
    """Require unified courses for starts while retaining the historical snapshot parser."""
    if not isinstance(task, dict):
        raise ValueError("位置航向 v2 任务配置须为对象。")
    speed = task.get("speed_curriculum")
    if (task.keys() & {"yaw_curriculum", "initial_curriculum_stages"}
            or isinstance(speed, dict) and speed.keys() & {"stage_b_step", "stage_c_step"}):
        raise ValueError("新建 v2 任务请使用 curriculum 设置任务成功率门槛和统计窗口。")
    course = task.get("curriculum", {})
    if isinstance(course, dict) and course.get("initial_stage", "A") != "A":
        raise ValueError("新建 v2 任务从 A 阶段开始，继承阶段请使用 Fork。")
    task = _unified_v2_course(task)
    if "unified" in task:
        if algo != "ppo":
            raise ValueError("统一 Actor 仅支持 PPO。")
        if isinstance(task["unified"], dict) and "version" not in task["unified"]:
            from neuroflight.envs.route_timing import VERSION as TIMING
            task["unified"] = {"timing": TIMING, **task["unified"]}
        return task
    if "trajectory" in task:
        from neuroflight.envs.trajectory import DEFAULT_HORIZON
        task.setdefault("max_episode_steps", DEFAULT_HORIZON)
        task.setdefault("precision", True)
    if algo == "ppo":
        # Explicit unversioned scoring requests retain their v3 preview contract.
        if "scoring" not in task:
            task.setdefault("precision", True)
        if "precision" in task:
            task.setdefault("yaw_weight", 0.2)
        task.setdefault("scoring", {})
    return task


def freeze_fork_config(source_config: dict, *, steps: int, seed: int, changes: dict,
                       inherited_stage: str | None = None) -> dict:
    """Apply explicit changes to a private copy of the frozen source settings."""
    resolve_frozen_configuration(source_config)
    allowed = {"algo", "cpu_threads", "buffer_size", "checkpoint_interval", "vehicle", "scene", "goal_task",
               "goal_task_v2", "target_position_m", "max_episode_steps", "hyperparameters", "net_arch",
               "ppo_training_recipe", "reference_observation_version"}
    if not isinstance(changes, dict) or changes.keys() - allowed:
        raise ValueError("派生实验包含不支持的配置字段。")
    algo = changes.get("algo", source_config["algo"])
    switch_algorithm = algo != source_config["algo"]
    task_keys = ("goal_task_v2", "goal_task", "target_position_m")
    explicit = [key for key in task_keys if changes.get(key) is not None]
    if len(explicit) > 1:
        raise ValueError("派生实验只能配置一种环境任务。")
    task_key = explicit[0] if explicit else next(
        (key for key in task_keys if source_config.get(key) is not None and key not in changes), "target_position_m",
    )
    task = _merge_task(source_config.get(task_key), changes.get(task_key, source_config.get(task_key)))
    horizon = changes.get("max_episode_steps", effective_episode_steps(source_config))
    if task_key != "target_position_m":
        if not isinstance(task, dict):
            raise ValueError("派生任务配置必须是 JSON 对象。")
        if "max_episode_steps" in changes:
            task = {**task, "max_episode_steps": horizon}
        if task_key == "goal_task_v2":
            start_stage = inherited_stage or "A"
            task_changes = changes.get(task_key)
            course_changes = task_changes.get("curriculum") if isinstance(task_changes, dict) else None
            if isinstance(course_changes, dict) and "initial_stage" in course_changes:
                start_stage = course_changes["initial_stage"]
                if inherited_stage is not None and start_stage != inherited_stage:
                    raise ValueError("指定的初始课程阶段与继承的检查点阶段不一致。")
            if "unified" in task and not (isinstance(task_changes, dict) and "trajectory" in task_changes):
                # Generated motion limits must be derived from the child settings.
                task.pop("trajectory", None)
            task = _unified_v2_course(task, initial_stage=start_stage)
            if algo == "ppo":
                task.setdefault("scoring", {})
            elif switch_algorithm and "scoring" not in changes.get("goal_task_v2", {}):
                task.pop("scoring", None)
                task.pop("precision", None)
    if inherited_stage is not None and task_key != "goal_task_v2":
        raise ValueError("只能为兼容的 v2 实验继承课程阶段。")
    source_recipe = source_config.get("ppo_training_recipe")
    default_recipe = source_recipe if algo == "ppo" and task_key == "goal_task_v2" else None
    recipe = changes.get("ppo_training_recipe", default_recipe)
    inherited_overrides = source_config.get("algorithm_overrides", {}) if not switch_algorithm and recipe == source_recipe else {}
    overrides = _merge_task(inherited_overrides, changes.get("hyperparameters", {}))
    vehicle = changes.get("vehicle", source_config["vehicle"])
    scene = changes.get("scene", source_config["scene"])
    if task_key == "goal_task_v2" and vehicle != source_config["vehicle"] and isinstance(task.get("position_task"), dict):
        # Rotor-speed normalization is derived afresh for the selected vehicle.
        task = {**task, "position_task": {name: value for name, value in task["position_task"].items()
                                          if name != "normalization"}}
    if task_key == "goal_task" and vehicle != source_config["vehicle"]:
        task = {name: value for name, value in task.items() if name != "normalization"}
    config, resolved = _freeze_config(
        format_version=V2_CONFIG_VERSION, algo=algo, steps=steps, seed=seed,
        cpu_threads=changes.get("cpu_threads", None if switch_algorithm else source_config["cpu_threads"]),
        buffer_size=changes.get("buffer_size", None if switch_algorithm else source_config["buffer_size"]),
        checkpoint_interval=changes.get("checkpoint_interval", source_config["checkpoint_interval"]),
        vehicle=vehicle, scene=scene,
        configuration_revisions={kind: ref for kind, ref in source_config["configuration_revisions"].items()
                                 if kind not in changes},
        target_position_m=task if task_key == "target_position_m" and task is not None else HOVER_TARGET_M,
        goal_task=task if task_key == "goal_task" else None, goal_task_v2=task if task_key == "goal_task_v2" else None,
        max_episode_steps=horizon if task_key == "target_position_m" else None,
        algorithm_overrides=overrides, net_arch=changes.get("net_arch",
            None if task_key == "goal_task_v2" and "precision" in task
            and not source_config.get("goal_task_v2", {}).get("precision") else source_config["net_arch"]),
        ppo_training_recipe=recipe,
        reference_observation_version=changes.get(
            "reference_observation_version",
            source_config.get("reference_observation_version")
            if task_key == "goal_task_v2" and "unified" in task and algo == "ppo" else None,
        ),
    )
    if task_key == "target_position_m":
        validate_target_position(resolved.airframe, config["target_position_m"])
    return config


def can_widen_unified_reference(source: dict, child: dict) -> bool:
    from neuroflight.envs.motion import OBSERVATION
    from neuroflight.envs.precision import policy_profile

    old, new = source["contract"], child["contract"]
    position = (source["policy"] == "UnifiedPolicy" and old.get("observation_dimensions") == 23
                and old["observation_contract_version"] == OBSERVATION
                and child.get("reference_observation_version") == reference_contract.VERSION)
    yaw = (source["policy"] == "ReferenceAblationPolicy"
           and source.get("reference_observation_version") == old["observation_contract_version"] == reference_contract.VERSION
           and old.get("observation_dimensions") == reference_contract.DIMENSIONS
           and old.get("reference_lookahead_s") == new.get("reference_lookahead_s") == reference_contract.LOOKAHEAD_S
           and child.get("reference_observation_version") == reference_contract.YAW_VERSION
           and new.get("yaw_lookahead_s") == reference_contract.YAW_LOOKAHEAD_S)
    return (
        (position or yaw) and source["algo"] == child["algo"] == "ppo"
        and child["policy"] == "ReferenceAblationPolicy"
        and new["observation_contract_version"] == child["reference_observation_version"]
        and new.get("observation_dimensions") == reference_contract.WIDTHS[child["reference_observation_version"]]
        and all(old[key] == new[key] for key in ("environment_version", "action_contract_version", "reward_version"))
        and all(source[key] == child[key] for key in ("net_arch", "vehicle_sha256", "scene_sha256", "resolved_physics"))
        and policy_profile(source["goal_task_v2"]) == policy_profile(child["goal_task_v2"])
        and source["goal_task_v2"]["position_task"]["normalization"]
        == child["goal_task_v2"]["position_task"]["normalization"]
    )


def fork_weights_compatible(source: dict, child: dict) -> bool:
    from neuroflight.envs.precision import policy_profile
    from neuroflight.envs.trajectory import TRACKING_OBS
    from neuroflight.envs.goal_v2 import OBSERVATION_CONTRACT_VERSION
    from neuroflight.envs.motion import OBSERVATION
    old, new = source["contract"], child["contract"]
    if can_widen_unified_reference(source, child):
        return True
    if "UnifiedPolicy" in (source["policy"],child["policy"]) and source["policy"] != child["policy"]:
        return False
    if source["policy"] != "UnifiedPolicy" and old["observation_contract_version"] == OBSERVATION and (
            source["goal_task_v2"]["trajectory"]["motion"]["hold_anchor"]
            != child.get("goal_task_v2", {}).get("trajectory", {}).get("motion", {}).get("hold_anchor")):
        return False
    widen = (old["observation_contract_version"] in (OBSERVATION_CONTRACT_VERSION, TRACKING_OBS)
             and new["observation_contract_version"] == OBSERVATION
             and source["policy"] == "PrecisionPolicy") or (
             source["contract"]["observation_contract_version"] == OBSERVATION_CONTRACT_VERSION
             and child["contract"]["observation_contract_version"] == TRACKING_OBS
             and source["policy"] == "PrecisionPolicy")
    return (
        all(source[key] == child[key] for key in ("algo", "policy", "net_arch"))
        and policy_profile(source.get("goal_task_v2", {})) == policy_profile(child.get("goal_task_v2", {}))
        and (not source.get("ppo_training_recipe") or source["ppo_training_recipe"] == child.get("ppo_training_recipe"))
        and source["contract"]["action_contract_version"] == child["contract"]["action_contract_version"]
        and (widen or source["contract"]["observation_contract_version"] == child["contract"]["observation_contract_version"])
    )
