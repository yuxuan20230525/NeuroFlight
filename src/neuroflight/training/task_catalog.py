"""Public task families, independent of the persisted model contract versions."""
from neuroflight.envs.precision import NETWORK as PRECISION_NETWORK
from neuroflight.envs.route_timing import VERSION as TIMING
from neuroflight.envs.reference import ACCELERATION_VERSION, TURN_VERSION

from . import reference_contract
from .managed_config import NETWORK, PPO_SETTINGS


def _task(version, name, dimensions, mode, reference=None, timing=None):
    return dict(version=version, name=name, dimensions=dimensions, mode=mode,
                net_arch=list(NETWORK if mode == "goal" else PRECISION_NETWORK),
                hyperparameters={**PPO_SETTINGS, **({"learning_rate": reference_contract.LEARNING_RATE}
                                                     if reference else {})},
                steps=reference_contract.DEFAULT_STEPS if reference else 102_400,
                reference_observation_version=reference, timing=timing)


TASKS = (
    _task("V1.0", "目标条件位置控制", 17, "goal"),
    _task("V2.0", "位置与航向控制", 19, "v2"),
    _task("V3.0", "连续轨迹跟踪", 22, "trajectory"),
    _task("V4.0", "随机三维轨迹与动态航向", 23, "motion"),
    _task("V5.0", "统一 Actor 悬停与高速运动", 23, "flight"),
    _task("V6.0", "统一 Actor 位置前视", reference_contract.DIMENSIONS, "flight", reference_contract.VERSION),
    _task("V7.0", "统一 Actor 航向前视", reference_contract.YAW_DIMENSIONS, "flight", reference_contract.YAW_VERSION),
    _task("V7.1", "统一 Actor 航向前视与机型余量调速", reference_contract.YAW_DIMENSIONS,
          "flight", reference_contract.YAW_VERSION, TIMING),
)
LATEST = TASKS[-1]["version"]
EXPERIMENTS = (
    _task("E26", "三轴参考加速度对照", reference_contract.WIDTHS[ACCELERATION_VERSION], "flight", ACCELERATION_VERSION),
    _task("E27", "参考航向角加速度对照", reference_contract.WIDTHS[TURN_VERSION], "flight", TURN_VERSION),
)


def identify(config):
    """Classify historical runs without changing their configuration or hash."""
    yaw = config.get("goal_task_v2") or {}
    route = yaw.get("trajectory") or {}
    if "unified" in yaw:
        version = config.get("reference_observation_version")
        for experiment in EXPERIMENTS:
            if experiment["reference_observation_version"] == version:
                return experiment["version"]
        if version == reference_contract.YAW_VERSION:
            return "V7.1" if yaw["unified"].get("timing") == TIMING else "V7.0"
        return "V6.0" if version == reference_contract.VERSION else "V5.0"
    if route:
        return "V4.0" if route.get("motion") else "V3.0"
    if yaw:
        return "V2.0"
    return "V1.0" if config.get("goal_task") else None


def validate_version(config, version):
    if version and identify(config) != version:
        raise ValueError("任务版本与观测、航向前视或调速配置不符。")


def describe(config):
    """Parameter counts for SB3's two independent MLPs, including PPO log_std."""
    inputs = config["contract"].get("observation_dimensions", 17)
    sizes = [inputs, *config["net_arch"]]
    hidden = sum((i + 1) * o for i, o in zip(sizes, sizes[1:]))
    bias = 0 if config["policy"] in ("UnifiedPolicy", "ReferenceAblationPolicy") else 4
    return {"task_version": identify(config), "observation_dimensions": inputs,
            "net_arch": config["net_arch"], "hyperparameters": config["hyperparameters"],
            "actor_parameters": hidden + 4 * sizes[-1] + bias + 4,
            "critic_parameters": hidden + sizes[-1] + 1}
