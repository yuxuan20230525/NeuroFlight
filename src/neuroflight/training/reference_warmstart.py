"""One-time initialization of moving-reference columns in a verified PPO Fork.

No policy hooks or run-time action corrections. The new
parameters participate in normal PPO updates from the first rollout.
"""
from .reference_contract import DIMENSIONS, VERSION as OBSERVATION_VERSION

VERSION = "reference-columns-v1"
YAW_INTERVAL_S = .12
YAW_VERSION = "yaw-preview-columns-v1"


def validate(source, target, version, initialization):
    if version == YAW_VERSION:
        from .managed_config import can_widen_unified_reference
        from .reference_contract import YAW_VERSION as YAW_OBSERVATION
        if (initialization != "weights" or target.get("reference_observation_version") != YAW_OBSERVATION
                or not can_widen_unified_reference(source, target)):
            raise ValueError("航向前视初始化仅适用于兼容的 30 → 32 维 PPO 权重派生。")
        return
    same = ("vehicle_sha256", "scene_sha256", "resolved_physics", "net_arch", "contract")
    if (version != VERSION or initialization != "weights"
            or source.get("algo") != "ppo" or source.get("policy") != "ReferenceAblationPolicy"
            or target.get("policy") != source["policy"]
            or source.get("reference_observation_version") != OBSERVATION_VERSION
            or target.get("reference_observation_version") != OBSERVATION_VERSION
            or source["contract"].get("observation_dimensions") != DIMENSIONS
            or any(source[key] != target[key] for key in same)
            or source["goal_task_v2"]["position_task"]["normalization"]
            != target["goal_task_v2"]["position_task"]["normalization"]):
        raise ValueError("预判列初始化仅适用于同机型、场景和契约的 30 维 PPO 权重派生。")


def initialize(policy, config):
    import torch
    from .reference_ablation_env import ReferenceAblationPolicy

    if not isinstance(policy, ReferenceAblationPolicy) or policy.optimizer.state:
        raise ValueError("仅可在预判派生实验首次采样前初始化预判列。")
    from .reference_contract import YAW_VERSION as YAW_OBSERVATION, YAW_DIMENSIONS
    if config.get("reference_observation_version") == YAW_OBSERVATION:
        layer = policy.mlp_extractor.policy_net[0]
        with torch.no_grad():
            w = layer.weight.detach().clone()
            if layer.in_features != YAW_DIMENSIONS or w[:, DIMENSIONS:].count_nonzero() or not torch.isfinite(w).all():
                raise ValueError("航向前视列须从已校验并补零的来源权重初始化。")
            # Seed trainable columns from the existing yaw sine and rate columns.
            w[:, 26] *= .20
            w[:, 30] = .50 * w[:, 17]
            w[:, 31] = .32 * w[:, 22]
            layer.weight.copy_(w)
        return
    gravity = config["scene"]["gravity_m_s2"]
    horizon = config["contract"]["reference_lookahead_s"]
    layer = policy.mlp_extractor.policy_net[0]
    if layer.in_features != DIMENSIONS or not gravity > 0:
        raise ValueError("预判列维度或场景重力异常。")
    with torch.no_grad():
        w = layer.weight.detach().clone()
        # Heading-level FLU. At constant horizontal velocity, the velocity
        # pair and the future displacement v*T should have zero net shift.
        w[:, 19:21] -= w[:, 7:9] + w[:, 19:21] + horizon*w[:, 27:29]
        # Seed the horizontal acceleration columns from learned tilt features.
        # Near level, q_y ~ a_x/(2g), q_x ~ -a_y/(2g).
        w[:, 23] -= w[:, 4] / (2*gravity)
        w[:, 24] += w[:, 3] / (2*gravity)
        w[:, 26] += YAW_INTERVAL_S*w[:, 22]
        if not torch.isfinite(w).all():
            raise ValueError("预判列初始化产生了非有限参数。")
        layer.weight.copy_(w)
