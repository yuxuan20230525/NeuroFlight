"""Migrate a stationary precision Actor into the planned-reference PPO policy."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch

from neuroflight.envs.goal_v2 import OBSERVATION_CONTRACT_VERSION

from .checkpoints import CHECKPOINT_NAME, _fork_source
from .reference_ablation_env import ReferenceAblationPolicy
from .reference_contract import DIMENSIONS, VERSION as OBSERVATION_VERSION


FILE = "reference-actor.npz"
VERSION = "reference-transfer-v1"
LIMIT_BYTES = 131072
_SOURCE_SIZE = 19
_FIRST_LAYER = "mlp_extractor.policy_net.0.weight"
_SOURCE_ACTOR = {
    _FIRST_LAYER: (64, _SOURCE_SIZE),
    "mlp_extractor.policy_net.0.bias": (64,),
    "mlp_extractor.policy_net.2.weight": (32, 64),
    "mlp_extractor.policy_net.2.bias": (32,),
    "action_net.weight": (4, 32),
}
_SOURCE_RUN = re.compile(r"\d{8}T\d{6}Z-ppo-[0-9a-f]{10}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ORIGIN_FIELDS = {
    "version", "source_run", "checkpoint_id", "source_step",
    "source_config_sha256", "source_model_sha256", "actor_sha256",
}


def validate_origin(origin, config):
    """Accept only the versioned Actor transfer contract for 30D PPO runs."""
    contract = config.get("contract", {})
    if (config.get("algo") != "ppo" or config.get("net_arch") != [64, 32]
            or config.get("reference_observation_version") != OBSERVATION_VERSION
            or contract.get("observation_dimensions") != DIMENSIONS):
        raise ValueError("预判 Actor 迁移需要 30 维 PPO 和 64×32 网络。")
    if (not isinstance(origin, dict) or origin.keys() != _ORIGIN_FIELDS
            or origin["version"] != VERSION
            or not isinstance(origin["source_run"], str) or not _SOURCE_RUN.fullmatch(origin["source_run"])
            or not isinstance(origin["checkpoint_id"], str) or not CHECKPOINT_NAME.fullmatch(origin["checkpoint_id"])
            or type(origin["source_step"]) is not int
            or origin["source_step"] != int(origin["checkpoint_id"].rsplit("-", 1)[1])
            or any(not isinstance(origin[key], str) or not _SHA256.fullmatch(origin[key]) for key in _ORIGIN_FIELDS
                   if key.endswith("_sha256"))):
        raise ValueError("预判 Actor 迁移来源、版本或哈希无效。")
    return dict(origin)


def _check_source_config(source, target):
    contract = source.get("contract", {})
    task = source.get("goal_task_v2", {})
    target_task = target.get("goal_task_v2", {})
    if (source.get("algo") != "ppo" or source.get("policy") != "PrecisionPolicy"
            or source.get("net_arch") != [64, 32]
            or contract.get("observation_contract_version") != OBSERVATION_CONTRACT_VERSION
            or contract.get("observation_dimensions") != _SOURCE_SIZE or "trajectory" in task
            or "precision" not in task):
        raise ValueError("来源需要 19 维悬停精度 PPO 和 64×32 网络。")
    if (any(source.get(key) != target.get(key) for key in ("vehicle_sha256", "scene_sha256"))
            or source["resolved_physics"]["trim_thrust_n"] != target["resolved_physics"]["trim_thrust_n"]
            or contract["action_contract_version"] != target["contract"]["action_contract_version"]
            or task["position_task"]["normalization"] != target_task["position_task"]["normalization"]
            or task["precision"]["policy_frame"] != target_task["precision"]["policy_frame"]):
        raise ValueError("来源与预判 Actor 的配平、动作或基础观测不一致。")


def prepare_hover_actor(
    run_dir: Path, source_config: dict, checkpoint_id: str, target_config: dict,
    *, model_sha256: str | None = None,
) -> tuple[dict, bytes]:
    """Verify the exact checkpoint and return its converted Actor with immutable provenance."""
    if not _SOURCE_RUN.fullmatch(run_dir.name):
        raise ValueError("预判 Actor 的来源实验编号无效。")
    _check_source_config(source_config, target_config)
    _, manifest, payload = _fork_source(run_dir, source_config, checkpoint_id)
    verified_sha = manifest["files"]["model.zip"]["sha256"]
    if model_sha256 is not None and verified_sha != model_sha256:
        raise ValueError("来源模型的 SHA-256 与选定记录不一致。")
    with ZipFile(BytesIO(payload)) as archive, archive.open("policy.pth") as file:
        tensors = torch.load(file, weights_only=True, map_location="cpu")
    if not isinstance(tensors, dict):
        raise ValueError("来源 PPO 的权重结构无效。")

    converted = {}
    for name, shape in {**_SOURCE_ACTOR, "action_net.bias": (4,)}.items():
        tensor = tensors.get(name)
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32
                or tensor.shape != shape or not torch.isfinite(tensor).all()):
            raise ValueError(f"来源 Actor 参数不兼容：{name}")
        # The original policy subtracts its trim output, so the head bias cancels.
        if name == "action_net.bias":
            continue
        if name == _FIRST_LAYER:
            tensor = torch.nn.functional.pad(tensor, (0, DIMENSIONS - _SOURCE_SIZE))
        converted[name] = tensor.detach().numpy()

    blob = BytesIO()
    np.savez(blob, **converted)
    raw = blob.getvalue()
    origin = {
        "version": VERSION,
        "source_run": run_dir.name,
        "checkpoint_id": checkpoint_id,
        "source_step": manifest["step"],
        "source_model_sha256": verified_sha,
        "source_config_sha256": manifest["config_sha256"],
        "actor_sha256": sha256(raw).hexdigest(),
    }
    return validate_origin(origin, target_config), raw


def restore_actor(policy, raw, digest):
    """Load the prepared Actor into a fresh optimizer without touching the Critic."""
    if (not isinstance(policy, ReferenceAblationPolicy) or policy.features_dim != DIMENSIONS
            or policy.optimizer.state or not isinstance(raw, bytes)
            or len(raw) > LIMIT_BYTES or sha256(raw).hexdigest() != digest):
        raise ValueError("预判 Actor 初始化、优化器状态或文件哈希无效。")
    parameters = dict(policy.named_parameters())
    actor = {
        name: parameter for name, parameter in parameters.items()
        if name.startswith(("mlp_extractor.policy_net.", "action_net."))
    }
    if actor.keys() != _SOURCE_ACTOR.keys():
        raise ValueError("预判 Actor 的参数布局无效。")

    try:
        with ZipFile(BytesIO(raw)) as archive:
            entries = archive.infolist()
            if (len(entries) != len(actor) or {entry.filename for entry in entries}
                    != {f"{name}.npy" for name in actor}
                    or any(entry.file_size > actor[entry.filename.removesuffix(".npy")].numel() * 4 + 512
                           for entry in entries)):
                raise ValueError("预判 Actor 文件布局或大小无效。")
        with np.load(BytesIO(raw), allow_pickle=False) as loaded:
            weights = {name: loaded[name] for name in actor}
    except (BadZipFile, OSError, EOFError) as error:
        raise ValueError("预判 Actor 文件无法读取。") from error
    for name, destination in actor.items():
        value = weights[name]
        if value.shape != tuple(destination.shape) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"预判 Actor 参数不兼容：{name}")
    if np.any(weights[_FIRST_LAYER][:, _SOURCE_SIZE:]):
        raise ValueError("新增参考输入应以零权重初始化。")

    with torch.no_grad():
        for name, destination in actor.items():
            destination.copy_(torch.from_numpy(weights[name]))
