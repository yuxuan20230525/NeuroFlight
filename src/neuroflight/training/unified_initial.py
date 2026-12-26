"""A versioned, local, weights-only initializer. Never used when restoring a run."""
from hashlib import sha256
from io import BytesIO
import re

import numpy as np

FILE = "unified-actor.npz"
VERSION = "unified-transfer-v1"


def validate_origin(origin, config):
    fields = {"version", "arm", "phase", "source_run", "checkpoint_id",
              "source_model_sha256", "review_sha256", "actor_sha256", "protocol_sha256"}
    if isinstance(origin, dict) and origin.get("phase") == "formal":
        fields.update(("pilot_run", "pilot_checkpoint_id", "pilot_model_sha256"))
        if (not re.fullmatch(r"\d{8}T\d{6}Z-ppo-[0-9a-f]{10}", str(origin.get("pilot_run")))
                or not re.fullmatch(r"\d{8}-\d{12}", str(origin.get("pilot_checkpoint_id")))
                or origin["pilot_run"] == origin.get("source_run")):
            raise ValueError("正式实验缺少独立的 B 短训来源。")
    if (not isinstance(origin, dict) or set(origin) != fields or origin["version"] != VERSION
            or config.get("policy") != "UnifiedPolicy" or config["net_arch"] != [64, 32]
            or origin["phase"] not in ("pilot", "formal")
            or origin["arm"] not in ("A", "B", "C")
            or (origin["phase"] == "formal" and origin["arm"] != "B")
            or not isinstance(origin["source_run"], str)
            or not re.fullmatch(r"\d{8}T\d{6}Z-ppo-[0-9a-f]{10}", origin["source_run"])
            or not isinstance(origin["checkpoint_id"], str)
            or not re.fullmatch(r"\d{8}-\d{12}", origin["checkpoint_id"])
            or any(not isinstance(origin[k], str) or not re.fullmatch("[0-9a-f]{64}", origin[k])
                   for k in fields if k.endswith("_sha256"))):
        raise ValueError("统一 Actor 迁移来源、网络或哈希无效。")
    return dict(origin)


def weights(policy):
    from .unified_policy import UnifiedPolicy
    if not isinstance(policy, UnifiedPolicy):
        raise ValueError("仅可导出统一 Actor。")
    return {k: t for k, t in policy.named_parameters()
            if k.startswith(("mlp_extractor.policy_net.", "action_net."))}


def pack(policy):
    data = BytesIO()
    np.savez(data, **{k: t.detach().cpu().numpy() for k, t in weights(policy).items()})
    return data.getvalue()


def restore_actor(policy, raw, digest):
    """Validate every tensor before copying. Fresh critic, std, Adam and rollout state."""
    import torch
    if len(raw) > 131072 or sha256(raw).hexdigest() != digest or policy.optimizer.state:
        raise ValueError("统一 Actor 初始化文件或优化器状态无效。")
    params = weights(policy)
    with np.load(BytesIO(raw), allow_pickle=False) as loaded:
        if sorted(loaded.files) != sorted(params):
            raise ValueError("统一 Actor 层名不匹配。")
        src = {k: torch.from_numpy(loaded[k]) for k in params}
    if any(t.shape != src[k].shape or src[k].dtype != t.dtype or not torch.isfinite(src[k]).all()
           for k, t in params.items()):
        raise ValueError("统一 Actor 参数形状、类型或数值无效。")
    with torch.no_grad():
        for k, t in params.items():
            t.copy_(src[k])
