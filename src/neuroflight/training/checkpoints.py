"""发布并恢复正式训练在完整优化边界的检查点。"""

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
import os
from pathlib import Path
from pickle import UnpicklingError
import random
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
from stable_baselines3 import SAC
import torch

from .artifacts import MANIFEST_LIMIT_BYTES, MODEL_LIMIT_BYTES, read_local, write_json
from .managed_config import (
    EPISODE_CONFIG_VERSION, LEGACY_CONFIG_VERSION, STABLE_ARRIVAL_PPO_RECIPE, effective_target_position, training_seeds,
)


CHECKPOINT_VERSION = 1
V2_CHECKPOINT_VERSION = 2
REPLAY_FIELDS = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")
CHECKPOINT_NAME = re.compile(r"([0-9]{8,})-([0-9]{12,})")
RESTORE_ERRORS = (BadZipFile, EOFError, UnpicklingError, OSError, OverflowError,
                  RuntimeError, TypeError, ValueError, KeyError)


def config_sha256(config: dict) -> str:
    canonical = json.dumps(config, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def _file_digest(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"缺少检查点文件 {path.name}。")
    with path.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        digest = sha256()
        while block := source.read(1024 * 1024):
            digest.update(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_replay(path: Path, model: SAC) -> dict:
    buffer = model.replay_buffer
    rows = buffer.size()
    arrays = {field: getattr(buffer, field)[:rows] for field in REPLAY_FIELDS}
    if any(not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("SAC 经验回放包含非有限值。")
    np.savez(path, allow_pickle=False, **arrays)
    return {"capacity": buffer.buffer_size, "pos": buffer.pos, "full": buffer.full, "rows": rows}


def _check_policy_weights(model) -> None:
    if not all(torch.isfinite(parameter).all() for parameter in model.policy.parameters()):
        raise ValueError("检查点中的模型权重包含非有限值。")


def _rng_snapshot(model) -> dict:
    name, keys, index, has_gauss, gaussian = np.random.get_state()
    return {"python": random.getstate(), "numpy": [name, keys.tolist(), index, has_gauss, gaussian],
            "torch_cpu": torch.get_rng_state().tolist(),
            "action_space": model.action_space.np_random.bit_generator.state}


def _validated_rng(state: dict):
    source = state["python"]
    if not isinstance(source, list) or len(source) != 3 or not isinstance(source[1], list):
        raise ValueError("检查点的 Python 随机状态无效。")
    python = (source[0], tuple(source[1]), source[2])
    random.Random().setstate(python)
    name, keys, index, has_gauss, gaussian = state["numpy"]
    if (name != "MT19937" or len(keys) != 624 or any(type(key) is not int or not 0 <= key <= 0xFFFFFFFF for key in keys)
            or type(index) is not int or not 0 <= index <= 624 or has_gauss not in (0, 1) or not np.isfinite(gaussian)):
        raise ValueError("检查点的 NumPy 随机状态无效。")
    numpy = (name, np.asarray(keys, dtype=np.uint32), index, has_gauss, gaussian)
    values = state["torch_cpu"]
    if (len(values) != torch.get_rng_state().numel()
            or any(type(value) is not int or not 0 <= value <= 255 for value in values)):
        raise ValueError("检查点的 Torch 随机状态无效。")
    cpu = torch.tensor(values, dtype=torch.uint8)
    torch.Generator(device="cpu").set_state(cpu)
    action_space = np.random.default_rng()
    action_space.bit_generator.state = state["action_space"]
    return python, numpy, cpu, action_space.bit_generator.state


def publish_checkpoint(
    run_dir: Path, config: dict, model, attempt_id: int, episode_count: int, *, continuation: dict | None = None,
    retarget: dict | None = None, fork: dict | None = None,
) -> dict:
    root = run_dir / "checkpoints"
    root.mkdir(exist_ok=True)
    step = model.num_timesteps
    checkpoint_id = f"{attempt_id:08d}-{step:012d}"
    final_path = root / checkpoint_id
    v2 = "goal_task_v2" in config
    if config.get("ppo_training_recipe") == STABLE_ARRIVAL_PPO_RECIPE:
        from .stable_reward_split_credit import SplitBonusPPO

        if not isinstance(model, SplitBonusPPO):
            raise ValueError("稳定到达 PPO 检查点需要保存独立终局价值状态。")
        _validate_split_bonus_state(config, model.split_credit_spec, model.split_credit_state, episode_count)
    _check_policy_weights(model)
    with TemporaryDirectory(prefix=".checkpoint-", dir=root) as temporary:
        staged = Path(temporary) / "payload"
        staged.mkdir()
        model.save(staged / "model.zip")
        paths = [staged / "model.zip"]
        target = effective_target_position(config)
        manifest = {
            "format_version": V2_CHECKPOINT_VERSION if v2 else CHECKPOINT_VERSION,
            "checkpoint_id": checkpoint_id,
            "attempt_id": attempt_id,
            "step": step,
            "updates": model._n_updates,
            "episode_count": episode_count,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": config,
            "config_sha256": config_sha256(config),
            "target_position_m": list(target) if target is not None else None,
        }
        if config["format_version"] >= EPISODE_CONFIG_VERSION:
            manifest["rng_seeds"] = {"main_seed": config["seed"], **training_seeds(config["seed"], 1 if v2 else attempt_id)}
        if v2 or "goal_task" in config:
            manifest["curriculum_state"] = model.get_env().env_method("curriculum_state")[0]
        if v2:
            if manifest["curriculum_state"]["environment_steps"] != step:
                raise ValueError("检查点的环境累计步数与模型计数不一致。")
            manifest["runtime_rng"] = _rng_snapshot(model)
        if continuation is not None:
            manifest["continuation"] = continuation
        if retarget is not None:
            manifest["retarget"] = retarget
        if fork is not None:
            manifest["fork"] = fork
        if isinstance(model, SAC):
            log_entropy = float(model.log_ent_coef.item())
            if not np.isfinite(log_entropy):
                raise ValueError("SAC 熵系数包含非有限值。")
            replay_path = staged / "replay.npz"
            manifest["replay"] = _write_replay(replay_path, model)
            manifest["log_entropy_coefficient"] = log_entropy
            paths.append(replay_path)
        manifest["files"] = {path.name: _file_digest(path) for path in paths}
        manifest_path = staged / "manifest.json"
        write_json(manifest_path, manifest)
        for path in [*paths, manifest_path]:
            with path.open("rb") as file:
                os.fsync(file.fileno())
        _sync_directory(staged)
        if final_path.exists():
            raise ValueError(f"检查点 {checkpoint_id} 已存在。")
        staged.rename(final_path)
        _sync_directory(root)
        _sync_directory(run_dir)
    return _summary(final_path, manifest)


def _summary(path: Path, manifest: dict) -> dict:
    return {
        "checkpoint_id": manifest["checkpoint_id"],
        "path": f"checkpoints/{path.name}",
        "step": manifest["step"],
        "completed_steps": manifest["step"],
        "updates": manifest["updates"],
        "episode_count": manifest["episode_count"],
        "attempt_id": manifest["attempt_id"],
        "created_at": manifest["created_at"],
        "bytes": sum(file["bytes"] for file in manifest["files"].values()) + (path / "manifest.json").stat().st_size,
        "replay_size": manifest.get("replay", {}).get("rows", 0),
        **({"curriculum_state": manifest["curriculum_state"]} if "curriculum_state" in manifest else {}),
    }


def _load_manifest(path: Path) -> dict:
    return json.loads(read_local(path / "manifest.json", MANIFEST_LIMIT_BYTES))


def _validate_manifest(path: Path, manifest: dict, config: dict, is_sac: bool) -> None:
    v2 = "goal_task_v2" in config
    expected_version = V2_CHECKPOINT_VERSION if v2 else CHECKPOINT_VERSION
    if not isinstance(manifest, dict) or manifest.get("format_version") != expected_version:
        raise ValueError("检查点清单版本不受支持。")
    saved_config = manifest.get("config")
    saved_digest = manifest.get("config_sha256")
    if (not isinstance(saved_config, dict) or saved_digest != config_sha256(saved_config)
            or saved_digest != config_sha256(config)):
        raise ValueError("检查点的冻结配置与当前运行不一致。")
    target = effective_target_position(config)
    if (config["format_version"] != LEGACY_CONFIG_VERSION or "target_position_m" in manifest) and (
        "target_position_m" not in manifest or manifest["target_position_m"] != (list(target) if target is not None else None)
    ):
        raise ValueError("检查点的悬停目标与冻结配置不一致。")
    position = CHECKPOINT_NAME.fullmatch(path.name)
    attempt_id, step = map(int, position.groups())
    if (
        manifest.get("checkpoint_id") != path.name or manifest.get("attempt_id") != attempt_id
        or manifest.get("step") != step or step > config["steps"]
    ):
        raise ValueError("检查点编号或训练步数无效。")
    if config["format_version"] >= EPISODE_CONFIG_VERSION and manifest.get("rng_seeds") != (
        {"main_seed": config["seed"], **training_seeds(config["seed"], 1 if v2 else attempt_id)}
    ):
        raise ValueError("检查点的随机种子与冻结配置不一致。")
    if (v2 or "goal_task" in config) and not isinstance(manifest.get("curriculum_state"), dict):
        raise ValueError("目标条件检查点缺少课程状态。")
    if v2 and (manifest["curriculum_state"].get("environment_steps") != step
               or not isinstance(manifest.get("runtime_rng"), dict)):
        raise ValueError("v2 检查点的课程进度或随机状态不完整。")
    if not is_sac and step % config["hyperparameters"]["n_steps"]:
        raise ValueError("PPO 检查点并非完整采样边界。")
    if any(type(manifest.get(key)) is not int or not 0 <= manifest[key] for key in ("updates", "episode_count")):
        raise ValueError("检查点的更新数或回合数无效。")
    if not isinstance(manifest.get("created_at"), str):
        raise ValueError("检查点缺少有效创建时间。")
    names = {"model.zip", "replay.npz"} if is_sac else {"model.zip"}
    if not isinstance(manifest.get("files"), dict) or set(manifest["files"]) != names:
        raise ValueError("检查点的文件布局无效。")


def _model_payload(path: Path, manifest: dict, is_sac: bool) -> bytes:
    payload = read_local(path / "model.zip", MODEL_LIMIT_BYTES)
    if manifest["files"]["model.zip"] != {"bytes": len(payload), "sha256": sha256(payload).hexdigest()}:
        raise ValueError("模型文件的 SHA-256 校验失败。")
    required = {"policy.pth", "policy.optimizer.pth"}
    if is_sac:
        required = {"policy.pth", "actor.optimizer.pth", "critic.optimizer.pth", "ent_coef_optimizer.pth"}
    with ZipFile(BytesIO(payload)) as archive:
        items = archive.infolist()
        names = {item.filename for item in items}
        weights = {name for name in names if name.endswith(".pth")}
        if len(items) != len(names) or not required.issubset(weights) or weights - required - {"pytorch_variables.pth"}:
            raise ValueError("检查点的模型权重布局无效。")
        if sum(item.file_size for item in items) > MODEL_LIMIT_BYTES:
            raise ValueError("检查点的模型解压大小超出限制。")
    return payload


def _restore_replay(path: Path, manifest: dict, model: SAC, *, apply: bool = True) -> None:
    buffer = model.replay_buffer
    cursor = manifest.get("replay")
    if not isinstance(cursor, dict) or cursor.get("capacity") != buffer.buffer_size:
        raise ValueError("SAC 回放容量与冻结配置不一致。")
    pos, full, rows = (cursor.get(field) for field in ("pos", "full", "rows"))
    if (
        type(pos) is not int or not 0 <= pos < buffer.buffer_size or type(full) is not bool
        or type(rows) is not int or rows != (buffer.buffer_size if full else pos)
        or pos != manifest["step"] % buffer.buffer_size or full != (manifest["step"] >= buffer.buffer_size)
    ):
        raise ValueError("SAC 回放游标无效。")
    replay_path = path / "replay.npz"
    array_sizes = {field: getattr(buffer, field)[:rows].nbytes for field in REPLAY_FIELDS}
    limit = sum(array_sizes.values()) + 4096
    if replay_path.stat().st_size > limit or _file_digest(replay_path) != manifest["files"]["replay.npz"]:
        raise ValueError("SAC 回放大小或 SHA-256 校验失败。")
    with ZipFile(replay_path) as archive:
        items = archive.infolist()
        names = {item.filename for item in items}
        if len(items) != len(REPLAY_FIELDS) or names != {f"{field}.npy" for field in REPLAY_FIELDS}:
            raise ValueError("SAC 回放字段结构无效。")
        if any(item.file_size > array_sizes[item.filename.removesuffix(".npy")] + 512 for item in items):
            raise ValueError("SAC 回放解压大小超出限制。")
        for item in items:
            field = item.filename.removesuffix(".npy")
            with archive.open(item) as entry:
                if np.lib.format.read_magic(entry) != (1, 0):
                    raise ValueError(f"SAC 回放字段 {field} 的文件版本无效。")
                shape, _, dtype = np.lib.format.read_array_header_1_0(entry)
                expected = getattr(buffer, field)[:rows]
                if shape != expected.shape or dtype != expected.dtype or entry.tell() + expected.nbytes != item.file_size:
                    raise ValueError(f"SAC 回放字段 {field} 的文件布局无效。")
    with np.load(replay_path, allow_pickle=False) as data:
        for field in REPLAY_FIELDS:
            destination = getattr(buffer, field)[:rows]
            values = data[field]
            if values.shape != destination.shape or values.dtype != destination.dtype or not np.isfinite(values).all():
                raise ValueError(f"SAC 回放字段 {field} 的内容无效。")
            if field in {"dones", "timeouts"} and np.any((values != 0) & (values != 1)):
                raise ValueError(f"SAC 回放字段 {field} 的标志无效。")
            if apply:
                destination[:] = values
    if apply:
        buffer.pos, buffer.full = pos, full


def _saved_entropy(manifest: dict) -> float:
    entropy = manifest.get("log_entropy_coefficient")
    if type(entropy) not in (float, int) or not np.isfinite(entropy):
        raise ValueError("SAC 检查点缺少有效的熵系数。")
    return entropy


def _candidates(run_dir: Path) -> list[Path]:
    root = run_dir / "checkpoints"
    candidates = []
    if root.is_dir():
        for path in root.iterdir():
            match = CHECKPOINT_NAME.fullmatch(path.name)
            if match and path.is_dir() and not path.is_symlink():
                candidates.append((tuple(map(int, match.groups())), path))
    return [path for _, path in sorted(candidates, reverse=True)]


def _validate_split_bonus_state(config, specification, snapshot, episode_count):
    from .stable_reward_split_credit import UNDISCOUNTED_SPLIT_BONUS_CREDIT, BonusValueEstimator

    task = config["goal_task_v2"]
    scoring = task["scoring"]
    expected_fits = episode_count if scoring["early_arrival_max"] or scoring["sustained_hover_max"] else 0
    if (specification != UNDISCOUNTED_SPLIT_BONUS_CREDIT or not isinstance(snapshot, dict)
            or snapshot.keys() != {"completed_episodes", "groups"} or snapshot["completed_episodes"] != expected_fits):
        raise ValueError("检查点的终局奖励估值记录与 PPO 训练方案或已完成回合数不一致。")
    dt = config["reward_scoring"]["control_dt_s"]
    hold_steps = max(1, ceil(task["success"]["hold_s"] / dt - 1e-12))
    estimator = BonusValueEstimator(task["max_episode_steps"], hold_steps,
                                    scoring["early_arrival_max"], scoring["sustained_hover_max"], specification)
    estimator.restore(snapshot)


def _split_bonus_state(config, payload, episode_count):
    if config.get("ppo_training_recipe") != STABLE_ARRIVAL_PPO_RECIPE:
        return None
    # The serialized weights and audit history have already passed the model hash
    # and decompression budget. This path only reads ordinary JSON data.
    with ZipFile(BytesIO(payload)) as archive:
        metadata = json.loads(archive.read("data"))
    if not isinstance(metadata, dict):
        raise ValueError("检查点缺少有效的 PPO 模型字段。")
    specification = metadata.get("split_credit_spec")
    snapshot = metadata.get("split_credit_state")
    _validate_split_bonus_state(config, specification, snapshot, episode_count)
    return snapshot


def _restore_checkpoint(path: Path, manifest: dict, config: dict, model) -> dict:
    is_sac = isinstance(model, SAC)
    _validate_manifest(path, manifest, config, is_sac)
    payload = _model_payload(path, manifest, is_sac)
    bonus_state = _split_bonus_state(config, payload, manifest["episode_count"])
    split_learner = False
    if bonus_state is not None:
        from .stable_reward_split_credit import UNDISCOUNTED_SPLIT_BONUS_CREDIT, SplitBonusPPO

        split_learner = isinstance(model, SplitBonusPPO)
        if split_learner and model.split_credit_spec != UNDISCOUNTED_SPLIT_BONUS_CREDIT:
            raise ValueError("PPO 学习器的终局奖励估值与冻结训练方案不一致。")
        if not split_learner and getattr(model, "_stable_arrival_inference_recipe", None) != STABLE_ARRIVAL_PPO_RECIPE:
            raise ValueError("该 PPO 检查点需要使用冻结的稳定到达训练方案。")
    v2 = "goal_task_v2" in config
    rng = _validated_rng(manifest["runtime_rng"]) if v2 else None
    # SB3's weights-only path intentionally ignores cloudpickled algorithm metadata.
    model.set_parameters(BytesIO(payload), exact_match=True, device="cpu")
    _check_policy_weights(model)
    if is_sac:
        with torch.no_grad():
            model.log_ent_coef.fill_(_saved_entropy(manifest))
        _restore_replay(path, manifest, model)
    if v2 or "goal_task" in config:
        model.get_env().env_method("restore_curriculum", manifest["curriculum_state"])
    if rng is not None:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        model.action_space.np_random.bit_generator.state = rng[3]
    if bonus_state is not None and split_learner:
        model.restore_bonus_state(bonus_state)
    model.num_timesteps = manifest["step"]
    model._n_updates = manifest["updates"]
    model._episode_num = manifest["episode_count"]
    return _summary(path, manifest)


def restore_latest(run_dir: Path, config: dict, model, warn, *, checkpoint_id: str | None = None) -> dict:
    if checkpoint_id is not None and not CHECKPOINT_NAME.fullmatch(checkpoint_id):
        raise ValueError("检查点编号格式无效。")
    for path in _candidates(run_dir):
        if checkpoint_id is not None and path.name != checkpoint_id:
            continue
        try:
            return _restore_checkpoint(path, _load_manifest(path), config, model)
        except RESTORE_ERRORS as error:
            if checkpoint_id is not None:
                raise ValueError(f"指定检查点 {path.name} 无法使用：{error}") from error
            warn(f"checkpoints/{path.name}", f"检查点 {path.name} 无法使用，将尝试更早的检查点。{error}")
    if checkpoint_id is not None:
        raise ValueError(f"找不到指定检查点 {checkpoint_id}。")
    raise ValueError("找不到完整兼容的检查点。")


def _fork_source(run_dir: Path, config: dict, checkpoint_id: str):
    if not isinstance(checkpoint_id, str) or not CHECKPOINT_NAME.fullmatch(checkpoint_id):
        raise ValueError("来源检查点编号格式无效。")
    directory = run_dir / "checkpoints" / checkpoint_id
    if any(path.is_symlink() for path in (run_dir, directory.parent, directory)) or not directory.is_dir():
        raise ValueError("找不到合法的来源检查点目录。")
    is_sac = config["algo"] == "sac"
    manifest = _load_manifest(directory)
    _validate_manifest(directory, manifest, config, is_sac)
    payload = _model_payload(directory, manifest, is_sac)
    _split_bonus_state(config, payload, manifest["episode_count"])
    if is_sac and _file_digest(directory / "replay.npz") != manifest["files"]["replay.npz"]:
        raise ValueError("来源检查点回放校验失败。")
    return directory, manifest, payload


def verify_fork_checkpoint(run_dir: Path, config: dict, checkpoint_id: str) -> dict:
    directory, manifest, _ = _fork_source(run_dir, config, checkpoint_id)
    return {
        **_summary(directory, manifest),
        "configuration_sha256": manifest["config_sha256"],
        "model_sha256": manifest["files"]["model.zip"]["sha256"],
        "curriculum_state": manifest.get("curriculum_state"),
    }


def restore_fork_weights(run_dir: Path, config: dict, checkpoint_id: str, model, *, model_sha256: str,
                         target_config: dict | None = None) -> None:
    _, manifest, payload = _fork_source(run_dir, config, checkpoint_id)
    if manifest["files"]["model.zip"]["sha256"] != model_sha256:
        raise ValueError("来源模型已变更。")
    with ZipFile(BytesIO(payload)) as archive, archive.open("policy.pth") as file:
        weights = torch.load(file, map_location="cpu", weights_only=True)
    current = model.policy.state_dict()
    if target_config is not None:
        from .managed_config import can_widen_unified_reference

        if can_widen_unified_reference(config, target_config):
            from .reference_ablation_env import ReferenceAblationPolicy
            source_width = config["contract"]["observation_dimensions"]
            width = target_config["contract"]["observation_dimensions"]

            if not isinstance(model.policy, ReferenceAblationPolicy) or model.observation_space.shape != (width,):
                raise ValueError(f"目标策略必须使用 {width} 维统一 Actor 契约。")
            for name in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
                tensor = weights.get(name) if isinstance(weights, dict) else None
                expected = current[name]
                if (not isinstance(tensor, torch.Tensor) or tensor.dtype != expected.dtype
                        or tensor.shape != (expected.shape[0], source_width)):
                    raise ValueError(f"来源模型首层与 {source_width} 维契约不一致：{name}")
                weights[name] = torch.nn.functional.pad(tensor, (0, expected.shape[1] - source_width))
    from neuroflight.envs.trajectory import TRACKING_OBS
    from neuroflight.envs.goal_v2 import OBSERVATION_CONTRACT_VERSION as YAW_OBS
    source_dim = {YAW_OBS:19, TRACKING_OBS:22}.get(config["contract"]["observation_contract_version"])
    migrate = (model.observation_space.shape == (23,) and source_dim is not None
               and config["policy"] == "PrecisionPolicy")
    if migrate and isinstance(weights, dict):
        # Validate the full source, including tensors that will not be transferred.
        base_keys = {k for k in current if not k.startswith(("hold_actor.", "hold_head."))}
        if weights.keys() != base_keys:
            raise ValueError("来源策略键名不匹配。")
        for key in base_keys:
            tensor, expected = weights[key],current[key]
            first = key in ("mlp_extractor.policy_net.0.weight","mlp_extractor.value_net.0.weight")
            shape = (expected.shape[0],source_dim) if first else expected.shape
            if (not isinstance(tensor,torch.Tensor) or tensor.shape != shape or tensor.dtype != expected.dtype
                    or not torch.isfinite(tensor).all()):
                raise ValueError(f"来源模型张量无效或不兼容：{key}")
            if not _is_actor_parameter(key,False):
                weights[key] = expected
            elif first:
                weights[key] = torch.nn.functional.pad(tensor,(0,23-source_dim))
        for key in current.keys()-base_keys:
            weights[key] = weights[key.replace("hold_actor.","mlp_extractor.policy_net.").replace("hold_head.","action_net.")]
    if not isinstance(weights, dict) or weights.keys() != current.keys():
        raise ValueError("派生实验与来源检查点的网络结构不一致。")
    from neuroflight.envs.goal_v2 import OBSERVATION_CONTRACT_VERSION
    widen = (config["contract"]["observation_contract_version"] == OBSERVATION_CONTRACT_VERSION
             and config["policy"] == "PrecisionPolicy" and model.observation_space.shape == (22,))
    for key, expected in current.items():
        value = weights[key]
        if widen and key in {"mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"}:
            if not isinstance(value, torch.Tensor) or value.shape != (expected.shape[0], 19):
                raise ValueError("轨迹迁移需要完整的 19 维精度网络。")
            value = weights[key] = torch.nn.functional.pad(value, (0, 3))
        if (not isinstance(value, torch.Tensor) or value.shape != expected.shape or value.dtype != expected.dtype
                or not torch.isfinite(value).all()):
            raise ValueError(f"来源模型张量无效或不兼容：{key}")
    if isinstance(model, SAC):
        model.actor.load_state_dict({key.removeprefix("actor."): value for key, value in weights.items()
                                     if key.startswith("actor.")})
        model.critic.load_state_dict({key.removeprefix("critic."): value for key, value in weights.items()
                                      if key.startswith("critic.")})
        model.critic_target.load_state_dict(model.critic.state_dict())
    else:
        model.policy.load_state_dict(weights)


def restore_pending_fork(run_dir: Path, config: dict, model, origin: dict, warn) -> dict | None:
    for path in _candidates(run_dir):
        try:
            manifest = _load_manifest(path)
            if manifest.get("fork") != origin or manifest.get("step") != 0:
                raise ValueError("启动检查点的派生来源不一致。")
            return _restore_checkpoint(path, manifest, config, model)
        except RESTORE_ERRORS as error:
            warn(f"checkpoints/{path.name}", f"派生启动检查点无效：{error}")
    return None


def _is_actor_parameter(name: str, is_sac: bool) -> bool:
    if is_sac:
        return name.startswith("actor.")
    return name == "log_std" or name.startswith(("mlp_extractor.policy_net.", "action_net."))


def _restore_actor_checkpoint(path: Path, manifest: dict, config: dict, model, reverse_position_error: bool) -> dict:
    is_sac = isinstance(model, SAC)
    _validate_manifest(path, manifest, config, is_sac)
    payload = _model_payload(path, manifest, is_sac)
    with ZipFile(BytesIO(payload)) as archive, archive.open("policy.pth") as policy_file:
        saved = torch.load(policy_file, map_location="cpu", weights_only=True)
    current = model.policy.state_dict()
    if not isinstance(saved, dict) or saved.keys() != current.keys():
        raise ValueError("源模型与当前控制网络的参数名称不一致。")
    for name, tensor in current.items():
        value = saved[name]
        if (not isinstance(value, torch.Tensor) or value.shape != tensor.shape or value.dtype != tensor.dtype
                or not torch.isfinite(value).all()):
            raise ValueError(f"源模型的参数 {name} 不兼容或含非有限数值。")
    if is_sac:
        _saved_entropy(manifest)
        _restore_replay(path, manifest, model, apply=False)
    first_actor_layer = "mlp_extractor.policy_net.0.weight"
    if reverse_position_error and (is_sac or first_actor_layer not in current or current[first_actor_layer].shape != (32, 17)):
        raise ValueError("旧策略输入层与目标条件观测不兼容。")
    summary = _summary(path, manifest)
    with torch.no_grad():
        for name, tensor in current.items():
            if _is_actor_parameter(name, is_sac):
                tensor.copy_(saved[name])
                if reverse_position_error and name == first_actor_layer:
                    tensor[:, :3].neg_()
    return summary


def restore_latest_actor(run_dir: Path, config: dict, model, warn, *, reverse_position_error: bool = False) -> dict:
    """Validate source checkpoints and copy only policy tensors into a fresh learner."""
    for path in _candidates(run_dir):
        try:
            return _restore_actor_checkpoint(path, _load_manifest(path), config, model, reverse_position_error)
        except RESTORE_ERRORS as error:
            warn(f"checkpoints/{path.name}", f"检查点 {path.name} 无法使用，将尝试更早的检查点。{error}")
    raise ValueError("找不到完整兼容的源检查点。")


def _source_reference_matches(origin: dict) -> bool:
    reference = origin["source_checkpoint"]
    step = origin["source_step"]
    if type(step) is not int or not isinstance(reference, str) or not reference.startswith("checkpoints/"):
        return False
    match = CHECKPOINT_NAME.fullmatch(reference.removeprefix("checkpoints/"))
    return match is not None and int(match.group(2)) == step


def restore_pending_baseline(run_dir: Path, source_run_id: str, additional_steps: int, model, config_for_step, warn):
    """复用已发布但尚未记入 SQLite 的续训基准。"""
    for path in _candidates(run_dir):
        try:
            manifest = _load_manifest(path)
            origin = manifest.get("continuation") if isinstance(manifest, dict) else None
            if (not isinstance(origin, dict) or set(origin) != {
                "source_run_id", "source_checkpoint", "source_step", "additional_steps",
            } or origin["source_run_id"] != source_run_id or origin["additional_steps"] != additional_steps):
                raise ValueError("续训来源与待启动记录不一致。")
            source_step = origin["source_step"]
            if source_step != manifest.get("step") or not _source_reference_matches(origin):
                raise ValueError("续训来源的路径或步数无效。")
            config = config_for_step(source_step)
            return config, _restore_checkpoint(path, manifest, config, model), origin
        except RESTORE_ERRORS as error:
            warn(f"checkpoints/{path.name}", f"已发布的续训基准不可用：{error}")
    return None


def restore_pending_retarget(run_dir: Path, config: dict, model, expected_origin: dict, warn):
    """Recover the new job's zero-step checkpoint after an interrupted startup commit."""
    expected_keys = expected_origin.keys() | {"source_checkpoint", "source_step"}
    for path in _candidates(run_dir):
        try:
            manifest = _load_manifest(path)
            origin = manifest.get("retarget") if isinstance(manifest, dict) else None
            if (not isinstance(origin, dict) or origin.keys() != expected_keys
                    or any(origin[key] != value for key, value in expected_origin.items())
                    or not _source_reference_matches(origin)):
                raise ValueError("新目标训练来源与待启动记录不一致。")
            if any(manifest.get(key) != 0 for key in ("step", "updates", "episode_count")):
                raise ValueError("新目标训练基准的计数必须为零。")
            return _restore_checkpoint(path, manifest, config, model), origin
        except RESTORE_ERRORS as error:
            warn(f"checkpoints/{path.name}", f"已发布的新目标训练基准不可用：{error}")
    return None
