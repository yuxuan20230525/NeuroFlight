"""Produce provenance-preserving snapshots, weights, development or resume archives."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from neuroflight.configuration import export_yaml
from neuroflight.training.artifacts import MANIFEST_LIMIT_BYTES, read_local, write_json
from neuroflight.training.checkpoints import _fork_source, _restore_checkpoint, config_sha256
from neuroflight.training.managed import _model
from neuroflight.training.managed_config import (
    effective_episode_steps, effective_target_position, resolve_frozen_configuration,
)
from neuroflight.envs.reference import make_position_yaw_environment
from neuroflight.training.task_catalog import identify
from .actor import export_actor


def _environment(config, resolved, *, sampling=False):
    if task := config.get("goal_task_v2"):
        if sampling and task.get("unified"):
            # Independent deterministic probes. The saved course state is never advanced.
            task = {**task, "curriculum": {**task["curriculum"], "initial_stage": "C", "max_stage": "C"}}
        return make_position_yaw_environment(configuration=resolved, task=task, config=config)
    if task := config.get("goal_task"):
        from neuroflight.envs.goal import GoalConditionedEnv
        return GoalConditionedEnv(configuration=resolved, task=task)
    from neuroflight.envs.hover import HoverEnv
    return HoverEnv(configuration=resolved, target_position_m=effective_target_position(config),
                    max_episode_steps=effective_episode_steps(config))


def _vectors(folder, model, config, resolved):
    task = config.get("goal_task_v2", {})
    mix = task.get("unified")
    scenarios = [
        ("hover", "fixed", 128), ("transfer", "fixed", 400),
        ("track", "independent", 384), ("race", "tangent", 384),
    ] if mix else [("original", None, 1024)]
    observations, actions, episodes = [], [], []
    with closing(_environment(config, resolved, sampling=True)) as env:
        for kind, mode, horizon in scenarios:
            probe = {}
            if mix:
                level = len(mix["speeds_m_s"]["C"])-1
                probe = dict(evaluation_yaw_deg=task["precision"]["yaw_levels_deg"]["C"][-1],
                             mission=(kind, mode, level))
            remaining = horizon
            while remaining:
                seed = 11001 + len(episodes)
                obs, _ = env.reset(seed=seed, **probe)
                row = dict(seed=seed, start=len(observations), mission=kind, heading=mode)
                while remaining:
                    action, _ = model.predict(obs, deterministic=True)
                    if not np.isfinite(obs).all() or not np.isfinite(action).all():
                        raise ValueError("仿真推理出现非有限值，已停止导出。")
                    observations.append(obs.copy())
                    actions.append(action.copy())
                    remaining -= 1
                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
                episodes.append(dict(row, stop=len(observations), end_reason=info.get("end_reason")))
    vectors = folder / "test_vectors"
    vectors.mkdir()
    x, y = np.asarray(observations, dtype="<f4"), np.asarray(actions, dtype="<f4")
    x.tofile(vectors / "observations.bin")
    y.tofile(vectors / "expected_actions.bin")
    write_json(vectors / "index.json", dict(samples=len(x), dtype="float32-le", episodes=episodes,
               stage="C" if mix else None, simulator="PyBullet DIRECT", deterministic=True))
    return len(x)


def _readme(kind):
    if kind == "resume":
        return ("受信任的本机 PPO 检查点备份，包含优化器、配置、随机状态及课程记录。\n"
                "如有自定义训练代码，原始快照也包含在内。请勿直接覆盖实验库。\n")
    if kind == "config":
        return "创建及恢复时冻结的配置，含机型与场景。若选择了自定义奖励，配置中会包含该代码快照。\n"
    text = ("仅用于隔离仿真。输入使用 observation_schema.json 的 [start, stop) 切片和 SI 单位，"
            "旋翼转速输入为相对各路上限的比例。四路输出为归一化虚拟推力指令。\n"
            "actor_weights.npz 使用 float32、（输出，输入）权重矩阵，无 Critic、优化器或探索噪声。\n")
    if kind == "development":
        text += ("调用 neuroflight::predict(observation, actions)，返回 false 时本次输出无效。\n"
                 "在 cpp 目录运行 check.cpp 注释中的命令，逐行比较 actions.bin 与 "
                 "test_vectors/expected_actions.bin，四路最大绝对误差容限为 1e-5。\n"
                 "测试向量是未做神经网络内部航向变换的真实环境观测，行优先、float32 小端、无文件头。\n"
                 "回放验证只检查推理一致性，不能据此推断飞行质量或真机适用性。\n")
    return text


def _generate(run_dir: Path, checkpoint: str | None, folder: Path, *, kind, expected_hash=None):
    if kind not in ("config", "resume", "actor", "development"):
        raise ValueError("未知导出类型。")
    if run_dir.is_symlink():
        raise ValueError("实验目录不能为符号链接。")
    config = json.loads(read_local(run_dir / "configuration.json", MANIFEST_LIMIT_BYTES))
    if config.get("algo") != "ppo":
        raise ValueError("模型导出暂仅支持 PPO。")
    digest = config_sha256(config)
    if expected_hash is not None and digest != expected_hash:
        raise ValueError("实验文件与数据库中的配置哈希不一致。")
    resolved = resolve_frozen_configuration(config)
    summary = dict(format_version=1, kind=kind, run_id=run_dir.name, config_sha256=digest,
                   task_version=identify(config),
                   vehicle_sha256=config["vehicle_sha256"], scene_sha256=config["scene_sha256"],
                   observation_version=config["contract"]["observation_contract_version"])
    if kind in ("config", "resume"):
        write_json(folder / "configuration.json", config)
        for name in ("vehicle", "scene"):
            (folder / f"{name}.yaml").write_text(export_yaml(name, config[name]))
    if kind != "config":
        path, manifest, model_blob = _fork_source(run_dir, config, checkpoint)
        # Load in a disposable environment using only SB3 parameters. No custom reward is executed.
        with closing(_environment(config, resolved)) as env:
            model = _model(config, env, 42, inference=True)
            _restore_checkpoint(path, manifest, config, model)
            model.policy.set_training_mode(False)
        summary.update(checkpoint=checkpoint, step=manifest["step"], model_sha256=sha256(model_blob).hexdigest(),
                       input_size=int(model.observation_space.shape[0]))
        if kind == "resume":
            target = folder / "checkpoints" / checkpoint
            target.mkdir(parents=True)
            (target / "model.zip").write_bytes(model_blob)
            write_json(target / "manifest.json", manifest)
        else:
            summary["actor_bytes"] = export_actor(folder, config, model.policy, cpp=kind == "development")
            if kind == "development":
                with torch.inference_mode():
                    summary["samples"] = _vectors(folder, model, config, resolved)
    (folder / "README.md").write_text(_readme(kind))
    summary["sha256"] = {
        str(p.relative_to(folder)): sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*")) if p.is_file()
    }
    write_json(folder / "manifest.json", summary)
    return summary


def generate(run_dir: Path, checkpoint: str | None, destination: Path, *, kind="development", expected_hash=None):
    """Publish to a new directory only, after a complete successful export."""
    if destination.exists() or destination.is_symlink():
        raise ValueError("请为导出选择尚不存在的目录。")
    with TemporaryDirectory(dir=destination.parent, prefix=".nf-export-") as work:
        folder = Path(work) / "pack"
        folder.mkdir()
        result = _generate(run_dir, checkpoint, folder, kind=kind, expected_hash=expected_hash)
        folder.rename(destination)
    return result
