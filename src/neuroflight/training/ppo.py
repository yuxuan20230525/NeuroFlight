"""在隔离的 PyBullet 环境运行 PPO 训练与独立评估。"""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from neuroflight.envs.hover import HoverEnv

from .artifacts import (
    MANIFEST_LIMIT_BYTES,
    MODEL_LIMIT_BYTES,
    contract,
    read_local,
    runtime_versions,
    training_data_directory,
    write_json,
)
from .slots import exclusive_training


PRESET = {"n_steps": 256, "batch_size": 64, "n_epochs": 2, "learning_rate": 3e-4}
HIDDEN_LAYERS = [32, 32]
EVAL_SEEDS = tuple(range(1001, 1006))
FORMAT_VERSION = 1


class _SamplingMonitor(Monitor):
    def __init__(self, env: HoverEnv):
        super().__init__(env)
        self.sampled_steps = 0
        self.probe = None

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        if self.probe is None:
            self.probe = observation.copy()
        return observation, info

    def step(self, action):
        result = super().step(action)
        self.sampled_steps += 1
        return result


@contextmanager
def _single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _model(env, seed: int) -> PPO:
    return PPO("MlpPolicy", env, device="cpu", seed=seed, policy_kwargs={"net_arch": HIDDEN_LAYERS}, **PRESET)


def _actor_parameters(model: PPO) -> tuple[torch.Tensor, ...]:
    policy = model.policy
    return tuple(tensor.detach().clone() for tensor in (
        *policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters(), policy.log_std,
    ))


def _training_metrics(model: PPO, monitored: _SamplingMonitor, before: tuple[torch.Tensor, ...]) -> dict:
    after = _actor_parameters(model)
    update = torch.linalg.vector_norm(torch.cat([
        (new.to(torch.float64) - old.to(torch.float64)).flatten()
        for old, new in zip(before, after, strict=True)
    ])).item()
    if not np.isfinite(update) or update <= 0:
        raise RuntimeError("PPO 未产生有限且非零的策略参数更新。")
    metrics = {
        name: float(value)
        for name, value in model.logger.name_to_value.items()
        if name.startswith("train/")
    }
    episode_returns = monitored.get_episode_rewards()
    episode_lengths = monitored.get_episode_lengths()
    if not np.isfinite([*metrics.values(), *episode_returns]).all():
        raise RuntimeError("训练数据包含非有限值。")
    return {
        "actor_parameter_l2_change": update,
        "completed_episodes": len(episode_returns),
        "episode_returns": episode_returns,
        "episode_lengths": episode_lengths,
        "last_update": metrics,
    }


@exclusive_training
def train_ppo(*, profile: str = "x500", seed: int = 42, steps: int = 2048, data_dir: Path | None = None) -> dict:
    """训练一个 CPU PPO 模型，并保存版本化的独立评估所需产物。"""
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("训练种子必须是 0 到 4294967295 之间的整数。")
    if type(steps) is not int or steps < PRESET["n_steps"] or steps % PRESET["n_steps"]:
        raise ValueError("训练步数必须至少为 256，且是 256 的整数倍。")
    run_contract = contract(profile)
    root = training_data_directory(data_dir)
    policy_seed, environment_seed = (
        int(child.generate_state(1)[0]) for child in np.random.SeedSequence(seed).spawn(2)
    )
    time = datetime.now(timezone.utc)
    run_dir = root / f"{time:%Y%m%dT%H%M%SZ}-ppo-{profile}-{uuid4().hex[:8]}"

    with _single_torch_thread(), closing(DummyVecEnv([lambda: _SamplingMonitor(HoverEnv(profile=profile))])) as env:
        monitored = env.envs[0]
        model = _model(env, policy_seed)
        env.seed(environment_seed)
        initial_actor = _actor_parameters(model)
        model.learn(total_timesteps=steps)
        sampled_steps = monitored.sampled_steps
        if sampled_steps != steps or model.num_timesteps != steps:
            raise RuntimeError(f"PPO 实际采样 {sampled_steps} 步，预期 {steps} 步。")
        metrics = _training_metrics(model, monitored, initial_actor)
        probe = monitored.probe
        probe_action = model.predict(probe, deterministic=True)[0]
        if not env.action_space.contains(probe_action):
            raise RuntimeError("模型输出超出动作空间。")

        with TemporaryDirectory(prefix=".neuroflight-ppo-", dir=root) as temporary:
            staging = Path(temporary) / "run"
            staging.mkdir()
            checkpoint = staging / "model.zip"
            model.save(checkpoint)
            manifest = {
                "format_version": FORMAT_VERSION,
                "run_id": run_dir.name,
                "created_at": time.isoformat(),
                "algorithm": "ppo",
                "device": "cpu",
                "config": {"policy": "MlpPolicy", "net_arch": HIDDEN_LAYERS, "env_count": 1, **PRESET},
                "seed": seed,
                "policy_seed": policy_seed,
                "environment_seed": environment_seed,
                "sampled_steps": sampled_steps,
                "versions": runtime_versions(),
                "contract": run_contract,
                "metrics": metrics,
                "model_sha256": sha256(read_local(checkpoint, MODEL_LIMIT_BYTES)).hexdigest(),
                "probe": {"observation": probe.tolist(), "action": probe_action.tolist()},
            }
            write_json(staging / "manifest.json", manifest)
            staging.rename(run_dir)

    return {
        "run_dir": str(run_dir),
        "profile": profile,
        "sampled_steps": sampled_steps,
        "actor_parameter_l2_change": metrics["actor_parameter_l2_change"],
        "model": str(run_dir / "model.zip"),
        "manifest": str(run_dir / "manifest.json"),
    }


def _load_artifacts(run_dir: Path) -> tuple[dict, bytes]:
    try:
        manifest = json.loads(read_local(run_dir / "manifest.json", MANIFEST_LIMIT_BYTES))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("无法读取训练产物清单。") from error
    if not isinstance(manifest, dict) or manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError("不支持的训练产物清单版本。")
    if manifest.get("algorithm") != "ppo" or manifest.get("device") != "cpu":
        raise ValueError("请选择本机隔离仿真产生的 CPU PPO 模型目录。")
    if manifest.get("config") != {"policy": "MlpPolicy", "net_arch": HIDDEN_LAYERS, "env_count": 1, **PRESET}:
        raise ValueError("模型配置与当前 PPO 冒烟配置不兼容。")
    metadata = manifest.get("contract")
    if not isinstance(metadata, dict) or metadata != contract(metadata.get("profile")):
        raise ValueError("模型的机型、参数哈希或环境契约与当前版本不一致。")
    if manifest.get("versions") != runtime_versions():
        raise ValueError("模型依赖版本与当前环境不一致。")
    payload = read_local(run_dir / "model.zip", MODEL_LIMIT_BYTES)
    if sha256(payload).hexdigest() != manifest.get("model_sha256"):
        raise ValueError("模型文件 SHA-256 校验失败。")
    try:
        with ZipFile(BytesIO(payload)) as archive:
            members = archive.infolist()
            weights = [member.filename for member in members if member.filename.endswith(".pth")]
            permitted = {"policy.pth", "policy.optimizer.pth"}
            if not permitted.issubset(weights) or set(weights) - permitted - {"pytorch_variables.pth"}:
                raise ValueError("模型权重文件结构无效。")
            if len({member.filename for member in members}) != len(members):
                raise ValueError("模型压缩包中存在重复文件。")
            if sum(member.file_size for member in members) > MODEL_LIMIT_BYTES:
                raise ValueError("模型解压内容超出大小限制。")
    except BadZipFile as error:
        raise ValueError("模型文件不是有效的 ZIP 压缩包。") from error
    return manifest, payload


def _probe_compatible(model: PPO, manifest: dict) -> None:
    try:
        probe = np.asarray(manifest["probe"]["observation"], dtype=np.float32)
        expected_action = np.asarray(manifest["probe"]["action"], dtype=np.float32)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("训练清单缺少有效的策略探针。") from error
    if not model.observation_space.contains(probe) or not model.action_space.contains(expected_action):
        raise ValueError("训练清单的策略探针与环境空间不一致。")
    restored_action = model.predict(probe, deterministic=True)[0]
    if not np.allclose(restored_action, expected_action, rtol=0, atol=1e-7):
        raise RuntimeError("重新加载后的确定性动作与保存时不一致。")


def _evaluate_episode(model: PPO, env: HoverEnv, seed: int) -> dict:
    observation, _ = env.reset(seed=seed)
    returns, squared_errors = [], []
    terminated = truncated = False
    while not (terminated or truncated):
        action = model.predict(observation, deterministic=True)[0]
        observation, reward, terminated, truncated, info = env.step(action)
        returns.append(reward)
        squared_errors.append(info["position_error_m"] ** 2)
    return {
        "seed": seed,
        "return": float(sum(returns)),
        "length": len(returns),
        "position_rmse_m": float(np.sqrt(np.mean(squared_errors))),
        "terminated": terminated,
        "truncated": truncated,
        "end_reason": info["end_reason"],
    }


def evaluate_run(run_dir: Path) -> dict:
    """从本地训练目录恢复权重，并以五个固定种子重新仿真。"""
    run_dir = Path(run_dir).expanduser().resolve()
    manifest, payload = _load_artifacts(run_dir)
    profile = manifest["contract"]["profile"]
    with _single_torch_thread(), closing(HoverEnv(profile=profile)) as env:
        model = _model(env, EVAL_SEEDS[0])
        try:
            # set_parameters uses SB3's weights-only archive path and skips cloudpickled metadata.
            model.set_parameters(BytesIO(payload), device="cpu", exact_match=True)
        except (OSError, RuntimeError, TypeError, UnpicklingError, ValueError) as error:
            raise ValueError("无法加载模型权重。") from error
        _probe_compatible(model, manifest)
        episodes = [_evaluate_episode(model, env, seed) for seed in EVAL_SEEDS]
    report = {
        "format_version": FORMAT_VERSION,
        "run_dir": str(run_dir),
        "profile": profile,
        "model_sha256": manifest["model_sha256"],
        "probe_verified": True,
        "episodes": episodes,
    }
    path = run_dir / "evaluation.json"
    write_json(path, report)
    return {**report, "evaluation": str(path)}
