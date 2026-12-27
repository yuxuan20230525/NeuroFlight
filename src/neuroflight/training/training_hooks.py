"""Trusted local extensions. Never import project code into a server or preview process."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def snapshot(name: str, files: dict[str, str]) -> dict:
    if (not isinstance(name, str) or not name.strip() or len(name) > 160 or not isinstance(files, dict)
            or not 1 <= len(files) <= 32 or "hook.py" not in files):
        raise ValueError("训练扩展需要 hook.py 和有效的名称。")
    for filename, text in files.items():
        if not isinstance(filename, str) or not re.fullmatch(r"[\w]{1,100}\.py", filename) or not isinstance(text, str):
            raise ValueError("训练扩展仅支持同目录的 Python 文件。")
    payload = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if len(payload) > 256 * 1024:
        raise ValueError("训练扩展代码超过 256 KiB。")
    return {"version": "transition-v1", "name": name, "files": dict(files), "sha256": sha256(payload).hexdigest()}


def validate_snapshot(saved):
    if not isinstance(saved, dict) or snapshot(saved.get("name"), saved.get("files")) != saved:
        raise ValueError("训练扩展的源码或 SHA-256 与冻结记录不一致。")


def preflight(config):
    """Run one real DIRECT step on the exact frozen sources in a fresh, bounded process."""
    if "custom_hook" not in config:
        return
    validate_snapshot(config["custom_hook"])
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    try:
        with TemporaryDirectory() as cwd:
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-m", "neuroflight.training.training_hooks"],
                cwd=cwd, env=env, input=json.dumps(config).encode(), stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, timeout=15, check=False,
            )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("训练扩展的独立仿真预检超时。") from exc
    if result.returncode:
        raise ValueError("训练扩展预检失败。" + result.stderr[-700:].decode(errors="replace").strip())


def load_hook(saved, directory):
    from importlib.util import spec_from_file_location, module_from_spec

    validate_snapshot(saved)
    for file, text in saved["files"].items():
        (Path(directory) / file).write_text(text, encoding="utf-8")
    spec = spec_from_file_location("_neuroflight_hook", Path(directory) / "hook.py")
    module = module_from_spec(spec)
    # This function runs only in a dedicated preflight or single-experiment worker.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    reward, metrics = getattr(module, "reward", None), getattr(module, "metrics", None)
    if (not callable(reward) and not callable(metrics)) or any(
        value is not None and not callable(value) for value in (reward, metrics)
    ):
        raise ValueError("hook.py 必须提供 reward(step) 或 metrics(step)。")
    return reward, metrics


def wrap(env, config):
    if "custom_hook" not in config:
        return env

    from copy import deepcopy
    import gymnasium as gym
    import numpy as np
    from neuroflight.envs.transition import Transition, finite_score

    class HookEnv(gym.Wrapper):
        def __init__(self, base):
            super().__init__(base)
            self.temp = TemporaryDirectory(prefix="nf-hook-")
            sys.path.insert(0, self.temp.name)
            try:
                self.reward_fn, self.metrics_fn = load_hook(config["custom_hook"], self.temp.name)
            except BaseException:
                self.close()
                raise

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            self.obs = obs.copy()
            self.base_return = 0.
            self.metric_sums = {}
            self.count = 0
            return obs, info

        def step(self, action):
            obs, base, terminated, truncated, info = self.env.step(action)
            transition = Transition(self.obs, np.array(action, copy=True), obs.copy(), float(base),
                                    terminated, truncated, deepcopy(info))
            self.obs = obs.copy()
            self.base_return += base
            reward = base
            if self.reward_fn is not None:
                reward = finite_score(self.reward_fn(deepcopy(transition)), "自定义奖励")
                if abs(reward) > np.finfo(np.float32).max:
                    raise ValueError("自定义奖励超出 float32 范围。")
                if "reward_components" in info:
                    info["reward_components"] = {**info["reward_components"], "custom_delta": reward - base}
            if self.metrics_fn is not None:
                metrics = self.metrics_fn(transition)
                if (not isinstance(metrics, dict) or len(metrics) > 32 or any(
                        not isinstance(k, str) or not 1 <= len(k.strip()) <= 64 for k in metrics)
                        or self.count and metrics.keys() != self.metric_sums.keys()):
                    raise ValueError("metrics 必须返回至多 32 个名称固定的数值指标。")
                for key, value in metrics.items():
                    self.metric_sums[key] = finite_score(self.metric_sums.get(key, 0.) + finite_score(value, key), key)
            self.count += 1
            if terminated or truncated:
                info["episode_metrics"] = {
                    **info.get("episode_metrics", {}), "builtin_return": float(self.base_return),
                    "custom_metrics": {k: v/self.count for k, v in self.metric_sums.items()},
                }
            return obs, reward, terminated, truncated, info

        def close(self):
            if self.temp.name in sys.path:
                sys.path.remove(self.temp.name)
            self.temp.cleanup()
            self.env.close()

    return HookEnv(env)


if __name__ == "__main__":
    import numpy as np
    from .managed_config import resolve_frozen_configuration
    from .reference_ablation_env import make_position_yaw_environment
    from neuroflight.envs.goal import GoalConditionedEnv

    cfg = json.load(sys.stdin)
    resolved = resolve_frozen_configuration(cfg)
    physics = (make_position_yaw_environment(configuration=resolved, task=cfg["goal_task_v2"], config=cfg)
               if "goal_task_v2" in cfg else GoalConditionedEnv(configuration=resolved, task=cfg["goal_task"]))
    with wrap(physics, cfg) as probe:
        probe.reset(seed=cfg["seed"])
        probe.step(np.zeros(4, dtype=np.float32))
