"""Compare reference observations on the same PyBullet DIRECT PPO task."""

from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
from math import isfinite, sqrt
import os
from pathlib import Path
import sqlite3

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from neuroflight.training.artifacts import training_data_directory, write_json
from neuroflight.training.checkpoints import config_sha256, verify_fork_checkpoint
from neuroflight.training.managed_config import resolve_frozen_configuration, training_seeds
from neuroflight.training.precision_review import load_review_model
from neuroflight.training.reference_ablation_env import (
    ABLATION_DIMENSIONS, DEFAULT_LOOKAHEAD_S, ReferenceAblationEnv, ReferenceAblationPolicy,
)
from neuroflight.training.reference_ablation_eval import (
    compare_reference_policies, evaluate_reference_policy, render_reference_report,
)
from neuroflight.training.slots import TrainingBusy, training_slot

RUN_ID = "20261221T102512Z-ppo-2df9792a92"
CHECKPOINT_ID = "00000002-000055021568"
MODEL_HASH = "238cbab536bca019a27e24731584e760dfa4754b67727b33f4c3ac4d05ebb07a"
CONFIG_HASH = "7ee54e8f6b0d0e8b72dd1b450dd18cde291ea415746715f91eb7417b802dad4a"
SOURCE_TARGET = 256_000_000
TRAIN_STEPS = 524_288
TRAIN_SEEDS = (42, 419)
EVAL_SEEDS = list(range(9102401, 9102451))
TRIAL_STEPS = 65_536
TRIAL_EVAL_SEEDS = list(range(9102401, 9102421))
OUTPUT = Path("trajectory-validation/reference-ablation-20261222")
INPUTS = {
    23: "现行观测",
    26: "增加三轴参考加速度",
    27: "再增加参考航向角加速度",
    30: "再增加 0.30 秒后的参考位置相对于当前参考点的三轴位移",
}


class FixedTierEnv(ReferenceAblationEnv):
    def _unified_stage_at_reset(self):
        # All training seeds see C1 even when a learner would qualify for C2.
        return self._curriculum_stage


def source_ready(data_dir, paused_trial):
    uri = (data_dir / "experiments.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute(
            """SELECT r.status, r.step, m.deleted_at
               FROM runs r LEFT JOIN run_metadata m ON r.id = m.run_id WHERE r.id = ?""",
            (RUN_ID,),
        ).fetchone()
    if row is None or row[2] is not None:
        return False
    if paused_trial:
        return row[0] == "paused" and 0 < row[1] < SOURCE_TARGET
    return row == ("completed", SOURCE_TARGET, None)


def load_source(data_dir):
    run = data_dir / "experiments" / RUN_ID
    config = json.loads((run / "configuration.json").read_text())
    if config_sha256(config) != CONFIG_HASH:
        raise ValueError("来源实验配置哈希不一致。")
    if config["steps"] != SOURCE_TARGET or config["env_count"] != 1 or config["algo"] != "ppo":
        raise ValueError("来源实验必须与登记的单环境 PPO 方案一致。")
    saved = verify_fork_checkpoint(run, config, CHECKPOINT_ID)
    if saved["model_sha256"] != MODEL_HASH:
        raise ValueError("来源模型哈希不一致。")
    resolved = resolve_frozen_configuration(config)
    model, _, _ = load_review_model(run, config, resolved, TRAIN_SEEDS[0], CHECKPOINT_ID)
    return config, resolved, model, saved["step"]


def make_env(config, resolved, dimensions, *, training):
    task = dict(config["goal_task_v2"])
    task["curriculum"] = {**task["curriculum"], "initial_stage": "C", "max_stage": "C"}
    env_class = FixedTierEnv if training else ReferenceAblationEnv
    return env_class(configuration=resolved, task=task, dimensions=dimensions)


def new_model(config, env, seed):
    task = config["goal_task_v2"]
    ratios = []
    for thrust, rotor in zip(config["resolved_physics"]["trim_thrust_n"], config["vehicle"]["rotors"], strict=True):
        ratios.append(sqrt(thrust / rotor["thrust_coefficient"]) / rotor["max_speed_rad_s"])
    return PPO(
        ReferenceAblationPolicy, env, device="cpu", seed=seed, verbose=0,
        policy_kwargs=dict(net_arch=config["net_arch"], trim_ratios=ratios,
                           criteria=task["success"], noise=task["precision"]["noise"],
                           motion=task["trajectory"]["motion"]),
        **config["hyperparameters"],
    )


def transfer_state(policy, source_policy):
    target = policy.state_dict()
    source = source_policy.state_dict()
    if target.keys() != source.keys():
        raise ValueError("来源与新策略的权重键不一致。")
    extensible = {"mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"}
    for name, destination in target.items():
        original = source[name]
        if not torch.isfinite(original).all() or original.dtype != destination.dtype:
            raise ValueError(f"张量无效 {name}")
        if destination.shape == original.shape:
            target[name] = original.detach().clone()
        elif (name in extensible and original.ndim == 2 and original.shape[-1] == 23
              and destination.shape[:-1] == original.shape[:-1]):
            target[name] = torch.nn.functional.pad(original, (0, destination.shape[-1] - 23))
        else:
            raise ValueError(f"张量形状不兼容 {name}")
    policy.load_state_dict(target, strict=True)


def equivalent_start(model, source, observations):
    with torch.inference_mode():
        target_obs = torch.from_numpy(np.asarray(observations, dtype=np.float32))
        base_obs = target_obs[:, :23].contiguous()
        # Check the same real states in both policies, with the newly sampled
        # planned-reference fields present in the expanded observation.
        actual = model.policy.get_distribution(target_obs)
        expected = source.policy.get_distribution(base_obs)
        values = model.policy.predict_values(target_obs)
        source_values = source.policy.predict_values(base_obs)
        differences = {
            "action_mean": (actual.mode() - expected.mode()).abs().max().item(),
            "value": (values - source_values).abs().max().item(),
            "exploration_std": (
                actual.distribution.stddev - expected.distribution.stddev
            ).abs().max().item(),
        }
        torch.testing.assert_close(actual.mode(), expected.mode(), atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(values, source_values, atol=2e-5, rtol=1e-6)
        torch.testing.assert_close(actual.distribution.stddev, expected.distribution.stddev, atol=1e-7, rtol=1e-6)
    return differences


def probe_inputs(config, resolved, dimensions, source):
    from neuroflight.envs.unified_course import MODES

    rows = []
    with closing(make_env(config, resolved, dimensions, training=False)) as env:
        for level in (0, 1):
            for index, mode in enumerate(MODES):
                observation, _ = env.reset(seed=9102300 + index, evaluation_yaw_deg=180.,
                                           mission=("race", mode, level))
                for _ in range(400):
                    action, _ = source.predict(observation[:23], deterministic=True)
                    observation, _, terminated, truncated, _ = env.step(action)
                    rows.append(observation)
                    if terminated or truncated:
                        break
    return np.asarray(rows)


def preflight(config, resolved, source, step, out):
    rows = {}
    for dimensions in ABLATION_DIMENSIONS:
        with closing(DummyVecEnv([lambda: make_env(config, resolved, dimensions, training=True)])) as env:
            model = new_model(config, env, TRAIN_SEEDS[0])
            transfer_state(model.policy, source.policy)
            observations = probe_inputs(config, resolved, dimensions, source)
            rows[str(dimensions)] = {
                "probes": len(observations),
                "max_extra_abs": np.max(np.abs(observations), axis=0)[23:].tolist(),
                "max_initial_abs_difference": equivalent_start(model, source, observations),
            }
    write_json(out / "preflight.json", {"source_step": step, "source_model_sha256": MODEL_HASH, "arms": rows})
    print(json.dumps(rows, ensure_ascii=False), flush=True)


def protocol(config, step, paused_trial):
    return {
        "source_run": RUN_ID, "source_checkpoint": CHECKPOINT_ID, "source_step": step,
        "configuration_sha256": CONFIG_HASH, "source_model_sha256": MODEL_HASH,
        "simulation": "PyBullet DIRECT", "compensation": False, "training_speed_tier": "C1",
        "training_steps_per_arm": TRIAL_STEPS if paused_trial else TRAIN_STEPS,
        "training_seeds": [TRAIN_SEEDS[0]] if paused_trial else list(TRAIN_SEEDS),
        "evaluation_seeds": TRIAL_EVAL_SEEDS if paused_trial else EVAL_SEEDS,
        "evaluation_speed_tiers": ["C1", "C2"],
        "evaluation_exploration": False, "observation_variants": {str(k): v for k, v in INPUTS.items()},
        "lookahead_s": DEFAULT_LOOKAHEAD_S, "network": config["net_arch"],
        "hyperparameters": config["hyperparameters"],
        "initialization": "Same validated source weights, zero added columns, fresh optimizer in each arm",
        "runtime_versions": config["runtime_versions"],
    }


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def train_or_load(output, model, env, seed, plan_hash, steps):
    checkpoint = output / "model.zip"
    recording = output / "training.json"
    if recording.exists():
        record = json.loads(recording.read_text())
        if record["protocol_sha256"] != plan_hash or record["model_sha256"] != file_digest(checkpoint):
            raise ValueError("对照模型与保存时的实验协议或文件哈希不一致。")
        return PPO.load(checkpoint, device="cpu"), record
    if steps % model.n_steps:
        raise ValueError("对照步数须为 PPO 采样批次的整数倍。")
    original = {
        key: [p.detach().clone() for p in branch.parameters()]
        for key, branch in (("actor", model.policy.mlp_extractor.policy_net),
                            ("critic", model.policy.mlp_extractor.value_net))
    }
    env.env_method("seed_sampler", seed["environment_seed"])
    env._reset_seeds()
    torch.manual_seed(seed["policy_seed"])
    print(f"Training seed {seed['training_seed']}, {env.observation_space.shape[0]}D", flush=True)
    model.learn(total_timesteps=steps)
    if model.num_timesteps != steps:
        raise RuntimeError("实际对照训练步数与实验协议不一致。")
    deltas = {}
    for key, branch in (("actor", model.policy.mlp_extractor.policy_net),
                        ("critic", model.policy.mlp_extractor.value_net)):
        deltas[key] = sqrt(sum(
            (p - w).detach().square().sum().item() for p, w in zip(branch.parameters(), original[key], strict=True)
        ))
        if not isfinite(deltas[key]) or deltas[key] <= 0.:
            raise RuntimeError(f"{key} 未产生有效更新。")
    temporary = output / "model.pending.zip"
    model.save(temporary)
    temporary.replace(checkpoint)
    record = {
        **seed, "steps": model.num_timesteps, "updates": model._n_updates, "weight_delta_norm": deltas,
        "protocol_sha256": plan_hash, "model_sha256": file_digest(checkpoint),
    }
    write_json(recording, record)
    return model, record


def run_study(config, resolved, source, source_step, out, paused_trial):
    plan = protocol(config, source_step, paused_trial)
    steps = plan["training_steps_per_arm"]
    evaluation_seeds = plan["evaluation_seeds"]
    spec = out / "protocol.json"
    if spec.exists() and json.loads(spec.read_text()) != plan:
        raise ValueError("既有对照目录登记的协议不一致。")
    write_json(spec, plan)
    plan_hash = file_digest(spec)
    sections = ["# 统一 Actor 参考输入对照", "",
                f"共同来源 {source_step:,} 步。每组每个种子新增 {steps:,} 个 C1 训练步。",
                f"C1 和 C2 各运行 {len(evaluation_seeds)} 条固定评估任务。",
                "路线置信区间只反映这批测试路线的配对差异。", ""]
    summary = {}
    for training_seed in plan["training_seeds"]:
        seed = {"training_seed": training_seed, **training_seeds(training_seed, 1)}
        evaluations = {}
        for dimensions in ABLATION_DIMENSIONS:
            directory = out / f"seed-{training_seed}" / f"{dimensions}d"
            directory.mkdir(parents=True, exist_ok=True)
            def training_env():
                return make_env(config, resolved, dimensions, training=True)

            with closing(DummyVecEnv([training_env])) as env:
                model = new_model(config, env, seed["policy_seed"])
                transfer_state(model.policy, source.policy)
                model, record = train_or_load(directory, model, env, seed, plan_hash, steps)
            evaluation_path = directory / "evaluation.json"
            if evaluation_path.exists():
                evaluation = json.loads(evaluation_path.read_text())
                if evaluation["training"] != record or evaluation["seeds"] != evaluation_seeds:
                    raise ValueError("已保存评估的模型来源或种子不一致。")
            else:
                evaluation = evaluate_reference_policy(
                    model, lambda _: make_env(config, resolved, dimensions, training=False), evaluation_seeds,
                )
                evaluation["training"] = record
                write_json(evaluation_path, evaluation)
            evaluations[dimensions] = evaluation
            print(f"Completed seed {training_seed}, {dimensions}D", flush=True)
        comparisons = {
            str(dimensions): {
                "versus_23d": compare_reference_policies(evaluations[23], evaluations[dimensions]),
                "versus_previous": compare_reference_policies(evaluations[previous], evaluations[dimensions]),
            }
            for previous, dimensions in zip(ABLATION_DIMENSIONS[:-1], ABLATION_DIMENSIONS[1:], strict=True)
        }
        summary[str(training_seed)] = comparisons
        rendered = render_reference_report(evaluations, {int(key): pair["versus_23d"] for key, pair in comparisons.items()})
        sections.extend([f"## 训练种子 {training_seed}", "", *rendered.splitlines()[2:], ""])
    write_json(out / "paired-differences.json", summary)
    report_pending = out / "report.pending.md"
    report_pending.write_text("\n".join(sections), encoding="utf-8")
    report_pending.replace(out / "report.md")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("/mnt/neuroflight-data"))
    parser.add_argument("--preflight", action="store_true", help="Inspect observations and initial actions without PPO updates")
    parser.add_argument("--paused-trial", action="store_true",
                        help="Run the short four-arm comparison while the formal run is paused")
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    data_dir = training_data_directory(arguments.data_dir)
    out = data_dir / OUTPUT
    if arguments.paused_trial:
        out /= "short-trial"
    out.mkdir(exist_ok=True, parents=True)
    if arguments.preflight:
        preflight(*load_source(data_dir), out)
        return
    if (out / "report.md").exists():
        return
    if not source_ready(data_dir, arguments.paused_trial):
        print("Waiting for the requested formal PPO state.", flush=True)
        return
    try:
        with training_slot():
            # Check again under the same lock used by CLI and the workstation.
            if source_ready(data_dir, arguments.paused_trial) and not (out / "report.md").exists():
                run_study(*load_source(data_dir), out, arguments.paused_trial)
    except TrainingBusy:
        print("Waiting for the single training slot.", flush=True)


if __name__ == "__main__":
    main()
