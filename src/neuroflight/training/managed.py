"""在一个无界面仿真实例中执行正式 PPO 或 SAC 训练。"""

from contextlib import closing, contextmanager
from math import isfinite, sqrt
from pathlib import Path
from resource import RUSAGE_SELF, getrusage

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from neuroflight.envs.hover import HOVER_TARGET_M, HoverEnv

from .checkpoints import (
    config_sha256, publish_checkpoint, restore_fork_weights, restore_latest, restore_latest_actor, restore_pending_baseline,
    restore_pending_fork, restore_pending_retarget, verify_fork_checkpoint,
)
from .managed_config import (
    CONFIG_VERSION, LEGACY_CONFIG_VERSION, SAC_POLICY_WARMUP, STABLE_ARRIVAL_PPO_RECIPE, effective_episode_steps,
    effective_target_position, freeze_config, freeze_goal_transfer_config, freeze_retarget_config, resolve_frozen_configuration,
    fork_weights_compatible, training_seeds,
)
from .review_selection import summarize_modes
from .reward_logging import RewardReview, annotate_review_row, publish_reward_rows, record_reward_logging


SAC_CHUNK = 128
REWARD_FLUSH_INTERVAL = 4096


@contextmanager
def _training_threads(count: int):
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class _EpisodeMonitor(Monitor):
    def __init__(self, env):
        super().__init__(env, info_keywords=("end_reason",))
        self.completed = []
        self.position_error_squares = 0.0
        self.opened = []
        self.current_episode = None
        self.reward_trace = []
        self.review_rewards = False

    def reset(self, **kwargs):
        self.position_error_squares = 0.0
        observation, info = super().reset(**kwargs)
        self.current_episode = info.get("episode_sample")
        if self.current_episode is not None:
            self.opened.append(self.current_episode)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        self.position_error_squares += info["position_error_m"] ** 2
        components = info.get("reward_components")
        if components is not None:
            trace = {
                "episode_index": self.current_episode["episode_index"],
                "step": self.current_episode["start_step"] + info["decision_step"],
                "decision_step": info["decision_step"], "reward": reward, "components": components,
            }
            if "reward_costs" in info:
                trace.update(
                    costs=info["reward_costs"],
                    in_target_position_range=info["in_target_position_range"],
                    all_stability_conditions_met=info["all_stability_conditions_met"],
                )
            if self.review_rewards:
                annotate_review_row(trace, info)
            self.reward_trace.append(trace)
        if terminated or truncated:
            episode = info["episode"]
            self.completed.append({
                "step": self.total_steps,
                "return": self.episode_returns[-1],
                "length": episode["l"],
                "end_reason": episode["end_reason"],
                "position_rmse_m": sqrt(self.position_error_squares / episode["l"]),
                **info.get("episode_metrics", {}),
            })
            self.episode_returns.clear()
            self.episode_lengths.clear()
            self.episode_times.clear()
        return observation, reward, terminated, truncated, info


def _flush_rewards(run_dir: Path, attempt_id: int, monitor: _EpisodeMonitor) -> None:
    publish_reward_rows(run_dir / "reward-trace", attempt_id, monitor.reward_trace)


class _PolicyWarmupSAC(SAC):
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # Keep the normal optimization boundary, but collect fresh replay with the actor.
        return super()._sample_action(0, action_noise, n_envs)


def _model(config: dict, environment, policy_seed: int, *, inference: bool = False):
    recipe = config.get("ppo_training_recipe")
    if recipe is not None and (recipe != STABLE_ARRIVAL_PPO_RECIPE or config["algo"] != "ppo"):
        raise ValueError("PPO 训练方案无效。")
    recipe_options = {}
    if config["algo"] == "ppo":
        algo = PPO
        if recipe is not None and not inference:
            from .stable_reward_split_credit import UNDISCOUNTED_SPLIT_BONUS_CREDIT, SplitBonusMonitor, SplitBonusPPO

            if (not isinstance(environment, DummyVecEnv) or environment.num_envs != 1
                    or not isinstance(environment.envs[0], SplitBonusMonitor)
                    or environment.envs[0].specification != UNDISCOUNTED_SPLIT_BONUS_CREDIT):
                raise ValueError("稳定到达 PPO 需要启用终局单独估值和状态反馈的 DIRECT 环境。")
            algo = SplitBonusPPO
            recipe_options = {"split_credit": UNDISCOUNTED_SPLIT_BONUS_CREDIT}
    else:
        algo = _PolicyWarmupSAC if config.get("sac_warmup_action_source") == SAC_POLICY_WARMUP else SAC
    policy = config["policy"]
    kwargs = {"net_arch": config["net_arch"]}
    task = config.get("goal_task_v2", {})
    if "precision" in task:
        from .precision_policy import PrecisionPolicy
        policy = PrecisionPolicy
        if "unified" in task:
            from .unified_policy import UnifiedPolicy
            policy = UnifiedPolicy
        if config.get("reference_observation_version") is not None:
            from .reference_ablation_env import ReferenceAblationPolicy
            policy = ReferenceAblationPolicy
        trim = config["resolved_physics"]["trim_thrust_n"]
        rotors = config["vehicle"]["rotors"]
        ratios = [sqrt(t / r["thrust_coefficient"]) / r["max_speed_rad_s"]
                  for t, r in zip(trim, rotors, strict=True)]
        kwargs.update(trim_ratios=ratios, criteria=task["success"], noise=task["precision"]["noise"])
        if motion := task.get("trajectory", {}).get("motion"):
            kwargs["motion"] = motion
    model = algo(
        policy, environment, device="cpu", seed=policy_seed,
        policy_kwargs=kwargs, **config["hyperparameters"], **recipe_options,
    )
    if recipe is not None and inference:
        model._stable_arrival_inference_recipe = recipe
    return model


def _metrics(model) -> dict:
    return {
        name: float(value)
        for name, value in model.logger.name_to_value.items()
        if name.startswith("train/") and isinstance(value, (int, float, np.number)) and isfinite(value)
    }


def _peak_rss_bytes() -> int:
    return getrusage(RUSAGE_SELF).ru_maxrss * 1024


def _source_warning(action, origin, pending, invalid_source):
    if invalid_source or origin["source_step"] < pending["estimated_step"]:
        reason = invalid_source[0] if invalid_source else "预计使用的来源检查点未通过校验。"
        return f"{reason}{action}已回退到第 {origin['source_step']} 步的有效检查点 {origin['source_checkpoint']}。"
    if origin["source_checkpoint"] != pending["estimated_checkpoint"]:
        return f"{action}实际使用第 {origin['source_step']} 步的检查点 {origin['source_checkpoint']}。"
    return None


def _continuation_baseline(run_dir, config, model, attempt_id, continuation, emit):
    source_id = continuation["source_run_id"]
    additional_steps = continuation["additional_steps"]

    def config_for_step(source_step):
        target_steps = source_step + additional_steps
        if not 1 <= target_steps <= 0xFFFFFFFF:
            raise ValueError("续训累计目标步数超出允许范围。")
        upgraded = {**config, "steps": target_steps}
        if config["format_version"] == LEGACY_CONFIG_VERSION:
            upgraded.update(format_version=CONFIG_VERSION, target_position_m=list(effective_target_position(config)))
        resolve_frozen_configuration(upgraded)
        return upgraded

    def invalid_baseline(path, message):
        emit({"type": "invalid_checkpoint", "path": path, "message": message})

    recovered = restore_pending_baseline(run_dir, source_id, additional_steps, model, config_for_step, invalid_baseline)
    invalid_source = []
    if recovered is None:
        source = restore_latest(continuation["source_dir"], config, model,
                                lambda _path, message: invalid_source.append(message))
        child_config = config_for_step(source["step"])
        origin = {"source_run_id": source_id, "source_checkpoint": source["path"],
                  "source_step": source["step"], "additional_steps": additional_steps}
        checkpoint = publish_checkpoint(run_dir, child_config, model, attempt_id, source["episode_count"],
                                        continuation=origin)
    else:
        child_config, checkpoint, origin = recovered
    emit({"type": "continuation_ready", "config": child_config, "checkpoint": checkpoint,
          "origin": origin, "warning": _source_warning("续训", origin, continuation, invalid_source)})
    return child_config, checkpoint


def _retarget_baseline(run_dir, config, model, new_model, attempt_id, retarget, emit):
    source_config = retarget["source_config"]
    transfer = "goal_task" in config
    if transfer:
        expected_config = freeze_goal_transfer_config(
            source_config, steps=config["steps"], goal_task=config["goal_task"], seed=config["seed"],
        )
    else:
        expected_config = freeze_retarget_config(
            source_config, steps=config["steps"], target_position_m=config["target_position_m"],
        )
    if config != expected_config:
        raise ValueError("新目标训练的冻结配置与来源实验不一致。")
    expected_origin = {"source_run_id": retarget["source_run_id"],
                       "source_target_position_m": list(effective_target_position(source_config)),
                       "target_position_m": config.get("target_position_m")}

    invalid_child_baseline = False

    def invalid_baseline(path, message):
        nonlocal invalid_child_baseline
        invalid_child_baseline = True
        emit({"type": "invalid_checkpoint", "path": path, "message": message})

    recovered = restore_pending_retarget(run_dir, config, model, expected_origin, invalid_baseline)
    invalid_source = []
    if recovered is None:
        if invalid_child_baseline:
            # A failed state restore can have replaced some parameters before discovering corruption.
            model = new_model()
        source = restore_latest_actor(
            retarget["source_dir"], source_config, model, lambda _path, message: invalid_source.append(message),
            reverse_position_error=transfer,
        )
        origin = {**expected_origin, "source_checkpoint": source["path"], "source_step": source["step"]}
        checkpoint = publish_checkpoint(run_dir, config, model, attempt_id, 0, retarget=origin)
    else:
        checkpoint, origin = recovered
    emit({"type": "retarget_ready", "config": config, "checkpoint": checkpoint, "origin": origin,
          "warning": _source_warning("新目标训练", origin, retarget, invalid_source)})
    return model, checkpoint


def _fork_baseline(run_dir, config, model, new_model, attempt_id, fork, emit):
    source_path = fork["source_dir"]
    source_config = fork["source_config"]
    source_id = fork["source_checkpoint_id"]
    source = verify_fork_checkpoint(source_path, source_config, source_id)
    if source["model_sha256"] != fork["source_model_sha256"]:
        raise ValueError("派生实验的来源检查点已变更。")
    origin = {
        "source_run_id": fork["source_run_id"], "source_checkpoint_id": source_id,
        "source_step": source["step"], "source_model_sha256": source["model_sha256"],
        "source_configuration_sha256": source["configuration_sha256"],
        "weight_initialization": fork["weight_initialization"],
        "inherit_curriculum_stage": fork["inherit_curriculum_stage"],
    }
    if "reference_initialization" in fork.get("changes", {}):
        from . import reference_warmstart
        version = fork["changes"]["reference_initialization"]
        reference_warmstart.validate(source_config, config, version, origin["weight_initialization"])
        origin["reference_initialization"] = version
    invalid = []

    def warn(path, message):
        invalid.append(path)
        emit({"type": "invalid_checkpoint", "path": path, "message": message})

    checkpoint = restore_pending_fork(run_dir, config, model, origin, warn)
    if checkpoint is None:
        if invalid:
            model = new_model()
        if origin["weight_initialization"] == "weights":
            if not fork_weights_compatible(source_config, config):
                raise ValueError("来源观测、动作或网络与新实验不兼容。")
            restore_fork_weights(source_path, source_config, source_id, model, model_sha256=source["model_sha256"],
                                 target_config=config)
            if "reference_initialization" in origin:
                reference_warmstart.initialize(model.policy, config)
        elif origin["weight_initialization"] != "fresh":
            raise ValueError("派生实验的权重初始化方式无效。")
        checkpoint = publish_checkpoint(run_dir, config, model, attempt_id, 0, fork=origin)
    emit({"type": "fork_ready", "config": config, "checkpoint": checkpoint, "origin": origin, "warning": None})
    return model, checkpoint


def train_managed(
    run_dir: Path, config: dict, *, attempt_id: int, resume: bool, emit, stop_requested,
    continuation: dict | None = None, retarget: dict | None = None, fork: dict | None = None,
    reward_logging: str | None = None,
) -> dict:
    """在优化边界处理存档与暂停请求，发送不依赖图形界面的训练事件。"""
    if type(attempt_id) is not int or attempt_id < 1:
        raise ValueError("恢复段编号必须是正整数。")
    if sum(value is not None for value in (continuation, retarget, fork)) > 1:
        raise ValueError("同一实验只能选择一种来源加载方式。")
    if reward_logging not in (None, "review", "full"):
        raise ValueError("NEUROFLIGHT_REWARD_LOGGING 必须为 review 或 full。")
    resolved = resolve_frozen_configuration(config)
    target_position = effective_target_position(config)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    goal_task_v2 = config.get("goal_task_v2")
    seeds = training_seeds(config["seed"], 1 if goal_task_v2 is not None else attempt_id)
    policy_seed, environment_seed = seeds["policy_seed"], seeds["environment_seed"]
    checkpoint = None
    completed_episodes = 0
    step = 0
    updates = 0
    hyperparameters = config["hyperparameters"]
    if config["algo"] == "ppo":
        chunk = hyperparameters["n_steps"]
    else:
        train_freq = hyperparameters["train_freq"]
        chunk = max(1, SAC_CHUNK // train_freq) * train_freq

    goal_task = config.get("goal_task")
    stable_arrival = config.get("ppo_training_recipe") == STABLE_ARRIVAL_PPO_RECIPE

    def make_env():
        from .training_hooks import wrap
        if goal_task_v2 is not None:
            from .reference_ablation_env import make_position_yaw_environment

            physics = make_position_yaw_environment(configuration=resolved, task=goal_task_v2, config=config)
            if stable_arrival:
                from .stable_reward_split_credit import UNDISCOUNTED_SPLIT_BONUS_CREDIT, SplitBonusMonitor
                from .stable_reward_taper_monitor import StateFeedbackMonitor

                try:
                    return SplitBonusMonitor(StateFeedbackMonitor(physics), UNDISCOUNTED_SPLIT_BONUS_CREDIT)
                except Exception:
                    physics.close()
                    raise
            return _EpisodeMonitor(wrap(physics, config))
        if goal_task is not None:
            from neuroflight.envs.goal import GoalConditionedEnv

            return _EpisodeMonitor(wrap(GoalConditionedEnv(configuration=resolved, task=goal_task), config))
        return _EpisodeMonitor(HoverEnv(
            configuration=resolved, target_position_m=None if target_position == HOVER_TARGET_M else target_position,
            max_episode_steps=effective_episode_steps(config),
        ))

    with _training_threads(config["cpu_threads"]), closing(DummyVecEnv([make_env])) as env:
        learner = env.envs[0]
        monitor = learner.env if stable_arrival else learner

        def curriculum_progress():
            if goal_task_v2 is not None:
                state = env.env_method("curriculum_state")[0]
                progress = {
                    "curriculum_state": {key: state[key] for key in ("stage", "speed_stage", "yaw_stage")},
                    "current_episode": monitor.current_episode,
                }
                if course := goal_task_v2.get("curriculum"):
                    results = state["course_results"]
                    progress["curriculum_progress"] = {
                        **({"yaw_limit_deg": state["yaw_limit_deg"]} if "yaw_limit_deg" in state else {}),
                        "stage": state["course_stage"], "max_stage": course["max_stage"],
                        "window_episodes": course["window_episodes"],
                        "success_threshold": course["success_threshold"],
                        "success_count": sum(results), "sample_count": len(results),
                    }
                    if "mixed" in state:
                        from neuroflight.envs.unified_course import summary
                        progress["curriculum_progress"].update(
                            speed_level=state["mixed"]["speed_level"],
                            **summary(goal_task_v2["unified"], state["course_stage"], results,
                                      state["mixed"]["task_window"], state["mode_window"]))
                    elif "mode_window" in state:
                        progress["curriculum_progress"]["heading_modes"] = summarize_modes(
                            [{"yaw_mode": mode, "task_success": ok}
                             for mode, ok in zip(state["mode_window"], results, strict=True)],
                            goal_task_v2["trajectory"]["motion"],
                        )
                return progress
            return {"curriculum_state": env.env_method("curriculum_state")[0]} if goal_task is not None else {}

        def new_model():
            model = _model(config, env, policy_seed)
            if goal_task_v2 is not None:
                env.env_method("seed_sampler", environment_seed)
                # SB3's initial vec reset otherwise supplies the policy seed to the v2 sampler.
                env._reset_seeds()
            return model

        model = new_model()
        if continuation is not None:
            config, checkpoint = _continuation_baseline(run_dir, config, model, attempt_id, continuation, emit)
            completed_episodes, step, updates = (checkpoint[key] for key in ("episode_count", "step", "updates"))
        elif retarget is not None:
            model, checkpoint = _retarget_baseline(run_dir, config, model, new_model, attempt_id, retarget, emit)
        elif fork is not None:
            model, checkpoint = _fork_baseline(run_dir, config, model, new_model, attempt_id, fork, emit)
        elif resume:
            invalid_paths = []

            def invalid(path, message):
                invalid_paths.append(path)
                emit({"type": "invalid_checkpoint", "path": path, "message": message})

            checkpoint = restore_latest(run_dir, config, model, invalid)
            completed_episodes = checkpoint["episode_count"]
            step = checkpoint["step"]
            updates = checkpoint["updates"]
            emit({"type": "restored", **checkpoint, "environment_seed": environment_seed, "policy_seed": policy_seed})
            if invalid_paths:
                emit({
                    "type": "warning", "step": step, "path": checkpoint["path"],
                    "message": f"已回退到第 {step} 步的有效检查点 {checkpoint['path']}。",
                })

        elif goal_task is not None or goal_task_v2 is not None:
            if config.get("actor_initialization", "fresh") != "fresh":
                raise ValueError("策略迁移实验缺少已确认的来源。")
            if origin := config.get("reference_transfer"):
                from .artifacts import read_local
                from .reference_initial import FILE, LIMIT_BYTES, restore_actor
                restore_actor(model.policy, read_local(run_dir / FILE, LIMIT_BYTES), origin["actor_sha256"])
            elif origin := config.get("unified_transfer"):
                from .artifacts import read_local
                from .unified_initial import FILE, restore_actor
                restore_actor(model.policy, read_local(run_dir / FILE, 131072), origin["actor_sha256"])
            checkpoint = publish_checkpoint(run_dir, config, model, attempt_id, completed_episodes)
            emit({"type": "checkpoint", **checkpoint})

        if goal_task_v2 is None:
            env.seed(environment_seed)
        attempt_start = step
        reward_flush_step = step
        interval = config["checkpoint_interval"]
        target = config["steps"]
        review = None
        if goal_task_v2 is not None and reward_logging is not None:
            reward_root = record_reward_logging(run_dir, attempt_id, reward_logging, step, config_sha256(config),
                                                unified="unified" in goal_task_v2)
            if reward_logging == "review":
                review = RewardReview(reward_root, attempt_id)
                monitor.review_rewards = True
        emit({
            "type": "progress", "step": step, "updates": updates,
            "episode_return": None, "episode_count": completed_episodes, "episodes": [], "metrics": {},
            "position_rmse_m": None,
            "peak_rss_bytes": _peak_rss_bytes(), **seeds, **curriculum_progress(),
        })
        stopping = stop_requested()
        while step < target and not stopping:
            next_checkpoint = (step // interval + 1) * interval
            budget = min(chunk, target - step, next_checkpoint - step)
            model.learn(total_timesteps=budget, reset_num_timesteps=False)
            step += budget
            if model.num_timesteps != step or monitor.total_steps != step - attempt_start:
                raise RuntimeError("实际采样步数与训练预算不一致。")
            updates = model._n_updates
            for sample in monitor.opened:
                emit({"type": "episode_open", "sample": sample})
            monitor.opened.clear()
            episodes = [{**episode, "step": attempt_start + episode["step"]} for episode in monitor.completed]
            monitor.completed.clear()
            completed_episodes += len(episodes)
            emit({
                "type": "progress", "step": step, "updates": updates, "episode_count": completed_episodes,
                "episode_return": episodes[-1]["return"] if episodes else None, "episodes": episodes,
                "position_rmse_m": episodes[-1]["position_rmse_m"] if episodes else None,
                "metrics": _metrics(model), "peak_rss_bytes": _peak_rss_bytes(), **curriculum_progress(),
            })
            stopping = stop_requested()
            checkpoint_due = step == next_checkpoint or step == target or stopping
            if review is not None:
                review.consume(monitor.reward_trace)
                if checkpoint_due or step - reward_flush_step >= REWARD_FLUSH_INTERVAL:
                    review.flush(finished=step == target or stopping)
                    reward_flush_step = step
            elif len(monitor.reward_trace) >= REWARD_FLUSH_INTERVAL or checkpoint_due:
                _flush_rewards(run_dir, attempt_id, monitor)
            if checkpoint_due:
                checkpoint = publish_checkpoint(run_dir, config, model, attempt_id, completed_episodes)
                emit({"type": "checkpoint", **checkpoint})
        if checkpoint is None:
            checkpoint = publish_checkpoint(run_dir, config, model, attempt_id, completed_episodes)
            emit({"type": "checkpoint", **checkpoint})
    return {"step": step, "target_steps": target, "updates": updates,
            "checkpoint": checkpoint, "peak_rss_bytes": _peak_rss_bytes()}
