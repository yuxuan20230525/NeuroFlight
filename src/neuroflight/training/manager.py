"""Start and control durable training independently of the workbench process."""

from datetime import datetime, timezone
import errno
import os
from pathlib import Path
import resource
from secrets import randbits
import signal
import sqlite3
import subprocess
import sys
from threading import Event, Thread
from time import monotonic, process_time, sleep
import traceback
from uuid import uuid4

from .registry import CREATION_METADATA_FILENAME, Registry, encode
from .slots import training_slot


def experiment_registry(data_dir: Path | None = None) -> Registry:
    from .artifacts import training_data_directory

    return Registry(training_data_directory(data_dir))


def _preset(root, kind, reference):
    if reference is None:
        return None, None
    from neuroflight.configuration import load_revision

    revision = load_revision(root, kind, reference["id"], reference["revision"])
    return revision.pop("config"), revision


def _spawn(registry, run_id, attempt, config, slot):
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(config["cpu_threads"])
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    try:
        with (registry.run_path(run_id) / f"worker-{attempt}.log").open("ab", buffering=0) as log:
            child = subprocess.Popen(
                [sys.executable, "-m", "neuroflight.training.manager", str(registry.root),
                 run_id, str(attempt), str(slot)], env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=log, start_new_session=True, pass_fds=(slot,),
            )
    except OSError as error:
        registry.finish(run_id, attempt, "failed", error="无法启动训练进程。")
        raise RuntimeError("无法启动训练进程。") from error
    Thread(target=child.wait, name="训练进程回收", daemon=True).start()


def prepare_experiment(registry: Registry, *, vehicle=None, scene=None, reference_initialization=None,
                       task_version=None, **options):
    """Pure configuration + optional legacy actor lookup, shared by start and validate."""
    from .task_catalog import validate_version
    from .managed_config import DEFAULT_PPO_EPISODE_STEPS, freeze_config, new_v2_task
    from . import reference_contract

    vehicle, vehicle_revision = _preset(registry.root, "vehicle", vehicle)
    scene, scene_revision = _preset(registry.root, "scene", scene)
    reference_version = options.get("reference_observation_version")
    if reference_initialization not in (None, "fresh", "hover") or (
        reference_initialization == "hover" and reference_version != reference_contract.VERSION
    ):
        raise ValueError("历史悬停迁移仅支持 30 维预判任务。")
    # Older clients selected this contract to request migration from the fixed 19D teacher.
    reference_preview = reference_version == reference_contract.VERSION and reference_initialization != "fresh"
    if reference_version and all(
        options.get(field) is None for field in ("goal_task", "goal_task_v2", "target_position_m", "max_episode_steps")
    ):
        options["goal_task_v2"] = {"unified": {}}
    if options.get("goal_task_v2") is not None:
        options["goal_task_v2"] = new_v2_task(options["goal_task_v2"], algo=options["algo"])
    if options.get("algo") == "ppo" and all(
        options.get(field) is None for field in ("goal_task", "goal_task_v2", "max_episode_steps")
    ):
        options["max_episode_steps"] = DEFAULT_PPO_EPISODE_STEPS
    if reference_preview:
        source_id = reference_contract.SOURCE_RUN
        source = registry.configuration_snapshot(source_id)["configuration"]
        vehicle = source["vehicle"] if vehicle is None else vehicle
        scene = source["scene"] if scene is None else scene
    config = freeze_config(
        **options, vehicle=vehicle, scene=scene, configuration_revisions={
            kind: revision for kind, revision in (("vehicle", vehicle_revision), ("scene", scene_revision))
            if revision is not None
        },
    )
    actor = None
    if reference_preview:
        from .reference_initial import prepare_hover_actor

        config["reference_transfer"], actor = prepare_hover_actor(
            registry.run_path(source_id), source, reference_contract.SOURCE_CHECKPOINT,
            config, model_sha256=reference_contract.SOURCE_MODEL_SHA256,
        )
    validate_version(config, task_version)
    return config, actor


def start_experiment(registry: Registry, *, metadata=None, **options):
    with training_slot() as slot:
        registry.reconcile()
        config, actor = prepare_experiment(registry, **options)
        run_id = _launch(registry, config, slot, metadata=metadata, initial_actor=actor)
    return registry.detail(run_id)


def _launch(registry, config, slot, *, continuation=None, retarget=None, fork=None, metadata=None,
            initial_actor=None):
    from neuroflight.configuration import export_yaml
    from .training_hooks import preflight
    preflight(config)

    if (config.get("goal_task_v2", {}).get("trajectory", {}).get("motion", {}).get("hold_anchor")
            and continuation is None and (not fork or fork["weight_initialization"] != "weights")):
        raise ValueError("悬停保护必须从兼容的精度策略检查点派生。")
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{config['algo']}-{uuid4().hex[:10]}"
    path = registry.run_path(run_id)
    actor_file = None
    origin_key = "reference_transfer" if "reference_transfer" in config else "unified_transfer"
    if initial_actor is not None:
        from hashlib import sha256
        if origin_key == "reference_transfer":
            from .reference_initial import FILE as actor_file, validate_origin
        else:
            from .unified_initial import FILE as actor_file, validate_origin
        origin = validate_origin(config.get(origin_key), config)
        if (any(x is not None for x in (continuation, retarget, fork))
                or len(initial_actor) > 131072 or sha256(initial_actor).hexdigest() != origin["actor_sha256"]):
            raise ValueError("统一 Actor 初始化文件与来源不一致。")
    elif origin_key in config and continuation is None and fork is None:
        raise ValueError("缺少统一 Actor 初始化文件。")
    path.mkdir(parents=True)
    try:
        if initial_actor is not None:
            with (path / actor_file).open("xb") as saved:
                saved.write(initial_actor)
                saved.flush()
                os.fsync(saved.fileno())
        if continuation is None:
            (path / "configuration.json").write_text(encode(config) + "\n", encoding="utf-8")
        for kind in ("vehicle", "scene"):
            (path / f"{kind}.yaml").write_text(export_yaml(kind, config[kind]), encoding="utf-8")
        registry.create(run_id, config, continuation=continuation, retarget=retarget, fork=fork, metadata=metadata,
                        snapshot_metadata=True)
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        for name in ("configuration.json", "vehicle.yaml", "scene.yaml", CREATION_METADATA_FILENAME):
            (path / name).unlink(missing_ok=True)
        if initial_actor is not None:
            (path / actor_file).unlink(missing_ok=True)
        path.rmdir()
        raise
    _spawn(registry, run_id, 1, config, slot)
    return run_id


def _continuation_plan(registry, run_id, additional_steps):
    if type(additional_steps) is not int or not 1 <= additional_steps <= 0xFFFFFFFF:
        raise ValueError("新增步数必须为 1 至 4294967295 之间的整数。")
    config, candidate = registry.continuation_source(run_id)
    if config["algo"] == "ppo":
        rollout = config["hyperparameters"]["n_steps"]
        if additional_steps % rollout:
            raise ValueError(f"PPO 新增步数必须为 {rollout} 的正整数倍。")
    return config, {
        "source_run_id": run_id, "source_checkpoint": candidate["path"], "source_step": candidate["step"],
        "additional_steps": additional_steps, "target_steps": candidate["step"] + additional_steps,
        "estimated": True,
    }


def continue_experiment(registry: Registry, run_id: str, additional_steps: int, *, dry_run: bool = False):
    if dry_run:
        return _continuation_plan(registry, run_id, additional_steps)[1]
    with training_slot() as slot:
        registry.reconcile()
        config, plan = _continuation_plan(registry, run_id, additional_steps)
        child = _launch(registry, config, slot, continuation=plan)
    return registry.detail(child)


def retarget_experiment(registry: Registry, run_id: str, *, steps: int, target_position_m):
    from .managed_config import effective_target_position, freeze_retarget_config

    source_config, candidate = registry.continuation_source(run_id, action="训练新目标")
    if source_config.get("goal_task_v2") is not None:
        raise ValueError("位置—航向任务使用随机目标，请通过 Fork 更改任务配置。")
    config = freeze_retarget_config(source_config, steps=steps, target_position_m=target_position_m)
    retarget = {
        "source_run_id": run_id,
        "source_target_position_m": list(effective_target_position(source_config)),
        "target_position_m": config["target_position_m"],
        "estimated_checkpoint": candidate["path"],
        "estimated_step": candidate["step"],
    }
    with training_slot() as slot:
        registry.reconcile()
        child = _launch(registry, config, slot, retarget=retarget)
    return registry.detail(child)


def transfer_ppo_experiment(registry: Registry, run_id: str, *, steps: int, goal_task: dict, seed: int | None):
    from .managed_config import effective_target_position, freeze_goal_transfer_config

    with training_slot() as slot:
        registry.reconcile()
        source, candidate = registry.continuation_source(run_id, action="迁移控制策略")
        config = freeze_goal_transfer_config(source, steps=steps, goal_task=goal_task, seed=seed)
        lineage = {
            "source_run_id": run_id,
            "source_target_position_m": list(effective_target_position(source)),
            "target_position_m": None,
            "estimated_checkpoint": candidate["path"],
            "estimated_step": candidate["step"],
        }
        child = _launch(registry, config, slot, retarget=lineage)
    return registry.detail(child)


def _fork_curriculum_stage(config: dict, checkpoint: dict) -> str:
    from neuroflight.envs.goal_v2_task import COURSE_STAGES

    task = config.get("goal_task_v2")
    state = checkpoint.get("curriculum_state")
    if task is None or not isinstance(state, dict):
        raise ValueError("所选检查点没有可继承的位置—航向课程阶段。")
    if "curriculum" in task:
        if state.get("course_stage") not in COURSE_STAGES:
            raise ValueError("所选检查点没有可继承的统一课程阶段。")
        return state["course_stage"]
    position_stage = state.get("stage")
    if type(position_stage) is not int or not 1 <= position_stage <= len(COURSE_STAGES):
        raise ValueError("所选检查点没有可继承的位置课程阶段。")
    stage = COURSE_STAGES[position_stage - 1]
    if state.get("yaw_stage") != stage or state.get("speed_stage") != stage:
        raise ValueError("历史检查点的位置、航向和初始速度阶段不一致，请取消继承并从 A 阶段开始。")
    return stage


def fork_experiment(registry: Registry, run_id: str, *, checkpoint_id: str, steps: int,
                    seed: int | None = None, weight_initialization: str | None = None,
                    inherit_curriculum_stage: bool = False, changes: dict | None = None,
                    metadata: dict | None = None, custom_hook: dict | None = None):
    from .checkpoints import verify_fork_checkpoint
    from .managed_config import fork_weights_compatible, freeze_fork_config

    if weight_initialization not in (None, "weights", "fresh") or type(inherit_curriculum_stage) is not bool:
        raise ValueError("Fork 初始化方式无效。")
    changes = {} if changes is None else changes
    with training_slot() as slot:
        registry.reconcile()
        source, source_metadata = registry.fork_source(run_id)
        checkpoint = verify_fork_checkpoint(registry.run_path(run_id), source, checkpoint_id)
        inherited = _fork_curriculum_stage(source, checkpoint) if inherit_curriculum_stage else None
        if not isinstance(changes, dict):
            raise ValueError("派生实验配置须为对象。")
        # An initialization recipe belongs to this Fork only. Ordinary future
        # forks and resumes must not reapply it.
        settings = {k: v for k, v in changes.items() if k != "reference_initialization"}
        config = freeze_fork_config(source, steps=steps, seed=randbits(32) if seed is None else seed,
                                    changes=settings, inherited_stage=inherited, custom_hook=custom_hook)
        compatible = fork_weights_compatible(source, config)
        initialization = weight_initialization or ("weights" if compatible else "fresh")
        if initialization == "weights" and not compatible:
            raise ValueError("来源与新任务的算法、观测、动作或网络不兼容，请选择全新权重。")
        if "reference_initialization" in changes:
            from .reference_warmstart import validate
            validate(source, config, changes["reference_initialization"], initialization)
        inherited_metadata = {key: source_metadata[key] for key in ("category_id", "group_id")}
        inherited_metadata.update(metadata or {})
        def describe_change(doc, key):
            value = doc.get(key)
            if key == "custom_hook" and value:
                return {k: v for k, v in value.items() if k != "files"}
            return value

        lineage = {
            "source_run_id": run_id, "source_checkpoint_id": checkpoint["checkpoint_id"],
            "source_step": checkpoint["step"], "source_model_sha256": checkpoint["model_sha256"],
            "source_configuration_sha256": checkpoint["configuration_sha256"],
            "weight_initialization": initialization, "inherit_curriculum_stage": inherit_curriculum_stage,
            "changes": changes,
            "configuration_diff": {
                key: {"source": describe_change(source, key), "chosen": describe_change(config, key)}
                for key in sorted(source.keys() | config.keys()) if source.get(key) != config.get(key)
            },
        }
        child = _launch(registry, config, slot, fork=lineage, metadata=inherited_metadata)
    return registry.detail(child)


def control_experiment(registry: Registry, run_id: str, action: str):
    registry.reconcile()
    if action == "resume":
        # SQLite commits the pause before the old Python process releases its flock.
        # Wait only for this attempt's cleanup. Never queue behind a different task.
        deadline = monotonic() + 3
        while registry.finishing_worker(run_id) and monotonic() < deadline:
            sleep(.05)
        with training_slot() as slot:
            attempt, config = registry.resume(run_id)
            _spawn(registry, run_id, attempt, config, slot)
    elif action in ("pause", "stop"):
        registry.command(run_id, action)
    else:
        raise ValueError("未知训练操作。")
    return registry.detail(run_id)


def _resource_monitor(registry, run_id, attempt, finished):
    elapsed_at = monotonic()
    used_at = process_time()
    pages = os.sysconf("SC_PAGE_SIZE")
    while not finished.wait(1):
        elapsed, used = monotonic(), process_time()
        usage = 100 * (used - used_at) / (elapsed - elapsed_at)
        elapsed_at, used_at = elapsed, used
        try:
            resident = int(Path("/proc/self/statm").read_text().split()[1]) * pages
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            registry.resources(run_id, attempt, usage, resident, max(peak, resident))
        except (OSError, ValueError, IndexError, sqlite3.Error):
            # A transient read/lock failure should not change the learner state.
            continue


def _worker_event(registry, run_id, attempt, event):
    if event["type"] not in ("continuation_ready", "retarget_ready", "fork_ready"):
        registry.event(run_id, attempt, event)
        return
    from .artifacts import write_json

    if event["type"] == "fork_ready":
        lineage_file = "fork.json"
        finalize = registry.finalize_fork
    elif event["type"] == "retarget_ready":
        lineage_file = "retarget.json"
        finalize = registry.finalize_retarget
    else:
        lineage_file = "continuation.json"
        finalize = registry.finalize_continuation
    run_path = registry.run_path(run_id)
    origin = event["origin"]
    if event["type"] == "fork_ready":
        lineage = registry.fork(run_id)
        origin = {**lineage, **origin, "ready": True}
    for path, data in ((run_path / "configuration.json", event["config"]),
                       (run_path / lineage_file, origin)):
        write_json(path, data)
        with path.open("rb") as snapshot:
            os.fsync(snapshot.fileno())
    directory = os.open(run_path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    finalize(run_id, attempt, event["config"], event["checkpoint"], event["origin"], event["warning"])


def _work(root, run_id, attempt, slot):
    registry = Registry(Path(root))
    finish_monitor = Event()
    signal_stop = Event()
    monitor = None
    try:
        # Verify the inherited handle and let Linux release it after the process exits.
        os.fstat(slot)
        config = registry.record_process(run_id, attempt, os.getpid())
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cpus[:config["cpu_threads"]])
        signal.signal(signal.SIGTERM, lambda *_: signal_stop.set())
        signal.signal(signal.SIGINT, lambda *_: signal_stop.set())

        monitor = Thread(target=_resource_monitor, args=(registry, run_id, attempt, finish_monitor), daemon=True)
        monitor.start()

        import torch

        from .managed import train_managed

        torch.set_num_interop_threads(1)

        continuation = registry.continuation(run_id)
        if continuation is not None and continuation["source_checkpoint"] is None:
            continuation["source_dir"] = registry.run_path(continuation["source_run_id"])
        else:
            continuation = None
        retarget = registry.retarget(run_id)
        if retarget is not None and retarget["source_checkpoint"] is None:
            source_id = retarget["source_run_id"]
            retarget["source_dir"] = registry.run_path(source_id)
            retarget["source_config"] = registry.configuration_snapshot(source_id)["configuration"]
        else:
            retarget = None
        fork = registry.fork(run_id)
        if fork is not None and not fork["ready"]:
            source_id = fork["source_run_id"]
            fork["source_dir"] = registry.run_path(source_id)
            # A source can be in trash while its dependent Fork is pending.
            fork["source_config"] = registry.configuration_snapshot(source_id)["configuration"]
        else:
            fork = None

        def stop_requested():
            return signal_stop.is_set() or registry.requested(run_id, attempt) is not None

        final = train_managed(
            registry.run_path(run_id), config, attempt_id=attempt, resume=attempt > 1,
            emit=lambda event: _worker_event(registry, run_id, attempt, event), stop_requested=stop_requested,
            reward_logging=os.environ.get("NEUROFLIGHT_REWARD_LOGGING", "review"),
            continuation=continuation, retarget=retarget, **({"fork": fork} if fork is not None else {}),
        )
        command = registry.requested(run_id, attempt)
        if final["step"] >= final["target_steps"]:
            status = "completed"
        else:
            status = "paused" if command == "pause" and not signal_stop.is_set() else "stopped"
        registry.finish(run_id, attempt, status, final["step"], peak=final["peak_rss_bytes"])
        return 0
    except Exception as error:
        traceback.print_exc()
        disk_full = (getattr(error, "errno", None) in (errno.ENOSPC, errno.EDQUOT)
                     or getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL)
        message = ("实验盘可用空间不足，已保留最近一份成功发布的检查点。"
                   if disk_full else f"训练未能完成：{error}")
        registry.finish(run_id, attempt, "failed", error=message,
                        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        return 1
    finally:
        finish_monitor.set()
        if monitor is not None:
            monitor.join(timeout=6)


if __name__ == "__main__":
    raise SystemExit(_work(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
