"""Local command-line entry points for the NeuroFlight workstation."""

import argparse
import json
from math import ceil, isfinite
import os
from pathlib import Path
from signal import SIG_IGN, SIGTERM, signal
import sys
import time


class ChineseParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, add_help=False)
        self._positionals.title = "命令"
        self._optionals.title = "选项"
        self.add_argument("-h", "--help", action="help", help="显示帮助并退出")

    def format_help(self):
        return super().format_help().replace("usage: ", "用法：", 1)

    def format_usage(self):
        return super().format_usage().replace("usage: ", "用法：", 1)

    def error(self, message):
        for source, target in (
            ("the following arguments are required:", "缺少必填参数："),
            ("unrecognized arguments:", "无法识别的参数："),
            ("expected one argument", "需要一个参数值"),
            ("invalid int value:", "无效的整数："),
            ("invalid choice:", "无效的选项："),
            ("choose from", "可选值"),
            ("argument ", "参数 "),
        ):
            message = message.replace(source, target)
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}：{message}\n")


def positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("预览时长必须为正的有限数值") from exc
    if not isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("预览时长必须为正的有限数值")
    return seconds


def configuration_reference(value: str) -> dict:
    name, separator, raw_revision = value.rpartition("@")
    if not name or not separator or not raw_revision.isdecimal():
        raise argparse.ArgumentTypeError("配置版本应写成 标识@版本。")
    return {"id": name, "revision": int(raw_revision)}


def json_settings(path: Path) -> dict:
    from .training.artifacts import MANIFEST_LIMIT_BYTES, read_local

    options = json.loads(read_local(path, MANIFEST_LIMIT_BYTES))
    if not isinstance(options, dict):
        raise ValueError("配置必须是 JSON 对象。")
    return options


def goal_task_options(args) -> dict:
    options = json_settings(args.goal_task) if args.goal_task is not None else {}
    if args.max_episode_steps is not None:
        options["max_episode_steps"] = args.max_episode_steps
    return options


def experiment(args) -> dict:
    from .training.manager import control_experiment, experiment_registry, start_experiment

    registry = experiment_registry(args.data_dir)
    if args.action == "start":
        from .training import reference_contract

        use_goal_task = args.goal_conditioned or args.goal_task is not None
        v2_task = json_settings(args.goal_task_v2) if args.goal_task_v2 is not None else None
        if isinstance(v2_task, dict) and args.algo == "ppo":
            v2_task.setdefault("precision", True)
        if v2_task is not None and args.max_episode_steps is not None:
            v2_task["max_episode_steps"] = args.max_episode_steps
        result = start_experiment(
            registry, algo=args.algo, steps=args.steps, seed=args.seed, cpu_threads=args.cpu_threads,
            buffer_size=args.buffer_size, checkpoint_interval=args.checkpoint_interval,
            vehicle=args.vehicle, scene=args.scene,
            target_position_m=args.target_position,
            max_episode_steps=None if use_goal_task or v2_task is not None else args.max_episode_steps,
            goal_task=goal_task_options(args) if use_goal_task else None, goal_task_v2=v2_task,
            reference_observation_version=reference_contract.VERSION if args.reference_preview else None,
        )
        print(f"训练已启动，实验编号：{result['id']}", file=sys.stderr)
        return result
    if args.action == "status":
        return registry.detail(args.run_id) if args.run_id else registry.list()
    if args.action == "continue":
        from .training.manager import continue_experiment

        result = continue_experiment(registry, args.run_id, args.additional_steps, dry_run=args.dry_run)
        if not args.dry_run:
            print(f"续训已受理，实验编号：{result['id']}", file=sys.stderr)
        return result
    if args.action == "retarget":
        from .training.manager import retarget_experiment

        result = retarget_experiment(registry, args.run_id, steps=args.steps, target_position_m=args.target_position)
        print(f"新目标训练已受理，实验编号：{result['id']}", file=sys.stderr)
        return result
    if args.action == "transfer-ppo":
        from .training.manager import transfer_ppo_experiment

        result = transfer_ppo_experiment(
            registry, args.run_id, steps=args.steps, seed=args.seed, goal_task=goal_task_options(args),
        )
        print(f"策略迁移训练已受理，实验编号：{result['id']}", file=sys.stderr)
        return result
    if args.action == "fork":
        from .training.manager import fork_experiment

        changes = json_settings(args.changes) if args.changes else {}
        if args.trajectory:
            if args.changes:
                raise ValueError("派生时请单独使用 --trajectory 或 --changes。")
            settings = json_settings(args.trajectory)
            if not isinstance(settings, dict) or "trajectory" not in settings:
                raise ValueError("缺少 trajectory 配置。")
            changes = {"goal_task_v2": settings}
        result = fork_experiment(
            registry, args.run_id, checkpoint_id=args.checkpoint, steps=args.steps, seed=args.seed,
            weight_initialization="fresh" if args.fresh else None,
            inherit_curriculum_stage=args.inherit_course,
            changes=changes,
        )
        print(f"派生实验已受理，实验编号：{result['id']}", file=sys.stderr)
        return result
    if args.action == "evaluate":
        from .training.goal_evaluation import evaluate_goal_run

        output = args.output.resolve() if args.output is not None else None
        if output is not None and (registry.root not in output.parents or output.exists()):
            raise ValueError("评估输出必须是实验数据目录下尚未使用的新文件。")
        config = registry.run_config(args.run_id)
        evaluate = evaluate_goal_run
        if "goal_task_v2" in config:
            from .training.goal_v2_evaluation import evaluate_goal_v2_run

            evaluate = evaluate_goal_v2_run
        if args.course or args.trajectory or "unified" in config.get("goal_task_v2", {}):
            from functools import partial
            from .training.precision_review import review_course

            evaluate = partial(review_course, stages=args.course or ("A", "B", "C"),
                               trajectory=json_settings(args.trajectory) if args.trajectory else None)
        result = evaluate(registry.run_path(args.run_id), config, seeds=args.seeds, checkpoint_id=args.checkpoint)
        if output is not None:
            content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
            with output.open("x", encoding="utf-8") as file:
                file.write(content + "\n")
        return result
    result = control_experiment(registry, args.run_id, args.action)
    print(f"训练操作已受理，实验编号：{result['id']}", file=sys.stderr)
    return result


def view(airframe, seconds: float) -> dict:
    from .sim.pybullet.world import QuadrotorSimulation

    if not os.environ.get("DISPLAY"):
        raise RuntimeError("原生 PyBullet 预览需要本机 X11 或 XWayland 图形会话（DISPLAY）。")
    hover = (airframe.hover_thrust,) * 4
    with QuadrotorSimulation(airframe, gui=True) as sim:
        pulse = tuple(h + 0.05 * (m - h) for h, m in zip(hover, sim.max_thrusts, strict=True))
        start = time.monotonic()
        state = sim.snapshot()
        initial_z = state.position_world[2]
        for _ in range(ceil(seconds / airframe.physics_dt)):
            if not sim.is_open:
                break
            targets = pulse if 0.60 <= state.time_s < 0.84 else hover
            state = sim.step(targets)
            wait = start + state.time_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        return {
            "profile": state.profile,
            "preview": "pybullet_gui",
            "substeps": state.step,
            "simulated_seconds": state.time_s,
            "height_change_m": state.position_world[2] - initial_z,
        }


def serve_workbench(profile: str, port: int, dist: Path | None) -> None:
    import uvicorn

    from .workbench.server import create_app

    if not 1 <= port <= 65535:
        raise ValueError("工作站端口必须在 1 至 65535 之间。")
    if dist is None:
        candidates = (Path.cwd() / "frontend/dist", Path(__file__).resolve().parents[2] / "frontend/dist")
        dist = next((path for path in candidates if (path / "index.html").is_file()), candidates[0])
    if not (dist / "index.html").is_file():
        raise ValueError(f"找不到工作站构建产物：{dist}。请先构建前端，或使用 --dist 指定目录。")

    print(f"启动本机仿真工作站：http://127.0.0.1:{port}（按 Ctrl+C 退出）", file=sys.stderr)
    # Uvicorn replays the signal after shutdown. Let Python release IPC resources on exit.
    previous_term_handler = signal(SIGTERM, SIG_IGN)
    try:
        uvicorn.run(
            create_app(profile, dist.resolve()), host="127.0.0.1", port=port,
            ws="websockets-sansio", ws_max_size=4096, timeout_graceful_shutdown=2,
            log_level="warning", access_log=False,
        )
    finally:
        signal(SIGTERM, previous_term_handler)


def main(argv: list[str] | None = None) -> int:
    parser = ChineseParser(prog="neuroflight", description="NeuroFlight 无人机仿真与强化学习研究工具")
    commands = parser.add_subparsers(dest="command", required=True, metavar="命令")
    smoke = commands.add_parser("smoke-physics", help="运行无界面固定步长物理检查")
    preview = commands.add_parser("view-env", help="在原生 PyBullet 窗口查看真实仿真")
    train = commands.add_parser("train", help="运行独立的 CPU 强化学习训练")
    evaluate = commands.add_parser("eval", help="在独立仿真中加载并评估已保存的模型")
    workbench = commands.add_parser("workbench", help="启动本机简体中文三维仿真工作站")
    experiment_parser = commands.add_parser("experiment", help="管理独立的 PPO 或 SAC 训练实验")
    actions = experiment_parser.add_subparsers(dest="action", required=True, metavar="操作")
    start = actions.add_parser("start", help="启动一项后台训练")
    status = actions.add_parser("status", help="查询实验或运行列表")
    pause = actions.add_parser("pause", help="在安全边界保存并暂停训练")
    stop = actions.add_parser("stop", help="在安全边界保存并停止训练")
    resume = actions.add_parser("resume", help="从最近有效的检查点恢复")
    continuation = actions.add_parser("continue", help="从已完成的实验创建续训实验")
    retarget = actions.add_parser("retarget", help="用已完成实验的控制策略训练新目标")
    transfer = actions.add_parser("transfer-ppo", help="将已完成的固定目标 PPO Actor 迁移到独立的目标条件实验")
    fork = actions.add_parser("fork", help="从指定检查点派生训练，使用独立优化器和步数")
    evaluate_goal = actions.add_parser("evaluate", help="离线评估目标条件实验的固定场景")
    for command in (start, status, pause, stop, resume, continuation, retarget, transfer, fork, evaluate_goal):
        command.add_argument("--data-dir", type=Path, help="覆盖实验数据目录")
    for command in (pause, stop, resume):
        command.add_argument("run_id", metavar="实验编号")
    continuation.add_argument("run_id", metavar="来源实验编号")
    continuation.add_argument("--additional-steps", type=int, required=True, help="从检查点新增的决策步数")
    continuation.add_argument("--dry-run", action="store_true", help="仅显示候选检查点和预计累计步数")
    retarget.add_argument("run_id", metavar="来源实验编号")
    retarget.add_argument("--steps", type=int, required=True, help="本次训练的决策步数，从第 0 步起算")
    retarget.add_argument("--target-position", nargs=3, type=float, metavar=("X", "Y", "Z"), required=True,
                          help="新悬停目标的世界坐标，单位为米")
    transfer.add_argument("run_id", metavar="来源实验编号")
    transfer.add_argument("--steps", type=int, required=True, help="本次训练步数，从第 0 步起算")
    transfer.add_argument("--seed", type=int, help="迁移实验主种子，默认继承来源主种子")
    fork.add_argument("run_id", metavar="来源实验编号")
    fork.add_argument("--checkpoint", required=True, help="指定来源检查点编号")
    fork.add_argument("--steps", type=int, required=True, help="派生实验的决策步数")
    fork.add_argument("--seed", type=int, help="派生实验主种子，默认自动生成")
    fork.add_argument("--trajectory", type=Path, help="从精度 PPO 检查点派生独立轨迹任务")
    fork.add_argument("--changes", type=Path, help="覆盖来源实验配置的 JSON 对象")
    fork.add_argument("--fresh", action="store_true", help="从全新权重初始化")
    fork.add_argument("--inherit-course", action="store_true", help="使用来源 v2 检查点的当前课程阶段")
    evaluate_goal.add_argument("run_id", metavar="实验编号")
    evaluate_goal.add_argument("--seeds", nargs="+", type=int, help="评估随机种子，默认 1001 至 1005")
    evaluate_goal.add_argument("--course", nargs="+", choices=("A", "B", "C"),
                               help="独立评估精度 PPO 指定课程的完整航向范围，关闭探索")
    evaluate_goal.add_argument("--trajectory", type=Path, help="独立轨迹评估 JSON，保留来源模型输入维度")
    evaluate_goal.add_argument("--checkpoint", help="确切的检查点编号，默认选择最近有效检查点")
    evaluate_goal.add_argument("--output", type=Path, help="将评估 JSON 另存为数据盘上的新文件")
    status.add_argument("run_id", nargs="?", metavar="实验编号")
    start.add_argument("--algo", choices=("ppo", "sac"), required=True, help="训练算法")
    start.add_argument("--steps", type=int, required=True, help="目标训练决策步数")
    start.add_argument("--seed", type=int, default=42, help="训练主种子")
    start.add_argument("--cpu-threads", type=int, help="训练使用的逻辑 CPU 数量")
    start.add_argument("--buffer-size", type=int, help="SAC 回放容量")
    start.add_argument("--checkpoint-interval", type=int, default=4096, help="定期检查点间隔")
    start.add_argument("--vehicle", type=configuration_reference, help="机型配置，格式为 标识@版本")
    start.add_argument("--scene", type=configuration_reference, help="场景配置，格式为 标识@版本")
    start.add_argument("--target-position", nargs=3, type=float, metavar=("X", "Y", "Z"),
                       help="悬停目标的三个世界坐标，单位为米，默认为 0 0 1")
    start.add_argument("--goal-conditioned", action="store_true", help="启用使用随机目标的新版目标条件 PPO")
    start.add_argument("--goal-task-v2", type=Path, help="位置航向、连续轨迹或统一 Actor 多任务 PPO 的 JSON 配置文件")
    start.add_argument("--reference-preview", action="store_true",
                       help="启用 30 维统一 Actor，从已登记的最佳悬停检查点迁移")
    for command in (start, transfer):
        command.add_argument("--goal-task", type=Path, help="目标条件任务的 JSON 配置文件")
        command.add_argument("--max-episode-steps", type=int, help="单回合最大决策步数，PPO 默认 500")
    for command in (smoke, preview, train, workbench):
        command.add_argument("--profile", choices=("x500", "generic"), default="x500", help="仿真机型")
    preview.add_argument("--seconds", type=positive_seconds, default=8.0, help="仿真预览时长，单位为秒")
    train.add_argument("--algo", choices=("ppo",), default="ppo", help="训练算法")
    train.add_argument("--seed", type=int, default=42, help="训练主种子")
    train.add_argument("--steps", type=int, default=2048, help="训练决策步数，须为 256 的正整数倍")
    train.add_argument("--data-dir", type=Path, help="覆盖实验数据目录")
    evaluate.add_argument("--run-dir", required=True, type=Path, help="可信的本机训练运行目录")
    workbench.add_argument("--port", type=int, default=8765, help="本机 HTTP 端口")
    workbench.add_argument("--dist", type=Path, help="工作站前端构建目录")
    args = parser.parse_args(argv)

    try:
        if args.command == "workbench":
            serve_workbench(args.profile, args.port, args.dist)
            return 0
        if args.command == "experiment":
            result = experiment(args)
        elif args.command == "train":
            from .training.ppo import train_ppo

            result = train_ppo(profile=args.profile, seed=args.seed, steps=args.steps, data_dir=args.data_dir)
            print(f"PPO 训练完成，共采样 {result['sampled_steps']} 步。\n运行目录：{result['run_dir']}",
                  file=sys.stderr)
        elif args.command == "eval":
            from .training.ppo import evaluate_run

            result = evaluate_run(args.run_dir)
            print(f"模型评估完成。结果目录：{args.run_dir}", file=sys.stderr)
            reason_labels = {
                "ground_contact": "接地", "out_of_bounds": "越界",
                "excessive_tilt": "倾斜过大", "time_limit": "达到时限",
            }
            for episode in result["episodes"]:
                reason = reason_labels.get(episode["end_reason"], "未知原因")
                print(f"  种子 {episode['seed']} · {episode['length']} 步 · 回报 {episode['return']:.3f}"
                      f" · 位置均方根误差 {episode['position_rmse_m']:.3f} 米 · {reason}", file=sys.stderr)
        elif args.command == "smoke-physics":
            from .sim.pybullet.airframe import load_airframe
            from .sim.pybullet.diagnostics import check_physics

            result = check_physics(load_airframe(args.profile))
        else:
            from .sim.pybullet.airframe import load_airframe

            result = view(load_airframe(args.profile), args.seconds)
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"NeuroFlight 执行失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0
