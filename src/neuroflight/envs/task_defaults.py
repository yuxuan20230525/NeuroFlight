"""Shared task draft normalization for the SDK and managed experiments."""

def _unified_v2_course(task: dict, *, initial_stage: str = "A") -> dict:
    """Carry task settings into a new run with one stage and a fresh success window."""
    task = {key: value for key, value in task.items() if key not in ("yaw_curriculum", "initial_curriculum_stages")}
    if isinstance(speed := task.get("speed_curriculum"), dict):
        task["speed_curriculum"] = {key: value for key, value in speed.items()
                                    if key not in ("stage_b_step", "stage_c_step")}
    if isinstance(position := task.get("position_task"), dict):
        task["position_task"] = {key: value for key, value in position.items()
                                  if key not in ("stage", "max_stage", "arrival", "curriculum", "max_episode_steps")}
        if isinstance(stages := position.get("stages"), list):
            task["position_task"]["stages"] = [
                {key: value for key, value in stage.items() if key != "initial_linear_velocity_range_m_s"}
                if isinstance(stage, dict) else stage for stage in stages
            ]
    course = task.get("curriculum", {})
    if isinstance(course, dict):
        task["curriculum"] = {**course, "initial_stage": initial_stage}
    return task


def new_v2_task(task: dict, *, algo: str) -> dict:
    """Require unified courses for starts while retaining the historical snapshot parser."""
    if not isinstance(task, dict):
        raise ValueError("位置航向 v2 任务配置须为对象。")
    speed = task.get("speed_curriculum")
    if (task.keys() & {"yaw_curriculum", "initial_curriculum_stages"}
            or isinstance(speed, dict) and speed.keys() & {"stage_b_step", "stage_c_step"}):
        raise ValueError("新建 v2 任务请使用 curriculum 设置任务成功率门槛和统计窗口。")
    course = task.get("curriculum", {})
    if isinstance(course, dict) and course.get("initial_stage", "A") != "A":
        raise ValueError("新建 v2 任务从 A 阶段开始，继承阶段请使用 Fork。")
    task = _unified_v2_course(task)
    if "unified" in task:
        if algo != "ppo":
            raise ValueError("统一 Actor 仅支持 PPO。")
        if isinstance(task["unified"], dict) and "version" not in task["unified"]:
            from neuroflight.envs.route_timing import VERSION as TIMING
            task["unified"] = {"timing": TIMING, **task["unified"]}
        return task
    if "trajectory" in task:
        from neuroflight.envs.trajectory import DEFAULT_HORIZON
        task.setdefault("max_episode_steps", DEFAULT_HORIZON)
        task.setdefault("precision", True)
    if algo == "ppo":
        # Explicit unversioned scoring requests retain their v3 preview contract.
        if "scoring" not in task:
            task.setdefault("precision", True)
        if "precision" in task:
            task.setdefault("yaw_weight", 0.2)
        task.setdefault("scoring", {})
    return task
