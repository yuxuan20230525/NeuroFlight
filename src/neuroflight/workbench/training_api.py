"""Local workbench control surface for the independent training registry."""

import sqlite3
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from neuroflight.training.manager import control_experiment, experiment_registry, fork_experiment, start_experiment
from neuroflight.training.registry import ExperimentConflict, ExperimentMissing
from neuroflight.training.slots import TrainingBusy

from .config_api import json_object
from . import training_curves


router = APIRouter(prefix="/api/training")
router.include_router(training_curves.router)


class ConfigReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    revision: int


class RunMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    display_name: str | None = None
    category_id: int | None = None
    group_id: int | None = None


class StartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    algo: Literal["ppo", "sac"]
    steps: int
    seed: int = 42
    cpu_threads: int | None = None
    buffer_size: int | None = None
    checkpoint_interval: int = 4096
    vehicle: ConfigReference | None = None
    scene: ConfigReference | None = None
    target_position_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    max_episode_steps: int | None = None
    goal_task: dict | None = None
    goal_task_v2: dict | None = None
    reference_observation_version: str | None = Field(default=None, min_length=1, max_length=96)
    reference_initialization: Literal["fresh", "hover"] | None = None
    task_version: str | None = Field(default=None, min_length=1, max_length=16)
    net_arch: list[int] | None = Field(default=None, min_length=1, max_length=4)
    algorithm_overrides: dict | None = None
    hook_id: str | None = Field(default=None, min_length=1, max_length=160)
    metadata: RunMetadata | None = None


class RewardScoringRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    max_episode_steps: int = Field(ge=1, le=100_000)
    yaw_weight: float
    scoring: dict
    hold_s: float | None = None
    action_delta_weight: float | None = None
    precision: dict | None = None
    trajectory: dict | None = None
    precision_position_m: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    example_position_error_m: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    vehicle: ConfigReference | None = None
    scene: ConfigReference | None = None


class FlightPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    goal_task_v2: dict
    example_error_m: float = Field(default=.20, ge=0., le=10., allow_inf_nan=False)
    vehicle: ConfigReference | None = None
    scene: ConfigReference | None = None


class ContinueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    additional_steps: int


class RetargetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    target_position_m: list[float] = Field(min_length=3, max_length=3)
    steps: int


class CollectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str


class PurgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    confirmation: str


class ForkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    checkpoint_id: str = Field(min_length=1, max_length=128)
    steps: int
    seed: int | None = None
    weight_initialization: Literal["weights", "fresh"] | None = None
    inherit_curriculum_stage: bool = False
    hook_id: str | None = Field(default=None, min_length=1, max_length=160)
    changes: dict = Field(default_factory=dict)
    metadata: RunMetadata | None = None


async def _options(request: Request, schema):
    body = await json_object(request)
    try:
        return schema.model_validate(body)
    except ValidationError as error:
        fields = {entry["loc"][0] for entry in error.errors(include_input=False, include_context=False) if entry["loc"]}
        if "target_position_m" in fields:
            detail = "悬停目标位置必须包含三个有限数值。"
        elif "max_episode_steps" in fields:
            detail = "单回合上限必须为整数。"
        elif "example_position_error_m" in fields:
            detail = "位置误差示例须为非负有限数值，单位为米。"
        elif fields.intersection(("goal_task", "goal_task_v2")):
            detail = "目标条件任务配置必须为 JSON 对象。"
        elif "additional_steps" in fields:
            detail = "新增训练步数必须为整数。"
        else:
            detail = "训练请求包含缺失或无效的字段。"
        raise HTTPException(422, detail) from error


def _mutator(request: Request, *, require_json=True):
    from .server import allowed_origin

    if not allowed_origin(request.headers.get("origin")):
        raise HTTPException(403, "只允许本机工作站访问。")
    if require_json and request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "请使用 JSON 提交训练操作。")


def _translate(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except ExperimentMissing as error:
        raise HTTPException(404, str(error)) from error
    except (ExperimentConflict, TrainingBusy) as error:
        raise HTTPException(409, str(error)) from error
    except sqlite3.Error as error:
        raise HTTPException(503, "实验数据库暂时不可用。") from error
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(422, str(error)) from error


def _registry(request: Request):
    return experiment_registry(request.app.state.data_directory_override)


@router.get("/tasks")
def tasks():
    from neuroflight.training.task_catalog import TASKS, EXPERIMENTS, LATEST
    return {"tasks": TASKS, "experiments": EXPERIMENTS, "default": LATEST}


@router.get("/presets")
def training_presets():
    from neuroflight.envs.goal_v2 import OBSERVATION_DIMENSION
    from neuroflight.envs.motion import OBSERVATION
    from neuroflight.envs.precision import NETWORK
    from neuroflight.sim.pybullet.airframe import load_airframe
    from neuroflight.training import reference_contract, reference_warmstart
    from neuroflight.training.managed_config import NETWORK_LIMITS, PPO_SETTINGS

    airframe = load_airframe()
    return {"control_hz": 1 / (airframe.physics_dt * airframe.control_substeps),
            "n_steps": PPO_SETTINGS["n_steps"], "batch_size": PPO_SETTINGS["batch_size"],
            "precision_network": NETWORK, "v2_dimensions": OBSERVATION_DIMENSION,
            "ppo_settings": PPO_SETTINGS, "network_limits": NETWORK_LIMITS,
            "unified_expansions": {
                OBSERVATION: {"dimensions": reference_contract.DIMENSIONS,
                              "changes": {"reference_observation_version": reference_contract.VERSION}},
                reference_contract.VERSION: {
                    "dimensions": reference_contract.YAW_DIMENSIONS,
                    "changes": {"reference_observation_version": reference_contract.YAW_VERSION,
                                "reference_initialization": reference_warmstart.YAW_VERSION},
                },
            }}


@router.get("/trajectory/defaults")
def trajectory_defaults(motion: bool = False):
    if motion:
        from importlib.resources import files
        import json
        from neuroflight.envs.trajectory import freeze_trajectory
        from neuroflight.envs.goal_v2_task import DEFAULT_SUCCESS
        from neuroflight.sim.pybullet.airframe import load_airframe
        settings = json.loads(files("neuroflight.envs").joinpath("motion-defaults.json").read_text())
        vehicle = load_airframe()
        plan = freeze_trajectory(settings["trajectory"], settings["max_episode_steps"], DEFAULT_SUCCESS["hold_s"],
                                 vehicle.physics_dt*vehicle.control_substeps)
        return {**settings,"trajectory":plan,"shapes":[plan["stages"][0]["shape"]]}
    from neuroflight.envs.trajectory import DEFAULT_HORIZON, WORKBENCH_DEFAULTS, SHAPES

    return {"max_episode_steps": DEFAULT_HORIZON, "trajectory": WORKBENCH_DEFAULTS, "shapes": SHAPES}


@router.get("/goal-task/defaults")
def goal_task_defaults(version: Literal["v1", "v2"] = "v1", algo: Literal["ppo", "sac"] | None = None):
    from neuroflight.envs.goal_task import freeze_goal_task
    from neuroflight.sim.pybullet.airframe import load_airframe

    if version == "v2":
        from neuroflight.envs.goal_v2 import goal_v2_defaults
        from neuroflight.envs.goal_v2_scoring import DEFAULT_SCORING

        task = _translate(lambda: goal_v2_defaults(load_airframe()))
        if algo == "ppo":
            from neuroflight.envs.precision import freeze_precision
            task.update(scoring=dict(DEFAULT_SCORING), precision=freeze_precision(True), yaw_weight=0.2)
        return task
    return _translate(lambda: freeze_goal_task(load_airframe()))


def _flight_preview(options, data_dir):
    from neuroflight.configuration import load_revision, resolve_pair
    from neuroflight.envs.goal_v2_task import freeze_goal_task_v2
    from neuroflight.envs.unified_reward import costs, score_summary
    from neuroflight.training.artifacts import training_data_directory
    from neuroflight.training.managed_config import new_v2_task

    if "unified" not in options.goal_task_v2:
        raise ValueError("必须指定统一 Actor 任务。")
    selected = {}
    for key in ("vehicle", "scene"):
        if ref := getattr(options, key):
            selected[key] = load_revision(training_data_directory(data_dir), key, ref.id, ref.revision)["config"]
    resolved = resolve_pair(**selected)
    frame = resolved.airframe
    task = freeze_goal_task_v2(frame, new_v2_task(options.goal_task_v2, algo="ppo"),
                               initial_rpy_rad=resolved.scene["initial_rpy_rad"])
    draft = {key: task[key] for key in ("unified", "scoring", "max_episode_steps", "curriculum", "success")}
    # An isolated, moving-reference error. No waypoint, other residuals or bonuses.
    example = {}
    for i, axis in enumerate(("along", "lateral", "height")):
        values = costs(task, error=tuple(options.example_error_m if j == i else 0. for j in range(3)),
                       heading=0., velocity_error=0., yaw_error=0., rate_residual=0., tilt=0.,
                       action_delta2=0., max_command=0., tracking=True)
        example[axis] = {"deduction": sum(values.values()), "score": 1. - sum(values.values())}
    timing = task["trajectory"]["motion"].get("timing")
    return {"draft": draft, "example_error_m": options.example_error_m, "example": example,
            **({"timing": timing} if timing else {}),
            "summary": score_summary(task, frame.physics_dt * frame.control_substeps)}


def _reference_unavailable(request: Request, source: dict) -> str | None:
    """Preflight the optional legacy transfer without starting a worker or loading a policy."""
    try:
        registry = _registry(request)
        run_id = source["source_run"]
        configuration = registry.run_config(run_id)
    except ExperimentMissing:
        return "本机缺少指定的悬停实验。"
    except (ExperimentConflict, OSError, RuntimeError, ValueError, sqlite3.Error):
        return "无法读取指定的悬停实验，请检查实验盘和回收站。"
    from neuroflight.training.checkpoints import RESTORE_ERRORS, verify_fork_checkpoint

    try:
        verified = verify_fork_checkpoint(registry.run_path(run_id), configuration, source["checkpoint_id"])
        if verified["model_sha256"] != source["source_model_sha256"] or verified["step"] != source["step"]:
            return "悬停检查点与预设的来源不一致。"
    except RESTORE_ERRORS:
        return "悬停检查点缺失或未通过完整性校验。"
    return None


@router.get("/unified/defaults")
def flight_defaults(request: Request, check_source: bool = False, task_version: str | None = None):
    from neuroflight.training.reference_contract import defaults

    reference = defaults()
    if check_source:
        reference["unavailable_reason"] = _reference_unavailable(request, reference["source"])
    settings = {}
    if task_version:
        from neuroflight.training.task_catalog import TASKS, EXPERIMENTS
        from neuroflight.envs.unified_course import VERSION
        found = next((entry for entry in (*TASKS, *EXPERIMENTS) if entry["version"] == task_version and entry["mode"] == "flight"), None)
        if not found:
            raise HTTPException(422, "统一 Actor 任务版本无效。")
        settings = {"version": VERSION}
        if found["timing"]:
            settings["timing"] = found["timing"]
    return {**_translate(_flight_preview, FlightPreviewRequest(goal_task_v2={"unified": settings}), None),
            "reference_observation": reference}


@router.post("/unified/preview")
async def preview_unified(request: Request):
    options = await _options(request, FlightPreviewRequest)
    return await run_in_threadpool(_translate, _flight_preview, options, request.app.state.data_directory_override)


@router.post("/goal-task/scoring")
async def preview_scoring(request: Request):
    from neuroflight.configuration import load_revision, resolve_pair
    from neuroflight.envs.goal_v2_scoring import draft_score_summary
    from neuroflight.envs.goal_v2_task import validate_hold_seconds
    from neuroflight.training.artifacts import training_data_directory

    options = await _options(request, RewardScoringRequest)

    def preview():
        overrides = {}
        for kind in ("vehicle", "scene"):
            if reference := getattr(options, kind):
                root = training_data_directory(request.app.state.data_directory_override)
                overrides[kind] = load_revision(root, kind, reference.id, reference.revision)["config"]
        resolved = resolve_pair(**overrides)
        dt = resolved.airframe.physics_dt * resolved.airframe.control_substeps
        if options.hold_s is not None:
            validate_hold_seconds(options.hold_s, horizon=options.max_episode_steps, control_dt_s=dt)
        return draft_score_summary(scoring=options.scoring, yaw_weight=options.yaw_weight,
                                   max_episode_steps=options.max_episode_steps, control_dt_s=dt,
                                   action_delta_weight=options.action_delta_weight,
                                   precision_position_m=options.precision_position_m, precision=options.precision,
                                   trajectory=options.trajectory, hold_s=options.hold_s,
                                   example_position_error_m=options.example_position_error_m)

    return await run_in_threadpool(_translate, preview)


@router.get("/runs")
def runs(request: Request, trash: bool = False, q: str | None = Query(default=None, max_length=128),
         algo: Literal["ppo", "sac"] | None = None, status: str | None = None,
         category_id: int | None = None, group_id: int | None = None,
         sort: Literal["created_at", "step"] = "created_at"):
    return _translate(lambda: _registry(request).list(trash=trash, q=q, algo=algo, status=status,
                                                    category_id=category_id, group_id=group_id, sort=sort))


@router.get("/runs/{run_id}")
def run(request: Request, run_id: str):
    return _translate(lambda: _registry(request).detail(run_id))


def _resolve_hook(request, fields):
    hook_id = fields.pop("hook_id", None)
    if hook_id is not None:
        developer = getattr(request.app.state, "developer", None)
        if developer is None:
            raise HTTPException(403, "只有桌面开发工作区可选择本机代码。")
        from neuroflight.training.training_hooks import snapshot
        for name, digest, files in developer.hooks():
            if digest == hook_id:
                fields["custom_hook"] = snapshot(name, files)
                break
        else:
            raise ValueError("训练扩展或项目已经改变，请刷新并重新选择。")
    return fields


def _guard_custom(request, registry, run_id):
    if getattr(request.app.state, "developer", None) is None and (registry.configuration_snapshot(run_id)["configuration"] or {}).get("custom_hook"):
        raise HTTPException(403, "包含本机扩展的实验须从桌面版启动。")
    return registry


@router.post("/validate")
async def validate(request: Request):
    from neuroflight.training.manager import prepare_experiment
    from neuroflight.training.task_catalog import describe

    options = await _options(request, StartRequest)

    def preview():
        fields = _resolve_hook(request, options.model_dump(exclude={"metadata"}))
        config, _ = prepare_experiment(_registry(request), **fields)
        if config["algo"] != "ppo":
            raise ValueError("当前仅支持 PPO 预检。")
        return describe(config)

    return await run_in_threadpool(_translate, preview)


@router.post("/runs", status_code=201)
async def start(request: Request):
    options = await _options(request, StartRequest)
    fields = options.model_dump(exclude={"metadata"})
    if options.metadata is not None:
        fields["metadata"] = options.metadata.model_dump(exclude_unset=True)
    return await run_in_threadpool(_translate, lambda: start_experiment(_registry(request), **_resolve_hook(request, fields)))


@router.post("/runs/{run_id}/continue", status_code=201)
async def start_continuation(request: Request, run_id: str):
    from neuroflight.training.manager import continue_experiment

    options = await _options(request, ContinueRequest)
    return await run_in_threadpool(_translate, lambda: continue_experiment(
        _guard_custom(request, _registry(request), run_id), run_id, options.additional_steps))


@router.post("/runs/{run_id}/retarget", status_code=201)
async def start_retarget(request: Request, run_id: str):
    from neuroflight.training.manager import retarget_experiment

    options = await _options(request, RetargetRequest)
    return await run_in_threadpool(_translate, lambda: retarget_experiment(_registry(request), run_id, **options.model_dump()))


@router.post("/runs/{run_id}/actions/{action}")
def control(request: Request, run_id: str, action: Literal["pause", "stop", "resume"]):
    _mutator(request)
    def operation():
        registry = _registry(request)
        if action == "resume":
            _guard_custom(request, registry, run_id)
        return control_experiment(registry, run_id, action)
    return _translate(operation)


@router.patch("/runs/{run_id}")
async def edit_run(request: Request, run_id: str):
    options = await _options(request, RunMetadata)
    return await run_in_threadpool(_translate, lambda: _registry(request).edit_metadata(
        run_id, options.model_dump(exclude_unset=True),
    ))


@router.get("/runs/{run_id}/configuration")
def run_configuration(request: Request, run_id: str):
    data = _translate(lambda: _registry(request).configuration_snapshot(run_id))
    if hook := (data["configuration"] or {}).get("custom_hook"):
        hook.pop("files", None)
    return data


@router.get("/runs/{run_id}/episodes")
def run_episodes(request: Request, run_id: str, cursor: int | None = Query(default=None, ge=1),
                 limit: int = Query(default=50, ge=1, le=100)):
    return _translate(lambda: _registry(request).episodes(run_id, cursor=cursor, limit=limit))


@router.post("/runs/{run_id}/trash")
def trash_run(request: Request, run_id: str):
    _mutator(request)
    return _translate(lambda: _registry(request).trash(run_id))


@router.post("/runs/{run_id}/restore")
def restore_run(request: Request, run_id: str):
    _mutator(request)
    return _translate(lambda: _registry(request).restore_trashed(run_id))


@router.post("/runs/{run_id}/purge")
async def purge_run(request: Request, run_id: str):
    options = await _options(request, PurgeRequest)
    return await run_in_threadpool(_translate, lambda: _registry(request).purge(run_id, options.confirmation))


@router.post("/runs/{run_id}/fork", status_code=201)
async def fork_run(request: Request, run_id: str):
    options = await _options(request, ForkRequest)
    fields = options.model_dump(exclude={"metadata"})
    if options.metadata is not None:
        fields["metadata"] = options.metadata.model_dump(exclude_unset=True)
    return await run_in_threadpool(_translate, lambda: fork_experiment(
        _guard_custom(request, _registry(request), run_id), run_id, **_resolve_hook(request, fields)))


@router.get("/{kind}")
def list_collections(request: Request, kind: Literal["categories", "groups"]):
    return _translate(lambda: _registry(request).collections(kind))


@router.post("/{kind}", status_code=201)
async def create_collection(request: Request, kind: Literal["categories", "groups"]):
    options = await _options(request, CollectionRequest)
    return await run_in_threadpool(_translate, lambda: _registry(request).save_collection(kind, options.name))


@router.patch("/{kind}/{item_id}")
async def rename_collection(request: Request, kind: Literal["categories", "groups"], item_id: int):
    options = await _options(request, CollectionRequest)
    return await run_in_threadpool(_translate, lambda: _registry(request).save_collection(kind, options.name, item_id))


@router.delete("/categories/{item_id}")
def delete_category(request: Request, item_id: int):
    _mutator(request, require_json=False)
    return _translate(lambda: _registry(request).delete_category(item_id))
