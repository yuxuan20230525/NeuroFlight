"""本机工作站的配置读写接口。"""

from asyncio import to_thread
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response

from neuroflight.configuration import (
    ConfigurationError, RevisionNotFound, builtin_scene, builtin_vehicle, config_sha256,
    export_yaml, list_revisions, load_revision, normalize_config, parse_yaml,
    resolve_pair, save_revision,
)
from neuroflight.training.artifacts import training_data_directory


router = APIRouter(prefix="/api/config")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigurationError(f"请求 JSON 包含重复字段：{key}。")
        result[key] = value
    return result


async def json_object(request: Request) -> dict:
    from .server import allowed_origin

    if not allowed_origin(request.headers.get("origin")):
        raise HTTPException(403, "只允许本机工作站访问。")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 128 * 1024:
            raise HTTPException(413, "请求超过 128 KiB。")
        body.extend(chunk)
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "请使用 JSON 提交操作。")
    try:
        document = json.loads(body, object_pairs_hook=_unique_object)
    except ConfigurationError as error:
        raise HTTPException(422, str(error)) from error
    except (ValueError, RecursionError) as error:
        raise HTTPException(422, "请求必须使用有效的 JSON。") from error
    if not isinstance(document, dict):
        raise HTTPException(422, "请求必须是 JSON 对象。")
    return document


def _data_directory(request: Request) -> Path:
    return training_data_directory(request.app.state.data_directory_override)


def _config_document(kind: str, body: dict, *, allow_id: bool = False) -> dict:
    fields = set(body)
    if allow_id:
        fields.discard("id")
    if fields == {"config"}:
        return normalize_config(kind, body["config"])
    if fields == {"yaml"}:
        return parse_yaml(kind, body["yaml"])
    raise ConfigurationError("请只提交一个 config 对象或一份 yaml 文本。")


def _translate(error: Exception) -> HTTPException:
    if isinstance(error, RevisionNotFound):
        return HTTPException(404, str(error))
    if isinstance(error, ConfigurationError):
        return HTTPException(422, str(error))
    return HTTPException(503, "配置存储暂时不可用。")


@router.get("/{kind}")
def get_config_list(kind: str, request: Request):
    try:
        if kind == "vehicle":
            builtins = {name: builtin_vehicle(name) for name in ("x500", "generic")}
            default = builtins["x500"]
        elif kind == "scene":
            default = builtin_scene()
            builtins = {"default": default}
        else:
            raise ConfigurationError("配置类型必须为机型或场景。")
        revisions = list_revisions(_data_directory(request), kind)
        return {"default": default, "builtins": builtins, "revisions": revisions}
    except (ValueError, OSError, RuntimeError) as error:
        raise _translate(error) from error


def _read_revision(kind: str, id: str, revision: str, request: Request) -> dict:
    try:
        if not revision.isascii() or not revision.isdigit() or len(revision) > 7:
            raise ConfigurationError("配置修订号无效。")
        return load_revision(_data_directory(request), kind, id, int(revision))
    except (ValueError, OSError, RuntimeError) as error:
        raise _translate(error) from error


@router.get("/{kind}/{id}/{revision}")
def get_config_revision(kind: str, id: str, revision: str, request: Request):
    return _read_revision(kind, id, revision, request)


@router.get("/{kind}/{id}/{revision}/yaml")
def download_config_revision(kind: str, id: str, revision: str, request: Request):
    saved = _read_revision(kind, id, revision, request)
    return Response(export_yaml(kind, saved["config"]), media_type="application/yaml",
                    headers={"Content-Disposition": f'attachment; filename="{kind}-{saved["revision"]}.yaml"'})


@router.post("/validate-pair")
async def validate_pair(request: Request):
    body = await json_object(request)
    try:
        if set(body) != {"vehicle", "scene"}:
            raise ConfigurationError("请同时提交机型和场景。")
        if not all(isinstance(body[field], dict) for field in ("vehicle", "scene")):
            raise ConfigurationError("机型和场景都必须是配置对象。")
        resolved = resolve_pair(body["vehicle"], body["scene"])
        return {
            "vehicle": resolved.vehicle, "scene": resolved.scene,
            "vehicle_sha256": config_sha256(resolved.vehicle), "scene_sha256": config_sha256(resolved.scene),
            "trim_thrusts_n": list(resolved.trim_thrusts),
        }
    except ConfigurationError as error:
        raise _translate(error) from error


@router.post("/{kind}/validate")
async def validate_config(kind: str, request: Request):
    body = await json_object(request)
    try:
        document = _config_document(kind, body)
        return {"config": document, "sha256": config_sha256(document)}
    except ConfigurationError as error:
        raise _translate(error) from error


@router.post("/{kind}/export")
async def export_config(kind: str, request: Request):
    body = await json_object(request)
    try:
        content = export_yaml(kind, _config_document(kind, body))
        return Response(content, media_type="application/yaml",
                        headers={"Content-Disposition": f'attachment; filename="{kind}.yaml"'})
    except ConfigurationError as error:
        raise _translate(error) from error


@router.post("/{kind}/save", status_code=201)
async def store_config(kind: str, request: Request):
    body = await json_object(request)
    try:
        document = _config_document(kind, body, allow_id=True)
        if "id" in body and not isinstance(body["id"], str):
            raise ConfigurationError("配置标识必须为文本。")
        return await to_thread(save_revision, _data_directory(request), kind, document, body.get("id"))
    except (ValueError, OSError, RuntimeError) as error:
        raise _translate(error) from error
