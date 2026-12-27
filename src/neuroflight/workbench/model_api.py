"""Select a managed PPO artifact by ID; never accept a path or source code."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Literal
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from neuroflight.training.manager import experiment_registry
from neuroflight.training.registry import ExperimentConflict, ExperimentMissing
from .config_api import json_object

router = APIRouter(prefix="/api/models")
_busy = Lock()


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    run_id: str = Field(pattern=r"^[0-9]{8}T[0-9]{6}Z-ppo-[a-f0-9]{10}$")
    checkpoint_id: str | None = Field(default=None, pattern=r"^[0-9]{8,12}-[0-9]{12}$")


class Export(Selection):
    kind: Literal["config", "actor", "resume", "development"]


def _produce(data_dir, choice, verify):
    if not _busy.acquire(blocking=False):
        raise HTTPException(409, "已有导出或推理验证正在进行。")
    try:
        registry = experiment_registry(data_dir)
        config = registry.run_config(choice.run_id)
        if config.get("algo") != "ppo":
            raise ValueError("请选择有冻结配置的 PPO 实验。")
        kind = "development" if verify else choice.kind
        if kind != "config" and not choice.checkpoint_id:
            raise ValueError("请指定待验证的检查点。")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        frozen = json.dumps(config, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
        digest = sha256(frozen.encode()).hexdigest()
        # Restoration sets global RNG state in SB3. Keep it outside the workbench process.
        with TemporaryDirectory(prefix=".export-", dir=registry.root) as tmp:
            folder = Path(tmp) / "pack"
            command = [sys.executable, "-I", "-B", "-m", "neuroflight.model_export",
                       str(registry.run_path(choice.run_id)), choice.checkpoint_id or "-", str(folder),
                       "--kind", kind, "--config-sha256", digest]
            proc = subprocess.run(command + (["--verify"] if verify else []), env=env, cwd=tmp,
                                  capture_output=True, timeout=185)
            if proc.returncode:
                last = proc.stderr.decode(errors="replace").strip().split("\n")[-1]
                detail = last.removeprefix("NeuroFlight: ") if last.startswith("NeuroFlight: ") else "模型无法导出，请检查文件和运行环境。"
                raise ValueError(detail[:600])
            if verify:
                return json.loads((folder / "verification.json").read_text())
            data = BytesIO()
            with ZipFile(data, "w", compression=ZIP_DEFLATED) as archive:
                for entry in sorted(folder.rglob("*")):
                    if entry.is_file() and not entry.is_symlink():
                        archive.write(entry, entry.relative_to(folder))
            name = f"NeuroFlight-{choice.run_id}-{kind}-{choice.checkpoint_id or 'config'}.zip"
            return Response(data.getvalue(), media_type="application/zip",
                            headers={"Content-Disposition": f'attachment; filename="{name}"',
                                     "Cache-Control": "no-store"})
    except ExperimentMissing as error:
        raise HTTPException(404, str(error)) from error
    except ExperimentConflict as error:
        raise HTTPException(409, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except subprocess.TimeoutExpired as error:
        raise HTTPException(504, "模型导出或验证超时。") from error
    except (OSError, sqlite3.Error, RuntimeError) as error:
        raise HTTPException(503, "暂时无法读取或打包模型。") from error
    finally:
        _busy.release()


async def _handle(request, verify):
    try:
        choice = (Selection if verify else Export).model_validate(await json_object(request))
    except ValidationError as exc:
        raise HTTPException(422, "实验编号、检查点或导出类型无效。") from exc
    return await run_in_threadpool(_produce, request.app.state.data_directory_override, choice, verify)


@router.post("/export")
async def export(request: Request):
    return await _handle(request, False)


@router.post("/verify")
async def verify(request: Request):
    return await _handle(request, True)
