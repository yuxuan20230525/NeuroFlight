"""本机工作站的 FastAPI 服务与独立仿真传输。"""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from neuroflight.configuration import ConfigurationError

from .config_api import json_object, router as config_router
from .preview import Preview, PreviewConflict, PreviewController
from .policy_preview import STAGES, best_candidate
from .preview_catalog import catalog
import sqlite3


MAX_SEND_HZ = 20
ACK_TIMEOUT_S = 10


def allowed_origin(origin: str | None) -> bool:
    if origin is None:
        return True
    try:
        url = urlsplit(origin)
        return url.scheme in ("http", "https") and url.hostname in ("127.0.0.1", "localhost", "::1")
    except ValueError:
        return False


async def _read_ack(socket: WebSocket, preview: Preview) -> str | None:
    incoming = asyncio.create_task(socket.receive_text())
    changed = asyncio.create_task(preview.replaced.wait())
    tasks = (incoming, changed)
    try:
        done, _ = await asyncio.wait(tasks, timeout=ACK_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED)
        if changed in done:
            return None
        if incoming not in done:
            raise TimeoutError
        return incoming.result()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def create_app(profile: str = "x500", dist: Path | None = None, data_dir: Path | None = None, *,
               start_preview: bool = True, desktop_store=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        controller = PreviewController(profile, data_dir)
        app.state.preview = controller
        monitor_task = None
        try:
            if desktop_store:
                from neuroflight.desktop.service import monitor
                monitor_task = asyncio.create_task(monitor(desktop_store))
            if start_preview:
                await controller.change("start")
            yield
        finally:
            if monitor_task:
                monitor_task.cancel()
                await asyncio.gather(monitor_task, return_exceptions=True)
            await controller.close()

    app = FastAPI(title="NeuroFlight 仿真工作站", lifespan=lifespan,
                  openapi_url=None, docs_url=None, redoc_url=None)
    app.state.data_directory_override = data_dir
    app.include_router(config_router)
    if desktop_store:
        from neuroflight.desktop.service import desktop_router
        app.include_router(desktop_router(desktop_store))

    from .training_api import router as training_router

    app.include_router(training_router)
    from .training_timeline import router as timeline_router

    app.include_router(timeline_router)

    @app.get("/api/preview/models")
    def preview_models():
        try:
            return catalog(data_dir)
        except (ValueError, OSError, sqlite3.Error, RuntimeError) as error:
            raise HTTPException(503, "暂时无法读取仿真模型目录。") from error

    @app.get("/api/preview/best")
    def available_model():
        try:
            candidate = best_candidate(data_dir)
            return {"model": candidate.describe() if candidate else None}
        except (ValueError, OSError, sqlite3.Error, RuntimeError) as error:
            raise HTTPException(503, "无法读取已评估的模型。") from error

    @app.get("/api/preview/session")
    async def preview_status():
        return app.state.preview.status()

    @app.post("/api/preview/{action}")
    async def control_preview(action: str, request: Request):
        body = await json_object(request)
        if action not in ("start", "reset", "pause", "resume", "stop"):
            raise HTTPException(404, "未知预览操作。")
        revision = body.pop("revision", None)
        if not isinstance(revision, str) or len(revision) != 32:
            raise HTTPException(422, "请提交当前预览版本。")
        if action in ("start", "reset"):
            if body.get("source") in ("trajectory", "best"):
                allowed = {"source", "stage", "selection", "seed", "reuse_model"}
                if body["source"] == "trajectory":
                    allowed.update(("run_id", "route", "preset"))
                if (body.keys() - allowed or body.get("stage", "C") not in STAGES
                        or body.get("selection", "best") not in ("latest", "best")
                        or type(body.get("reuse_model", False)) is not bool
                        or "route" in body and not isinstance(body["route"], dict)
                        or "run_id" in body and not isinstance(body["run_id"], str)
                        or "preset" in body and not isinstance(body["preset"], str)):
                    raise HTTPException(422, "请指定有效的模型、航线和课程阶段。")
                if "seed" in body and (type(body["seed"]) is not int or not 0 <= body["seed"] < 2**32):
                    raise HTTPException(422, "冻结测试种子须为 0 至 4294967295 的整数。")
            elif (body.get("source", "trim") != "trim" or body.keys() - {"vehicle", "scene", "source"}
                  or any(not isinstance(value, dict) for key, value in body.items() if key != "source")):
                raise HTTPException(422, "请提交机型或场景配置对象。")
        elif body:
            raise HTTPException(422, "此预览操作不接收配置。")
        try:
            return await app.state.preview.change(action, revision=revision, **body)
        except (ConfigurationError, ValueError) as error:
            raise HTTPException(422, str(error)) from error
        except PreviewConflict as error:
            raise HTTPException(409, str(error)) from error
        except (OSError, RuntimeError) as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/api/preview/latest")
    async def latest():
        preview = app.state.preview.current
        if preview is not None:
            frame = preview.latest()
            if frame is not None:
                return frame
        raise HTTPException(status_code=503, detail="暂时无法取得仿真状态。")

    @app.websocket("/api/preview/stream")
    async def stream(socket: WebSocket):
        if not allowed_origin(socket.headers.get("origin")):
            await socket.close(code=1008, reason="只允许本机工作站访问。")
            return
        await socket.accept(subprotocol=socket.scope.get("neuroflight_protocol"))
        preview = app.state.preview.current
        if preview is None:
            await socket.close(code=1001, reason="仿真预览已停止。")
            return
        loop = asyncio.get_running_loop()
        last_sent = 0
        send_after = 0.0
        try:
            while preview.alive and not preview.replaced.is_set():
                await asyncio.sleep(max(0, send_after - loop.time()))
                if preview.replaced.is_set():
                    break
                frame = preview.latest()
                if frame is None or frame["sequence"] == last_sent:
                    await asyncio.sleep(0.01)
                    continue
                last_sent = frame["sequence"]
                send_after = loop.time() + 1.0 / MAX_SEND_HZ
                await socket.send_json(frame)
                try:
                    raw = await _read_ack(socket, preview)
                    if raw is None:
                        break
                    ack = json.loads(raw)
                except TimeoutError:
                    await socket.close(code=1001, reason="等待状态确认超时。")
                    return
                except (KeyError, json.JSONDecodeError, RecursionError):
                    ack = None
                if (not isinstance(ack, dict) or ack.keys() != {"ack"}
                        or type(ack["ack"]) is not int or ack["ack"] != last_sent):
                    await socket.close(code=1008, reason="状态确认格式无效。")
                    return
            await socket.close(code=1001 if preview.replaced.is_set() else 1011, reason="仿真预览会话已结束。")
        except (WebSocketDisconnect, OSError):
            return

    if dist is not None:
        @app.get("/")
        @app.get("/index.html")
        async def workbench_index():
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

        app.mount("/", StaticFiles(directory=dist, html=True), name="workbench")
    return app
