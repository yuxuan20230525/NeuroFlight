"""Desktop-only integration. Browser and CLI services do not expose host actions."""

import asyncio
from contextlib import closing, suppress
import json
import logging
import platform
from pathlib import Path
import secrets
import shutil
import sqlite3
import subprocess
from time import time
from zipfile import ZipFile, ZIP_DEFLATED

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import JSONResponse

from neuroflight.training.artifacts import runtime_versions, write_json
from neuroflight.training.slots import training_slot, TrainingBusy
from neuroflight.workbench.config_api import json_object
from . import REPOSITORY, VERSION, updates
from .storage import Storage, document

log = logging.getLogger("neuroflight.desktop")


class LocalSession:
    """Authorize API and WS separately, without cookies shared across localhost ports."""
    def __init__(self, app, origin, token):
        self.app, self.origin, self.token = app, origin, token.encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = dict(scope["headers"])
            valid = headers.get(b"host") == self.origin[7:].encode()
            if scope["type"] == "websocket":
                protocols = scope["subprotocols"]
                if (not valid or headers.get(b"origin") != self.origin.encode() or
                        len(protocols) != 2 or protocols[0] != "nf-v1" or
                        not secrets.compare_digest(protocols[1].encode(), self.token)):
                    await send({"type": "websocket.close", "code": 1008})
                    return
                scope["neuroflight_protocol"] = "nf-v1"
            elif not valid or (scope["path"].startswith("/api/") and (
                    headers.get(b"origin", self.origin.encode()) != self.origin.encode() or
                    not secrets.compare_digest(headers.get(b"x-neuroflight-session", b""), self.token))):
                await JSONResponse({"detail": "桌面会话无效。"}, 403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def open_item(location):
    subprocess.Popen(["xdg-open", str(location)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def notify(message):
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(["notify-send", "-a", "NeuroFlight", "NeuroFlight", message],
                       check=False, timeout=4)


def diagnostics(store: Storage):
    path = store.logs / f"diagnostics-{int(time())}.zip"
    report = {"version": VERSION, "dependencies": runtime_versions(), "platform": platform.system(),
              "arch": platform.machine(), "free_bytes": shutil.disk_usage(store.data).free}
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("info.json", json.dumps(report, indent=2))
        for file in sorted(store.logs.glob("desktop-*.log"))[-3:]:
            if file.is_symlink() or not file.is_file():
                continue
            with file.open("rb") as handle:
                handle.seek(max(0, file.stat().st_size - 65536))
                lines = handle.read().decode("utf8", errors="replace")
            archive.writestr(file.name, lines.replace(str(Path.home()), "~").replace(str(store.data), "<data>"))
    return path


def statuses(root):
    db = root / "experiments.sqlite3"
    if not db.is_file():
        return {}
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=1)) as conn:
        return dict(conn.execute("SELECT id,status FROM runs ORDER BY updated_at DESC LIMIT 20"))


def periodic(store, previous, warned):
    pref = store.preferences
    states = statuses(store.data)
    events = {"completed": ("notifyCompleted", "已完成"), "paused": ("notifyPaused", "已暂停"),
              "failed": ("notifyFailed", "失败"), "interrupted": ("notifyFailed", "中断")}
    for run, status in states.items():
        if previous and previous.get(run) in ("starting", "running", "pausing", "stopping") and status in events:
            flag, label = events[status]
            if pref.get(flag, True):
                notify(f"训练{label} · {run}")
    low = shutil.disk_usage(store.data).free < 2**30
    if low and not warned and pref.get("notifyStorage", True):
        notify("实验盘剩余空间不足 1 GiB。")
    return states, low


def check_once(store):
    stamp = store.config / "last-update.json"
    if store.preferences.get("autoUpdate", True) and time() - document(stamp).get("time", 0) >= 86400:
        write_json(stamp, {"time": time()})
        result = updates.latest()
        if "update" in result:
            notify(result["message"])


async def monitor(store):
    previous, warned, counter = {}, False, 0
    while True:
        try:
            previous, warned = await asyncio.to_thread(periodic, store, previous, warned)
            if counter % 1800 == 0:
                await asyncio.to_thread(check_once, store)
        except Exception as error:
            log.warning("后台检查未完成 %s", type(error).__name__)
        counter += 1
        await asyncio.sleep(2)


def desktop_router(store):
    router = APIRouter(prefix="/api/desktop")
    lock = asyncio.Lock()
    pending = set()
    selected = None

    @router.get("/info")
    def info():
        return dict(version=VERSION, desktop=True, data_dir=str(store.data), log_dir=str(store.logs),
                    free_bytes=shutil.disk_usage(store.data).free, preferences=store.preferences,
                    repository=f"https://github.com/{REPOSITORY}")

    @router.post("/preferences")
    async def preferences(request: Request):
        values = await json_object(request)
        async with lock:
            try:
                await asyncio.to_thread(store.save, values)
            except (ValueError, OSError) as exc:
                raise HTTPException(422, "无法保存设置，请检查参数和目录权限。") from exc
        return {"saved": True}

    def install(tag):
        try:
            package = updates.download(tag)
            with training_slot():
                open_item(package)
            notify("已验证安装包，请在系统安装器确认安装。")
        except TrainingBusy:
            notify("训练仍在进行，安装已延后。请在训练停止后重新点击安装。")
        except Exception as exc:
            log.warning("更新失败 %s", type(exc).__name__)
            notify("更新失败，未安装新版本。请检查网络及签名。")

    @router.post("/action")
    async def action(request: Request):
        nonlocal selected
        payload = await json_object(request)
        command = payload.get("action")
        try:
            if command == "diagnostics":
                path = await asyncio.to_thread(diagnostics, store)
                open_item(store.logs)
                return {"message": "已保存 " + path.name}
            if command == "check-update":
                result = await asyncio.to_thread(updates.latest)
                selected = result.get("update")
                return result
            if command == "install-update" and selected:
                if pending:
                    raise HTTPException(409, "已在下载。")
                task = asyncio.create_task(asyncio.to_thread(install, selected))
                pending.add(task)
                task.add_done_callback(pending.discard)
                return {"message": "正在下载并验证安装包，完成前请保持软件打开。"}
            paths = {"open-repository": f"https://github.com/{REPOSITORY}",
                     "open-data": store.data, "open-logs": store.logs}
            if isinstance(command, str) and command in paths:
                open_item(paths[command])
                return {"message": "已请求系统打开。"}
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(503, "操作失败，请检查网络或系统服务。") from exc
        raise HTTPException(422, "不支持的桌面操作。")

    return router
