"""Explicitly selected local projects. Mounted only in the private desktop service."""
import asyncio
import contextlib
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import stat
import subprocess
import sys
import threading

from fastapi import APIRouter, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field

from .developer_pty import terminal
from .storage import Storage, document, write_json


MAX_FILE = 2 << 20
MAX_HOOK = 256 << 10
MAX_TERMINALS = 8
_DIR = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
_SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".local"}

_TEMPLATES = {
    "example.py": '''"""A short reproducible PyBullet DIRECT flight. No training is launched."""
import numpy as np
from neuroflight.sdk import run_episode
from hooks.position.hook import metrics, reward


def policy(observation):
    # Level initial attitude and vertical motion only.
    command = np.clip(0.4 * observation[2] - 0.25 * observation[9], -1.0, 1.0)
    return np.full(4, command, dtype=np.float32)


result = run_episode(
    policy, seed=42, reward=reward,
    options={"initial_position_m": [0, 0, 1], "target_position_m": [0, 0, 1.4]},
    metrics={"distance_m": lambda step: metrics(step)["distance_m"]},
)
print(result)
''',
    "hooks/position/hook.py": '''"""Choose position in Training Center to use this local hook."""
import numpy as np


def metrics(step):
    return {"distance_m": float(np.linalg.norm(step.next_observation[:3]))}


def reward(step):
    return step.reward - 0.01 * metrics(step)["distance_m"]
''',
    "environment.py": '''from neuroflight.sdk import make_env, YAW_PREVIEW

with make_env(goal_task_v2={"unified": {}}, reference_observation_version=YAW_PREVIEW) as env:
    obs, info = env.reset(seed=42)
    print("Observation:", env.observation_space, obs)
    print("Virtual motors:", env.action_space)
''',
    "README.md": """# NeuroFlight

- example.py — PyBullet DIRECT, offline policy / reward / metrics.
- environment.py — inspect the 32-input observation and action spaces.
- hooks/position/hook.py — edit a copy to add your own reward and metrics.
- Training Center lists saved hooks under hooks/<name>/hook.py.
""",
}


def _parts(path: str) -> list[str]:
    parts = path.split("/")
    if len(parts) > 48 or any(name in ("", ".", "..") or name in _SKIP or len(name.encode()) > 255
                              or not name.isprintable() for name in parts):
        raise ValueError("请使用项目内的相对路径。")
    return parts


@contextlib.contextmanager
def _folder(root, parts):
    # Use directory-relative syscalls, including the write/replace. Traversal
    # cannot follow symlinks swapped between path checks and I/O.
    fd = os.open(root, _DIR)
    try:
        for component in parts:
            child = os.open(component, _DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(folder, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    with os.fdopen(fd, "rb") as stream:
        meta = os.fstat(fd)
        if not stat.S_ISREG(meta.st_mode):
            raise ValueError("仅支持普通文本文件。")
        data = stream.read(MAX_FILE + 1)
        if len(data) > MAX_FILE or b"\0" in data:
            raise ValueError("请打开不超过 2 MiB 的 UTF-8 文本。")
        return data.decode("utf8"), sha256(data).hexdigest(), meta.st_mode & 0o777


def _write(parent, name, content, expected):
    data = content.encode("utf8")
    if len(data) > MAX_FILE or b"\0" in data:
        raise ValueError("请保存不超过 2 MiB 的 UTF-8 文本。")
    tmp = ".nf-" + secrets.token_hex(16)
    fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600, dir_fd=parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(fd)
        if expected is None:
            # A concurrently created file must never be overwritten.
            os.link(tmp, name, src_dir_fd=parent, dst_dir_fd=parent)
        else:
            _, current, mode = _read(parent, name)
            if current != expected:
                raise HTTPException(409, "文件已被其他程序修改，请保留草稿并重新打开。")
            os.chmod(tmp, mode, dir_fd=parent)
            os.replace(tmp, name, src_dir_fd=parent, dst_dir_fd=parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp, dir_fd=parent)
    return sha256(data).hexdigest()


def _choose():
    result = subprocess.run(["zenity", "--file-selection", "--directory", "--title=NeuroFlight · 打开项目"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, timeout=50)
    if result.returncode == 1:
        return None
    if result.returncode or not result.stdout.strip():
        raise ValueError("无法打开系统文件选择器。")
    return Path(result.stdout.rstrip("\n"))


class Layout(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tree: bool = True
    height: int = Field(default=226, ge=140, le=620)


class Developer:
    def __init__(self, store: Storage):
        self.lock = threading.RLock()
        self.home = store.data / "developer" / "projects"
        self.settings = store.config / "developer-project.json"
        self.layout_file = store.config / "developer-layout.json"
        self.layout = Layout()
        with contextlib.suppress(OSError, ValueError):
            self.layout = Layout.model_validate(document(self.layout_file))
        self.terminals = 0
        self.root = None
        self.project = None
        with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
            self.select(Path(document(self.settings)["path"]), remember=False)

    def select(self, root, *, remember=True):
        root = root.resolve(strict=True)
        if not root.is_dir() or root == Path("/") or root == Path.home():
            raise ValueError("请选择具体项目目录。")
        with self.lock:
            if remember:
                write_json(self.settings, {"path": str(root)})
            self.root, self.project = root, secrets.token_hex(16)

    def create(self, name):
        if len(_parts(name)) != 1 or not name.strip():
            raise ValueError("请填写项目名称。")
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder = self.home / name
        folder.mkdir(mode=0o700)
        for filename, template in _TEMPLATES.items():
            dest = folder / filename
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_text(template, encoding="utf8")
        self.select(folder)

    def current(self, project):
        if self.root is None or project != self.project:
            raise HTTPException(409, "项目已切换，请重新打开。")
        return self.root

    def interpreters(self):
        choices = {"bundled": sys.executable}
        if self.root:
            for name in (".venv", "venv"):
                python = self.root / name / "bin/python"
                if python.is_file() and os.access(python, os.X_OK):
                    choices[name] = str(python)
        return choices

    def status(self):
        with self.lock:
            return {"project": self.project, "path": str(self.root or ""),
                    "interpreters": self.interpreters(), "layout": self.layout.model_dump()}

    def hooks(self):
        with self.lock:
            if not self.root:
                return
            try:
                with _folder(self.root, ["hooks"]) as directory:
                    names = sorted(os.listdir(directory))
            except OSError:
                return
            for name in names:
                try:
                    _parts(name)
                    with _folder(self.root, ["hooks", name]) as directory:
                        sources = {}
                        total = 0
                        for file in sorted(os.listdir(directory)):
                            if file.endswith(".py"):
                                _parts(file)
                                source = _read(directory, file)[0]
                                total += len(source.encode())
                                if total > MAX_HOOK or len(sources) >= 32:
                                    raise ValueError
                                sources[file] = source
                        if "hook.py" in sources:
                            digest = sha256(json.dumps([self.project, name, sources]).encode()).hexdigest()
                            yield name, digest, sources
                except (OSError, ValueError):
                    continue

    def freeze_hook(self, hook_id: str) -> dict[str, str]:
        for _, digest, files in self.hooks():
            if digest == hook_id:
                return files
        raise ValueError("奖励或指标脚本已更新或项目已切换，请重新选择。")


class ProjectFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    project: str
    path: str = Field(max_length=4096)
    content: str = Field(max_length=MAX_FILE, default="")
    expected: str | None = Field(default=None, min_length=64, max_length=64)
    directory: bool = False


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str | None = Field(default=None, max_length=80)


@contextlib.contextmanager
def _errors():
    try:
        yield
    except FileExistsError as exc:
        raise HTTPException(409, "名称已存在。") from exc
    except UnicodeError as exc:
        raise HTTPException(422, "文件不是有效的 UTF-8 文本。") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(422, "无法访问项目，请检查路径、链接和权限。") from exc


def mount_developer(app: FastAPI, store: Storage):
    workspace = app.state.developer = Developer(store)
    router = APIRouter(prefix="/api/desktop")

    @router.get("/training-hooks")
    def hooks():
        return [{"name": name, "id": digest} for name, digest, _ in workspace.hooks()]

    @router.get("/developer")
    def status():
        return workspace.status()

    @router.post("/developer/layout")
    def layout(body: Layout):
        with _errors(), workspace.lock:
            write_json(workspace.layout_file, body.model_dump())
            workspace.layout = body
            return {"saved": True}

    @router.post("/developer/project")
    def project(body: Selection):
        with _errors():
            if body.name is None:
                root = _choose()
                if root is not None:
                    workspace.select(root)
            else:
                workspace.create(body.name)
            return workspace.status()

    @router.get("/developer/tree")
    def tree(project: str, path: str = ""):
        with _errors(), workspace.lock:
            with _folder(workspace.current(project), _parts(path) if path else []) as fd:
                result = []
                for name in os.listdir(fd):
                    if name in _SKIP or not name.isprintable():
                        continue
                    meta = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if stat.S_ISDIR(meta.st_mode) or stat.S_ISREG(meta.st_mode):
                        result.append({"name": name, "directory": stat.S_ISDIR(meta.st_mode)})
                return sorted(result, key=lambda x: (not x["directory"], x["name"].casefold()))

    @router.get("/developer/file")
    def read(project: str, path: str):
        with _errors(), workspace.lock:
            *folder, name = _parts(path)
            with _folder(workspace.current(project), folder) as fd:
                content, digest, _ = _read(fd, name)
                return {"content": content, "hash": digest}

    @router.post("/developer/file")
    def save(body: ProjectFile):
        with _errors(), workspace.lock:
            *folder, name = _parts(body.path)
            with _folder(workspace.current(body.project), folder) as fd:
                if body.directory:
                    os.mkdir(name, mode=0o700, dir_fd=fd)
                    return {"directory": True}
                return {"hash": _write(fd, name, body.content, body.expected)}

    @router.websocket("/developer/terminal")
    async def channel(ws: WebSocket):
        if ws.scope.get("neuroflight_protocol") != "nf-v1" or workspace.terminals >= MAX_TERMINALS:
            await ws.close(code=1008)
            return
        workspace.terminals += 1
        try:
            await ws.accept(subprotocol="nf-v1")
            request = await asyncio.wait_for(ws.receive_json(), timeout=8)
            if not isinstance(request, dict):
                raise ValueError
            with workspace.lock:
                root = workspace.current(request["project"])
                python = workspace.interpreters()[request["python"]]
                script = request.get("script")
                if script is not None:
                    *folder, name = _parts(script)
                    if not name.endswith(".py"):
                        raise ValueError
                    with _folder(root, folder) as fd:
                        if _read(fd, name)[1] != request["hash"]:
                            raise ValueError
            await terminal(ws, root, python, script, request["rows"], request["cols"])
            await ws.close()
        except WebSocketDisconnect:
            pass
        except (OSError, KeyError, ValueError, AttributeError, TypeError, HTTPException, TimeoutError):
            with contextlib.suppress(RuntimeError, WebSocketDisconnect):
                await ws.close(code=1008)
        finally:
            workspace.terminals -= 1

    app.include_router(router)
