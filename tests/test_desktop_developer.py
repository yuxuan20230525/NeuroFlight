"""Use isolated projects and actual Linux PTYs, never the user's terminal or worktree."""
import json
import os
from pathlib import Path
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from neuroflight.desktop.developer import mount_developer
from neuroflight.desktop.storage import Storage
from neuroflight.desktop.service import LocalSession


ORIGIN = "http://127.0.0.1:31100"
TOKEN = "test-only"
API = "/api/desktop/developer"
CHANNEL = "ws://127.0.0.1:31100" + API + "/terminal"


@pytest.fixture
def workspace(tmp_path):
    app = FastAPI()
    storage = Storage(tmp_path, tmp_path, tmp_path, False)
    mount_developer(app, storage)
    app.add_middleware(LocalSession, origin=ORIGIN, token=TOKEN)
    with TestClient(app, base_url=ORIGIN) as client:
        assert client.get(API).status_code == 403
        client.headers.update({"origin": ORIGIN, "X-NeuroFlight-Session": TOKEN})
        assert client.get(API).json()["project"] is None
        created = client.post(API + "/project", json={"name": "小型测试"}).json()
        yield client, app.state.developer, created["project"], Path(created["path"])


def test_project_boundaries_permissions_and_atomic_save(workspace, tmp_path):
    client, dev, project, root = workspace
    assert client.post(API + "/project", json={"name": "../elsewhere"}).status_code == 422
    assert client.post(API + "/project", json={"name": root.name}).status_code == 409
    assert client.get(API + "/tree", params={"project": project}).json()[0]["name"] == "hooks"
    query = {"project": project, "path": "example.py"}
    existing = client.get(API + "/file", params=query).json()
    assert "run_episode" in existing["content"]
    link = root / "external"
    link.symlink_to(tmp_path)
    for name in ("../x.py", "/tmp/y.py", "external/z.py", "x/../z.py", ".git/config"):
        assert client.post(API + "/file", json={"project": project, "path": name, "content":"a"}).status_code == 422
    assert not (tmp_path / "z.py").exists()
    assert client.post(API + "/file", json={**query, "content":"x"}).status_code == 409
    saved = client.post(API + "/file", json={**query, "content":"x", "expected":existing["hash"]})
    assert saved.status_code == 200
    assert (root / "example.py").read_text() == "x"
    assert client.post(API + "/file", json={**query, "expected":existing["hash"]}).status_code == 409
    assert client.post(API + "/file", json={"project": project, "path":"empty", "directory": True}).is_success
    assert (root / "empty").is_dir()
    dev.select(tmp_path)
    assert client.get(API + "/file", params=query).status_code == 409


def test_hook_approval_stales_on_source_change(workspace):
    client, dev, project, root = workspace
    hook = client.get("/api/desktop/training-hooks").json()[0]
    assert hook["name"] == "position"
    snapshot = dev.freeze_hook(hook["id"])
    assert "def reward(" in snapshot["hook.py"]
    (root / "hooks/position/lib.py").write_text("value=7")
    with pytest.raises(ValueError, match="更新"):
        dev.freeze_hook(hook["id"])
    current = client.get("/api/desktop/training-hooks").json()[0]
    assert dev.freeze_hook(current["id"])["lib.py"] == "value=7"


def _channel(client):
    return client.websocket_connect(CHANNEL, subprotocols=["nf-v1",TOKEN])


def _until_exit(ws):
    data = b""
    while True:
        frame = ws.receive()
        if "bytes" in frame:
            data += frame["bytes"]
        else:
            assert json.loads(frame["text"])["exit"] == 0
            return data


def test_pty_real_shell_resize_and_script(workspace):
    client, dev, project, root = workspace
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(CHANNEL, subprotocols=["nf-v1", "other"]):
            pass
    launch = dict(project=project, python="bundled", cols=90, rows=22)
    with _channel(client) as ws:
        ws.send_json(launch)
        ws.send_json({"rows":25, "cols":112})
        ws.send_json({"input":"stty size; printf '\\nhello=%s\\n' $((3+5)); exit 0\n"})
        data = _until_exit(ws)
        assert b"25 112" in data and b"hello=8" in data
    script = "check.py"
    wr = client.post(API + "/file", json={"project":project, "path":script, "content":
                      "import sys; print('PTY',sys.stdin.isatty(),sys.stdout.isatty())"}).json()
    with _channel(client) as ws:
        ws.send_json({**launch, "script":script, "hash":wr["hash"]})
        assert b"PTY True True" in _until_exit(ws)
    with _channel(client) as ws:
        ws.send_json({**launch, "script":script, "hash":"wrong"})
        assert ws.receive()["code"] == 1008


def test_terminal_shutdown_reaps_running_script(workspace):
    client, dev, project, root = workspace
    script = "hold.py"
    wr = client.post(API + "/file", json={"project": project, "path":script, "content":
                     "import time, os; print(os.getpid()); time.sleep(20)"}).json()
    with _channel(client) as ws:
        ws.send_json(dict(project=project, python="bundled", cols=80, rows=20, script=script, hash=wr["hash"]))
        pid = int(ws.receive_bytes().strip())
    for _ in range(40):
        if not Path(f"/proc/{pid}").exists():
            break
        time.sleep(.05)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_layout_survives_a_new_desktop_port(workspace, tmp_path):
    client, dev, _, root = workspace
    expected = {"height": 305, "tree": False}
    assert client.post(API + "/layout", json=expected).is_success
    assert client.post(API + "/layout", json={"height":-1}).status_code == 422
    other = FastAPI()
    mount_developer(other, Storage(tmp_path, tmp_path, tmp_path, False))
    saved = other.state.developer.status()
    assert saved["layout"] == expected
    assert saved["path"] == str(root)
    assert saved["project"] != dev.project
