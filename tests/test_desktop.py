"""Packaged host boundary tests. No network, installed user data or training required."""
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from neuroflight.desktop import VERSION, updates
from neuroflight.desktop.storage import Storage
from neuroflight.desktop.service import LocalSession, desktop_router, diagnostics
from neuroflight.workbench.server import create_app


@pytest.fixture
def storage(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("NEUROFLIGHT_DATA_DIR", str(tmp_path / "experiments"))
    return Storage.discover()


def test_storage_independent_of_launch_path(storage, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    storage.save(dict(profile="generic", autoUpdate=False, autostart=True, seed=32))
    assert Storage.discover().preferences["seed"] == 32
    entry = storage.config.parent / "autostart/neuroflight.desktop"
    assert "Exec=neuroflight-desktop" in entry.read_text()
    storage.save(dict(autostart=False))
    assert not entry.exists()
    with pytest.raises(ValueError):
        storage.save({"autostart": "on"})
    assert not (tmp_path / "runs").exists()


def test_missing_required_disk_is_not_a_new_database(storage, tmp_path, monkeypatch):
    # Tests may run on the real mounted data disk. Simulate a missing mount explicitly.
    monkeypatch.setattr(type(tmp_path), "is_mount", lambda self: False)
    disk = tmp_path / "unmounted"
    with pytest.raises(RuntimeError, match="挂载"):
        Storage(storage.config, storage.logs, disk, True).check()
    assert not disk.exists()


def test_desktop_session_controls_http_and_websocket(storage):
    app = create_app(data_dir=storage.data, start_preview=False)
    app.include_router(desktop_router(storage))
    origin, token = "http://127.0.0.1:34567", "session-nonce"
    app.add_middleware(LocalSession, origin=origin, token=token)
    with TestClient(app, base_url=origin) as client:
        assert client.get("/api/desktop/info").status_code == 403
        headers = {"X-NeuroFlight-Session": token, "origin": origin}
        assert client.get("/api/desktop/info", headers=headers).json()["version"] == VERSION
        assert client.get("/api/desktop/info", headers={**headers, "origin":"http://localhost:3301"}).status_code == 403
        assert client.get("/api/preview/session", headers=headers).json()["status"] == "stopped"
        assert client.post("/api/desktop/preferences", headers=headers, json={"theme":"dark"}).status_code == 200
        assert storage.preferences["theme"] == "dark"
        assert client.post("/api/desktop/action", headers=headers, json={"action":"shell"}).status_code == 422
        assert client.get("/api/training/unified/defaults?check_source=true",
                          headers=headers).json()["reference_observation"]["unavailable_reason"]
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("ws://127.0.0.1:34567/api/preview/stream", headers={"origin":origin}):
                pass
        with client.websocket_connect("ws://127.0.0.1:34567/api/preview/stream", headers={"origin":origin},
                                      subprotocols=["nf-v1",token]) as ws:
            assert ws.accepted_subprotocol == "nf-v1"
    with TestClient(create_app(data_dir=storage.data, start_preview=False)) as browser:
        assert browser.get("/api/desktop/info").status_code == 404


def test_diagnostics_does_not_collect_models_or_config(storage):
    (storage.logs / "desktop-2026.log").write_text("app online")
    (storage.data / "model.zip").write_bytes(b"private")
    with ZipFile(diagnostics(storage)) as bundle:
        assert set(bundle.namelist()) == {"info.json", "desktop-2026.log"}


def test_update_check_and_rejection_of_invalid_signature():
    with patch.object(updates, "fetch", return_value=b'{"tag_name":"v1.2.0"}'):
        assert updates.latest()["update"] == "1.2.0"
    with patch.object(updates, "fetch", return_value=b'{"tag_name":"v0.99.0"}'):
        assert "update" not in updates.latest()
    with pytest.raises(ValueError, match="签名"):
        updates.verified_manifest(b"{}", b"bad", "1.2.0")
    for text in ("1.2.3/shell", "1.02.3", "1.2.3-beta", "foo"):
        with pytest.raises(ValueError):
            updates.version(text)
