from time import sleep

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from neuroflight.workbench.server import create_app


@pytest.fixture
def workbench(tmp_path):
    with TestClient(create_app(data_dir=tmp_path)) as client:
        yield client


def control(client, action, body=None):
    revision = client.get("/api/preview/session").json()["revision"]
    return client.post(f"/api/preview/{action}", json={"revision": revision, **(body or {})})


def latest(client):
    response = client.get("/api/preview/latest")
    assert response.status_code == 200
    return response.json()


def test_configuration_api_exports_validated_yaml_and_stores_revisions(workbench):
    client = workbench
    vehicle = client.get("/api/config/vehicle").json()["builtins"]["generic"]
    scene = client.get("/api/config/scene").json()["default"]
    pair = client.post("/api/config/validate-pair", json={"vehicle": vehicle, "scene": scene})
    assert pair.status_code == 200
    assert pair.json()["trim_thrusts_n"] == pytest.approx([2.45] * 4)
    exported = client.post("/api/config/vehicle/export", json={"config": vehicle})
    assert exported.status_code == 200 and exported.headers["content-type"].startswith("application/yaml")
    validation = client.post("/api/config/vehicle/validate", json={"yaml": exported.text})
    assert validation.json() == {"config": vehicle, "sha256": pair.json()["vehicle_sha256"]}
    first = client.post("/api/config/vehicle/save", json={"config": vehicle})
    assert first.status_code == 201
    identity = first.json()["id"]
    vehicle["name"] = "软件编辑机型"
    second = client.post("/api/config/vehicle/save", json={"config": vehicle, "id": identity})
    assert second.status_code == 201 and second.json()["revision"] == 2
    assert client.get(f"/api/config/vehicle/{identity}/1").json() == first.json()
    assert client.get(f"/api/config/vehicle/{identity}/2").json() == second.json()
    assert client.get(f"/api/config/vehicle/{identity}/3").status_code == 404
    immutable_export = client.get(f"/api/config/vehicle/{identity}/1/yaml")
    assert immutable_export.status_code == 200 and immutable_export.text == exported.text


def test_preview_control_freezes_and_resets_real_worker_without_waiting_for_subscriber(workbench):
    client = workbench
    controller = client.app.state.preview
    preview = controller.current
    before = latest(client)
    initial_revision = client.get("/api/preview/session").json()["revision"]
    with client.websocket_connect("/api/preview/stream") as slow:
        assert slow.receive_json()["session_id"] == before["session_id"]
        pause = control(client, "pause")
        assert pause.status_code == 200 and pause.json()["status"] == "paused"
        assert pause.json()["revision"] != initial_revision
        stale = client.post("/api/preview/resume", json={"revision": initial_revision})
        assert stale.status_code == 409
        frozen = latest(client)
        sleep(0.08)
        assert latest(client) == frozen

        old_vehicle, scene = pause.json()["vehicle"], pause.json()["scene"]
        rejected = control(client, "reset", {"scene": {**scene, "initial_position_m": [0, 0, 0]}})
        assert rejected.status_code == 422 and "地面接触" in rejected.json()["detail"]
        assert latest(client) == frozen

        vehicle = client.get("/api/config/vehicle").json()["builtins"]["generic"]
        assert vehicle["collision_template"] != old_vehicle["collision_template"]
        vehicle["rotors"][0]["max_speed_rad_s"] = 950
        scene.update(initial_position_m=[0.3, -0.15, 1.2], initial_rpy_rad=[0, 0, 0.5], motion="hover")
        reset = control(client, "reset", {"vehicle": vehicle, "scene": scene})
        assert reset.status_code == 200 and reset.json()["status"] == "paused"
        assert reset.json()["session_id"] != frozen["session_id"]
        assert reset.json()["initial_snapshot"]["tick"] == 0
        with pytest.raises(WebSocketDisconnect) as old_socket:
            slow.receive_json()
        assert old_socket.value.code == 1001
    assert not preview.alive
    replacement = controller.current

    with client.websocket_connect("/api/preview/stream") as connected:
        snapshot = connected.receive_json()
        assert snapshot["sequence"] == 1 and snapshot["tick"] == 0 and snapshot["sim_time_s"] == 0
        assert snapshot["position_world"] == pytest.approx([0.3, -0.15, 1.2])
        assert snapshot["collision_template"] == "generic"
        assert snapshot["rotor_max_speeds_rad_s"] == [950, 850, 850, 850]
        assert snapshot["rotor_positions_body_m"] == [item["position_m"] for item in vehicle["rotors"]]
        connected.send_json({"ack": snapshot["sequence"]})
        continued = control(client, "resume")
        assert continued.status_code == 200 and continued.json()["status"] == "running"
        assert connected.receive_json()["tick"] > 0
        stopped = control(client, "stop")
        assert stopped.status_code == 200 and stopped.json()["status"] == "stopped"
        with pytest.raises(WebSocketDisconnect) as closed:
            connected.receive_json()
        assert closed.value.code == 1001
    assert not replacement.alive and controller.current is None
    assert client.get("/api/preview/latest").status_code == 503
    assert control(client, "pause").status_code == 409
    started = control(client, "start")
    assert started.status_code == 200 and started.json()["vehicle"] == vehicle
    assert started.json()["initial_snapshot"]["tick"] == 0


def test_mutators_reject_non_local_origin_invalid_fields_and_oversized_requests(workbench):
    client = workbench
    invalid_origin = {"Origin": "https://example.invalid"}
    vehicle = client.get("/api/config/vehicle").json()["default"]
    assert client.post("/api/config/vehicle/save", headers=invalid_origin, json={"config": vehicle}).status_code == 403
    assert client.post("/api/preview/stop", headers=invalid_origin).status_code == 403
    assert client.post("/api/preview/reset", json={}).status_code == 422
    assert control(client, "reset", {"scene": None}).status_code == 422
    assert control(client, "reset", {"hardware": True}).status_code == 422
    assert client.post("/api/config/vehicle/validate", json={"yaml": "x" * (129 * 1024)}).status_code == 413
    assert client.get("/api/preview/session").json()["status"] == "running"
