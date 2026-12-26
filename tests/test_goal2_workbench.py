import json
import socket
from threading import Thread
from time import monotonic, sleep
from urllib.request import urlopen

import pytest
import uvicorn
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from neuroflight.workbench.server import create_app


@pytest.fixture(scope="module")
def preview_urls(tmp_path_factory):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        server = uvicorn.Server(uvicorn.Config(
            create_app(data_dir=tmp_path_factory.mktemp("preview")), ws="websockets-sansio", log_level="error",
            timeout_graceful_shutdown=2,
        ))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 10
            while not server.started and thread.is_alive() and monotonic() < deadline:
                sleep(0.02)
            assert server.started, "本机预览服务未启动"
            yield f"http://{host}:{port}/api/preview/latest", f"ws://{host}:{port}/api/preview/stream"
        finally:
            server.should_exit = True
            thread.join(timeout=8)
            assert not thread.is_alive(), "预览服务退出超时"


def read_latest(http_url):
    with urlopen(http_url, timeout=3) as response:
        return json.load(response)


def receive_frame(connection):
    return json.loads(connection.recv(timeout=3))


def acknowledge(connection, frame):
    connection.send(json.dumps({"ack": frame["sequence"]}))


def test_preview_uses_real_fixed_step_and_skips_old_frames(preview_urls):
    http_url, ws_url = preview_urls
    with connect(ws_url, proxy=None) as slow, connect(ws_url, proxy=None) as fast:
        initial = receive_frame(slow)
        assert initial["schema_version"] == 1
        assert initial["profile"] == "x500"
        assert len(initial["orientation_xyzw"]) == 4
        assert len(initial["rotor_speeds_rad_s"]) == 4
        assert initial["sim_time_s"] == pytest.approx(initial["tick"] * 0.004)
        quick = receive_frame(fast)
        assert quick["session_id"] == initial["session_id"]

        # This client confirms each message while the other leaves its first sample unacknowledged.
        since = monotonic()
        for _ in range(5):
            acknowledge(fast, quick)
            previous, quick = quick, receive_frame(fast)
            assert quick["tick"] > previous["tick"]
        assert monotonic() - since >= 0.20
        with pytest.raises(TimeoutError):
            slow.recv(timeout=0.08)

        current = read_latest(http_url)
        assert current["tick"] > initial["tick"] + 20
        acknowledge(slow, initial)
        skipped = receive_frame(slow)
        assert skipped["sequence"] >= current["sequence"]
    # Physics advances when there are no connections as well.
    sleep(0.12)
    assert read_latest(http_url)["tick"] > skipped["tick"] + 10

    with connect(ws_url, proxy=None) as client:
        first = receive_frame(client)
        frame = first
        assert "policy" not in first
        # Without a reviewed checkpoint the worker applies only steady trim.
        while frame["tick"] < first["tick"] + 180:
            acknowledge(client, frame)
            frame = receive_frame(client)
        assert frame["position_world"] == pytest.approx(first["position_world"], abs=1e-7)
        assert frame["rotor_speeds_rad_s"] == pytest.approx(first["rotor_speeds_rad_s"])


def test_stream_accepts_only_local_origins_and_transport_ack(preview_urls):
    _, ws_url = preview_urls
    with pytest.raises(InvalidStatus) as rejected:
        connect(ws_url, proxy=None, origin="https://example.invalid")
    assert rejected.value.response.status_code == 403

    with connect(ws_url, proxy=None, origin="http://localhost:5173") as client:
        receive_frame(client)
        client.send('{"command":"move"}')
        with pytest.raises(ConnectionClosed) as invalid:
            client.recv(timeout=2)
        assert invalid.value.rcvd.code == 1008
