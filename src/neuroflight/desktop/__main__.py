"""Launch a private service on an OS-selected port. The parent owns both pipes."""
import asyncio
from datetime import date
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import sys


async def serve(dist: Path, handshake):
    from . import VERSION
    from .storage import Storage
    from .service import LocalSession, desktop_router, monitor
    from .developer import mount_developer
    from neuroflight.workbench.server import create_app
    import uvicorn

    if not dist.is_absolute() or not (dist / "index.html").is_file():
        raise RuntimeError("缺少桌面前端资源，请重新安装软件。")
    store = Storage.discover()
    store.prune()
    logging.basicConfig(filename=store.logs / f"desktop-{date.today()}.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    os.environ["NEUROFLIGHT_DATA_DIR"] = str(store.data)
    def configure(app):
        app.include_router(desktop_router(store))
        mount_developer(app, store)

    app = create_app(store.preferences.get("profile", "x500"), dist, store.data,
                     start_preview=False, configure=configure, background=lambda: monitor(store))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        token = secrets.token_urlsafe(32)
        app.add_middleware(LocalSession, origin=origin, token=token)
        server = uvicorn.Server(uvicorn.Config(app, ws="websockets-sansio", ws_max_size=4096,
            timeout_graceful_shutdown=3, log_level="warning", access_log=False))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("软件后台未就绪。")
            await asyncio.sleep(.02)
        logging.info("NeuroFlight %s ready", VERSION)
        print(json.dumps(dict(origin=origin, token=token, version=VERSION)), file=handshake, flush=True)
        handshake.close()
        def shutdown():
            server.should_exit = True
        loop = asyncio.get_running_loop()
        loop.add_reader(sys.stdin.fileno(), shutdown)
        try:
            await task
        finally:
            loop.remove_reader(sys.stdin.fileno())


if __name__ == "__main__":
    output = os.fdopen(os.dup(1), "w", encoding="utf8")
    os.dup2(2, 1)  # native libraries may print to stdout during import
    try:
        asyncio.run(serve(Path(sys.argv[1]), output))
    except Exception as error:
        if not output.closed:
            print(json.dumps({"error": str(error)}), file=output, flush=True)
        raise
