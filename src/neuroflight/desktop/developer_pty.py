"""Local desktop PTY transport. The child owns a new session and controlling tty."""
import asyncio
import contextlib
import errno
import os
from pathlib import Path
import signal
import subprocess
import sys
import termios

from fastapi import WebSocket, WebSocketDisconnect


# preexec_fn is unsafe inside a threaded API service. Run the short setup in a
# separate interpreter, replacing that process once the tty belongs to it.
_ATTACH = """
import fcntl, os, sys, termios
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
os.execv(sys.argv[1], sys.argv[1:])
"""


def _groups(session: int) -> set[int]:
    # Shell job control can put foreground and background jobs into different
    # groups. Do not follow independent sessions (including managed trainers).
    groups = set()
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            with contextlib.suppress(OSError, ValueError, IndexError):
                fields = (entry / "stat").read_bytes().rsplit(b") ", 1)[1].split()
                if int(fields[3]) == session:
                    groups.add(int(fields[2]))
    return groups


def _terminate(child: subprocess.Popen) -> None:
    for sig in (signal.SIGHUP, signal.SIGKILL):
        for group in _groups(child.pid):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, sig)
        if sig == signal.SIGHUP:
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=.3)
    child.wait(timeout=1)


async def _ready(fd: int, *, writing=False):
    loop = asyncio.get_running_loop()
    waiter = loop.create_future()
    add, remove = (loop.add_writer, loop.remove_writer) if writing else (loop.add_reader, loop.remove_reader)
    def wake():
        if not waiter.done():
            waiter.set_result(None)
    add(fd, wake)
    try:
        await waiter
    finally:
        remove(fd)


async def _output(ws: WebSocket, fd: int):
    while True:
        await _ready(fd)
        try:
            block = os.read(fd, 8192)
        except BlockingIOError:
            continue
        except OSError as error:
            if error.errno == errno.EIO:  # slave has closed
                return
            raise
        if not block:
            return
        await ws.send_bytes(block)


def size(fd, rows, cols):
    if not (type(rows) is int and type(cols) is int and 1 <= rows <= 1024 and 1 <= cols <= 2048):
        raise ValueError("终端尺寸无效。")
    termios.tcsetwinsize(fd, (rows, cols))


async def _input(ws: WebSocket, fd: int):
    while True:
        packet = await ws.receive_json()
        if not isinstance(packet, dict):
            raise ValueError
        if packet.keys() == {"rows", "cols"}:
            size(fd, packet["rows"], packet["cols"])
        elif packet.keys() == {"input"} and isinstance(packet["input"], str):
            block = packet["input"].encode("utf8")
            while block:
                try:
                    block = block[os.write(fd, block):]
                except BlockingIOError:
                    await _ready(fd, writing=True)
        else:
            raise ValueError


async def terminal(ws: WebSocket, cwd: Path, python: str, script: str | None, rows: int, cols: int):
    command = ([python, "-B", "-s", "-E", "-u", str(cwd / script)] if script else
               ["/bin/bash", "--noprofile", "--norc", "-i"])
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "BASH_ENV", "ENV"):
        env.pop(key, None)
    env.update(TERM="xterm-256color", COLORTERM="truecolor", NEUROFLIGHT_PYTHON=python,
               PATH=f"{Path(python).parent}:{env.get('PATH', os.defpath)}",
               PS1=r"\[\e[35m\]NeuroFlight\[\e[0m\] \w \$ ",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    fd, slave = os.openpty()
    child = None
    tasks = []
    try:
        try:
            size(slave, rows, cols)
            child = subprocess.Popen([sys.executable, "-I", "-S", "-c", _ATTACH, *command],
                                     cwd=cwd, stdin=slave, stdout=slave, stderr=slave,
                                     env=env, start_new_session=True)
        finally:
            os.close(slave)
        os.set_blocking(fd, False)
        tasks = [asyncio.create_task(_output(ws, fd)), asyncio.create_task(_input(ws, fd))]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        try:
            status = await asyncio.to_thread(child.wait, .5)
        except subprocess.TimeoutExpired:
            status = None
        await ws.send_json({"exit": status})
    except WebSocketDisconnect:
        return
    finally:
        for task in tasks:
            task.cancel()
        os.close(fd)
        if child is not None:
            await asyncio.shield(asyncio.to_thread(_terminate, child))
        await asyncio.gather(*tasks, return_exceptions=True)
