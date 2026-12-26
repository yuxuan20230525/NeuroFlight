"""File operations for removing a registry-owned run on the same Linux mount."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import stat


_SAFE_RUN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
_OPEN_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_OPEN_MEMBER = os.O_PATH | os.O_NOFOLLOW


@contextmanager
def _opened(path, flags, *, directory=None, mode=0o600):
    fd = os.open(path, flags, mode=mode, dir_fd=directory)
    try:
        yield fd
    finally:
        os.close(fd)


def _mount_id(fd: int) -> str:
    for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines():
        if line.startswith("mnt_id:"):
            return line.split(None, 1)[1]
    raise ValueError("无法核实实验文件所在的挂载点。")


def _ownership(fd: int, device: int, mount: str, label: str):
    info = os.fstat(fd)
    if info.st_uid != os.getuid() or info.st_dev != device or _mount_id(fd) != mount:
        raise ValueError(f"实验路径归属或挂载点不符：{label}。")
    return info


@contextmanager
def locked_experiments(root: Path, run_id: str):
    if not _SAFE_RUN_ID.fullmatch(run_id):
        raise ValueError("实验目录标识不符合安全清理规则。")
    with _opened(root, _OPEN_DIR) as data:
        device, mount = os.fstat(data).st_dev, _mount_id(data)
        _ownership(data, device, mount, "数据根目录")
        with _opened(".purge.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, directory=data) as lock:
            lock_info = _ownership(lock, device, mount, "清理锁")
            if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_nlink != 1:
                raise ValueError("实验清理锁不是独立的普通文件。")
            fcntl.flock(lock, fcntl.LOCK_EX)
            with _opened("experiments", _OPEN_DIR, directory=data) as experiments:
                _ownership(experiments, device, mount, "实验目录")
                yield experiments, device, mount


def _entry(directory, name):
    try:
        return os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _same_entry(current, expected, label):
    if current is None or (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError(f"清理期间实验文件发生变化：{label}。")


def _tree(directory, device, mount, *, remove):
    for name in os.listdir(directory):
        with _opened(name, _OPEN_MEMBER, directory=directory) as member:
            info = _ownership(member, device, mount, name)
            if stat.S_ISDIR(info.st_mode):
                with _opened(name, _OPEN_DIR, directory=directory) as nested:
                    _same_entry(os.fstat(nested), info, name)
                    _tree(nested, device, mount, remove=remove)
                if remove:
                    _same_entry(_entry(directory, name), info, name)
                    os.rmdir(name, dir_fd=directory)
            elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"实验目录内存在共享文件、链接或其他特殊条目：{name}。")
            elif remove:
                _same_entry(_entry(directory, name), info, name)
                os.unlink(name, dir_fd=directory)
    if remove:
        os.fsync(directory)


def inspect_owned_run(experiments, device, mount, name):
    with _opened(name, _OPEN_DIR, directory=experiments) as run:
        info = _ownership(run, device, mount, name)
        _tree(run, device, mount, remove=False)
        return info.st_ino


def isolate_owned_run(experiments, device, mount, run_id, name, inode):
    original = _entry(experiments, run_id)
    if original is not None:
        if _entry(experiments, name) is not None:
            raise ValueError("实验目录与隔离目录同时存在，需检查清理记录。")
        with _opened(run_id, _OPEN_DIR, directory=experiments) as run:
            info = _ownership(run, device, mount, run_id)
            if info.st_ino != inode:
                raise ValueError("已确认的实验目录已被替换。")
            _same_entry(_entry(experiments, run_id), info, run_id)
            os.rename(run_id, name, src_dir_fd=experiments, dst_dir_fd=experiments)
    with _opened(name, _OPEN_DIR, directory=experiments) as quarantine:
        if _ownership(quarantine, device, mount, name).st_ino != inode:
            raise ValueError("隔离目录与已确认的实验不一致。")
    os.fsync(experiments)


def erase_isolated_run(experiments, device, mount, run_id, name, inode):
    if _entry(experiments, run_id) is not None:
        raise ValueError("实验目录在隔离后重新出现，清理已停止。")
    if _entry(experiments, name) is None:
        os.fsync(experiments)
        return
    with _opened(name, _OPEN_DIR, directory=experiments) as quarantine:
        info = _ownership(quarantine, device, mount, name)
        if info.st_ino != inode:
            raise ValueError("隔离目录与已确认的实验不一致。")
        _tree(quarantine, device, mount, remove=False)
        _tree(quarantine, device, mount, remove=True)
        _same_entry(_entry(experiments, name), info, name)
        os.rmdir(name, dir_fd=experiments)
    os.fsync(experiments)
