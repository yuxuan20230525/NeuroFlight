"""One NeuroFlight training process per local Linux user."""

from contextlib import contextmanager
import fcntl
from functools import wraps
import os
from pathlib import Path
import stat


class TrainingBusy(RuntimeError):
    pass


def reserve_slot() -> int:
    uid = os.getuid()
    directory = Path("/tmp") / f"neuroflight-training-{uid}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
        raise RuntimeError("训练锁目录的权限不安全。")
    descriptor = os.open(directory / "slot.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        os.close(descriptor)
        raise TrainingBusy("已有训练任务占用本机训练槽位。请先暂停或停止该任务。") from error
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


@contextmanager
def training_slot():
    descriptor = reserve_slot()
    try:
        yield descriptor
    finally:
        # The detached worker may own another handle to the same open file description.
        os.close(descriptor)


def exclusive_training(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        with training_slot():
            return function(*args, **kwargs)

    return guarded
