"""Own the operating system lock and report who is running bisync."""

import errno
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import BinaryIO

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

# POSIX record locks belong to a process, and closing any descriptor for a
# file releases this process's locks on it. Reject reentry before opening it.
_local_holders: dict[tuple[int, int], str] = {}
_setup = Lock()
# Byte 0 is the run lock and byte 1 guards publication. The description starts
# after both because Windows byte-range locks also prevent reads.
_DESCRIPTION_OFFSET = 2


def _publication_lock(file: BinaryIO, *, acquire: bool) -> None:
    if sys.platform == "win32":
        file.seek(1)
        msvcrt.locking(file.fileno(), msvcrt.LK_LOCK if acquire else msvcrt.LK_UNLCK, 1)
    else:
        fcntl.lockf(file.fileno(), fcntl.LOCK_EX if acquire else fcntl.LOCK_UN, 1, 1)


def _try_run_lock(file: BinaryIO) -> bool:
    try:
        if sys.platform == "win32":
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.lockf(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB, 1, 0)
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EAGAIN):
            raise
        return False
    return True


def _busy(path: Path, holder: str) -> RuntimeError:
    return RuntimeError(
        f"Bisync is already running; lock file: {path} ({holder}). "
        "Wait for it to finish, stop the process, or delete the lock file."
    )


def _identity(stat: os.stat_result) -> tuple[int, int]:
    return stat.st_dev, stat.st_ino


def _admit(file: BinaryIO, path: Path) -> str:
    # Guard the admission check and publication together so a contender never
    # reports the previous holder's PID while the new holder is still writing.
    _publication_lock(file, acquire=True)
    try:
        acquired = _try_run_lock(file)
        file.seek(_DESCRIPTION_OFFSET)
        if not acquired:
            raise _busy(path, file.read().decode("ascii").strip())
        started = datetime.now(UTC).isoformat(timespec="seconds")
        holder = f"PID {os.getpid()}, started {started}"
        description = (holder + "\n").encode("ascii")
        if file.write(description) != len(description):
            raise OSError(f"Could not write the lock holder to {path}")
        file.truncate()
        return holder
    finally:
        _publication_lock(file, acquire=False)


@contextmanager
def hold_bisync_lock(state_dir: Path) -> Generator[None]:
    """Hold this state's bisync lock until the context exits or the process dies.

    Create the state directory and leave its lock file in place on exit. Raise
    RuntimeError with the path and holder on contention, or OSError on I/O failure.
    On POSIX, deleting the file allows a new run even while the holder runs.
    """
    path = state_dir.absolute() / "bisync.lock"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR
    if sys.platform == "win32":
        flags |= os.O_BINARY
    with _setup:
        try:
            existing = path.stat()
        except FileNotFoundError:
            pass
        else:
            if holder := _local_holders.get(_identity(existing)):
                raise _busy(path, holder)
        # msvcrt.locking uses the descriptor's actual offset, not a buffered offset.
        file = os.fdopen(os.open(path, flags, 0o600), "r+b", buffering=0)
        try:
            identity = _identity(os.fstat(file.fileno()))
            _local_holders[identity] = _admit(file, path)
        except BaseException:
            file.close()
            raise
    try:
        yield
    finally:
        with _setup:
            del _local_holders[identity]
            file.close()
