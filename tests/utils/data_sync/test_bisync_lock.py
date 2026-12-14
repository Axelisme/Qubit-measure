import sys
from collections.abc import Iterator
from datetime import datetime
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from zcu_tools.utils.data_sync import cli, drive
from zcu_tools.utils.data_sync.settings import STATE_DIR, SyncSettings, save_settings
from zcu_tools.utils.data_sync.state import user_state_directory

from ._support import AliasDrive, invoke, write_file

pytestmark = pytest.mark.usefixtures("isolated_user_state")


def _pause_bisync(checkout: Path, ready: Connection) -> None:
    def open_paused_drive(*_args: object) -> drive.DriveClient:
        ready.send("ready")
        ready.recv()
        raise RuntimeError("Test holder released")

    with pytest.MonkeyPatch.context() as patch:
        # The CLI cannot pause on demand after lock acquisition and before Drive access.
        patch.setattr(cli, "open_drive", open_paused_drive)
        raise SystemExit(invoke(checkout, "bisync", "holder-only", "--dry-run"))


@pytest.fixture
def held_bisync(
    local_pair: tuple[Path, Path, Path],
) -> Iterator[BaseProcess]:
    root = local_pair[0].parent
    checkout = root / "holder"
    labdata = root / "other-labdata"
    labdata.mkdir()
    (checkout / STATE_DIR).mkdir(parents=True)
    save_settings(checkout / STATE_DIR, SyncSettings("lab:different-root", labdata))
    context = get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_pause_bisync, args=(checkout, child))
    process.start()
    child.close()
    try:
        # The holder reaches its Drive factory after admission, without any network.
        assert parent.poll(30), "The bisync holder did not reach the Drive boundary"
        assert parent.recv() == "ready"
        yield process
    finally:
        if process.is_alive():
            process.kill()
        process.join(30)
        parent.close()
        assert not process.is_alive()
        process.close()


def _assert_bisync_locked(
    checkout: Path, holder: BaseProcess, capfd: pytest.CaptureFixture[str]
) -> Path:
    capfd.readouterr()
    status = invoke(checkout, "bisync", "--all")
    output = capfd.readouterr()
    assert status == 1, output
    assert output.out == ""
    (lock_file,) = user_state_directory().glob("*.lock")
    assert str(lock_file.resolve()) in output.err
    assert f"PID {holder.pid}" in output.err
    started = output.err.split("started ", 1)[1].split(")", 1)[0]
    assert datetime.fromisoformat(started).tzinfo is not None
    for instruction in ("Wait", "stop the process", "delete the lock file"):
        assert instruction in output.err
    return lock_file


def test_bisync_lock_blocks_other_roots_but_not_one_way_or_separate_state(
    local_pair: tuple[Path, Path, Path],
    alias_drive: AliasDrive,
    held_bisync: BaseProcess,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "upload", b"local")
    write_file(cloud, "download", b"cloud")

    _assert_bisync_locked(checkout, held_bisync, capfd)
    assert {path.name for path in local.iterdir()} == {"upload"}
    assert {path.name for path in cloud.iterdir()} == {"download"}
    assert not alias_drive.tree_reads

    assert invoke(checkout, "copy", "push", "--all") == 0
    assert (cloud / "upload").read_bytes() == b"local"
    assert invoke(checkout, "sync", "pull", "--all") == 0
    assert (local / "download").read_bytes() == b"cloud"

    write_file(local, "separate", b"independent state")
    separate_state = checkout.parent / "separate-state"
    assert invoke(checkout, "bisync", "--all", "--state-dir", str(separate_state)) == 0
    assert (cloud / "separate").read_bytes() == b"independent state"


def test_bisync_starts_after_its_lock_holder_is_killed(
    local_pair: tuple[Path, Path, Path],
    alias_drive: AliasDrive,
    held_bisync: BaseProcess,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "upload", b"local")
    _assert_bisync_locked(checkout, held_bisync, capfd)

    held_bisync.kill()
    held_bisync.join(30)
    assert not held_bisync.is_alive()

    assert invoke(checkout, "bisync", "--all") == 0
    assert (cloud / "upload").read_bytes() == b"local"


@pytest.mark.skipif(sys.platform == "win32", reason="Uses POSIX unlink semantics")
def test_bisync_starts_after_removing_its_lock_file(
    local_pair: tuple[Path, Path, Path],
    alias_drive: AliasDrive,
    held_bisync: BaseProcess,
    capfd: pytest.CaptureFixture[str],
) -> None:
    checkout, local, cloud = local_pair
    write_file(local, "upload", b"local")
    lock_file = _assert_bisync_locked(checkout, held_bisync, capfd)

    lock_file.unlink()

    assert held_bisync.is_alive()
    assert invoke(checkout, "bisync", "--all") == 0
    assert (cloud / "upload").read_bytes() == b"local"
