import io
import os
import sys
from pathlib import Path

import pytest
from zcu_tools.utils.data_sync import cli, rclone, setup

from ._support import AliasDrive, invoke


@pytest.fixture
def isolated_user_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "user-state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-appdata"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming-appdata"))


@pytest.fixture
def alias_drive(
    local_pair: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> AliasDrive:
    drive = AliasDrive(local_pair[2])
    # CLI flags cannot replace Drive metadata with an offline alias backend.
    monkeypatch.setattr(cli, "open_drive", lambda *args: drive)
    return drive


@pytest.fixture
def local_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    executable = os.environ.get("DATA_SYNC_TEST_RCLONE")
    if executable is None:
        pytest.skip("Set DATA_SYNC_TEST_RCLONE to a verified rclone executable")
    binary = Path(executable).resolve(strict=True)
    for name in tuple(os.environ):
        if name.upper().startswith("RCLONE_"):
            monkeypatch.delenv(name)

    # Use a relative alias target from tmp_path for the isolated remote.
    checkout = tmp_path / "c"
    local = checkout / "data"
    cloud = tmp_path / "r" / "sets"
    account = tmp_path / "account"
    local.mkdir(parents=True)
    cloud.mkdir(parents=True)
    account.mkdir()
    monkeypatch.chdir(tmp_path)
    (account / "rclone.conf").write_text(
        "[lab]\ntype = alias\nremote = r\n", encoding="utf-8"
    )
    monkeypatch.setenv("RCLONE_CACHE_DIR", str(tmp_path / "native-cache"))
    # The CLI has no flag to use the supplied offline rclone binary instead of bootstrapping it.
    monkeypatch.setattr(rclone, "prepare_rclone", lambda cache: binary)
    # This fixture cannot select the isolated alias through the cloud browser picker.
    monkeypatch.setattr(setup, "select_remote_root", lambda *args, **kwargs: "lab:sets")
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n"))
    assert invoke(checkout, "setup", "--labdata", str(local)) == 0
    return checkout, local, cloud
