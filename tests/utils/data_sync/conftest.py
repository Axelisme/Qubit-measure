import io
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from zcu_tools.utils.data_sync import cli, rclone, setup

from ._support import AliasDrive, invoke


def _set_user_directories(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(root / "home"))
    monkeypatch.setenv("USERPROFILE", str(root / "home"))
    monkeypatch.setenv("XDG_STATE_HOME", str(root / "user-state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / "user-cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "user-config"))
    monkeypatch.setenv("LOCALAPPDATA", str(root / "local-appdata"))
    monkeypatch.setenv("APPDATA", str(root / "roaming-appdata"))


@pytest.fixture(autouse=True)
def guard_ambient_user_directories(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    # Resolve the opt-in credential source before redirecting the home directory.
    if source_config := os.environ.get("DATA_SYNC_LIVE_RCLONE_CONFIG"):
        monkeypatch.setenv(
            "DATA_SYNC_LIVE_RCLONE_CONFIG", os.path.expanduser(source_config)
        )

    # Catch writes outside per-test isolation without inspecting the real home.
    ambient = tmp_path_factory.mktemp("ambient-user")
    _set_user_directories(ambient, monkeypatch)
    yield
    leaked = sorted(path.relative_to(ambient).as_posix() for path in ambient.rglob("*"))
    assert not leaked, f"data_sync wrote to ambient user directories: {leaked}"


@pytest.fixture(autouse=True)
def isolated_user_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guard_ambient_user_directories: None,
) -> None:
    _set_user_directories(tmp_path, monkeypatch)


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
