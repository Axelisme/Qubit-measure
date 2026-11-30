import io
import os
import sys
from pathlib import Path

import pytest
from zcu_tools.utils.data_sync import rclone, setup

from ._support import invoke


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

    # Bisync includes both roots in its native listing filenames. Keep these
    # fixture paths short and use a relative alias target from tmp_path.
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
    # The GUI selection and verified-binary bootstrap are outside the CLI seam.
    # Run all transfers against the actual isolated rclone local backend.
    monkeypatch.setattr(rclone, "prepare_rclone", lambda cache: binary)
    monkeypatch.setattr(setup, "select_remote_root", lambda *args, **kwargs: "lab:sets")
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n"))
    assert invoke(checkout, "setup", "--labdata", str(local)) == 0
    return checkout, local, cloud
