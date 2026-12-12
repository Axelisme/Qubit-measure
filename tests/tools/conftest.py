import os
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def snapshot_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, str]:
    """Make an independent checkout with one tracked file and return its HEAD hash."""
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
    ):
        monkeypatch.delenv(name, raising=False)

    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", "--template=", str(checkout)], check=True)
    (checkout / "tracked").write_text("initial\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked"], cwd=checkout, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Snapshot Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "initial",
        ],
        cwd=checkout,
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H"], cwd=checkout, text=True
    ).strip()
    return checkout, commit
