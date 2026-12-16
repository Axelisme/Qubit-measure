"""Fluxdep assembly and local process boundaries."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from zcu_tools.gui.app.fluxdep.app import FluxDepGuiBehavior
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.remote.rpc_endpoint import ControlOptions

from tests._lab import synthetic_lab
from tests.gui.app._assembly import assembled_controller


def test_assemble_rejects_control_options(qapp, tmp_path: Path) -> None:
    behavior = FluxDepGuiBehavior(synthetic_lab(), tmp_path)
    control = ControlOptions(port=9999, app_slug="fluxdep")
    with (
        pytest.raises(ValueError, match="does not support remote control"),
        assembled_controller(behavior, Controller, qapp=qapp, control=control),
    ):
        pass


@pytest.mark.requires_subprocess
@pytest.mark.parametrize("mode", ["idle", "settled", "force"])
def test_fluxdep_process_preserves_qt_exit_code_and_flushes_close_log(
    tmp_path: Path, mode: str
) -> None:
    log = tmp_path / "close.log"
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.gui.app.fluxdep._shutdown_process",
                mode,
                str(log),
            ],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            capture_output=True,
            text=True,
            check=False,
            timeout=15,  # Watchdog: the force worker never releases on its own.
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"Fluxdep did not exit; stdout={exc.stdout!r}; stderr={exc.stderr!r}"
        )

    assert result.returncode == 23, result.stderr
    assert ("runtime returned" in result.stdout) == (mode != "force")
    lines = log.read_text().splitlines()
    assert lines[-2] == "Fluxdep behavior closed"
    assert lines[-1].startswith("GUI teardown complete;")
