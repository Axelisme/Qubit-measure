"""Dispersive assembly and local process boundaries."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from zcu_tools.gui.app.dispersive.app import DispersiveGuiBehavior
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.remote.rpc_endpoint import ControlOptions

from tests._lab import synthetic_lab
from tests.gui.app._assembly import assembled_controller


def test_assemble_rejects_control_options(qapp) -> None:
    behavior = DispersiveGuiBehavior(synthetic_lab())
    control = ControlOptions(port=9999, app_slug="dispersive")
    with (
        pytest.raises(ValueError, match="does not support remote control"),
        assembled_controller(behavior, Controller, qapp=qapp, control=control),
    ):
        pass


@pytest.mark.requires_subprocess
@pytest.mark.parametrize("mode", ["stuck", "settled"])
def test_dispersive_close_preserves_qt_exit_code_and_flushes_log(
    tmp_path: Path, mode: str
) -> None:
    log = tmp_path / "close.log"
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.gui.app.dispersive._shutdown_process",
                mode,
                str(log),
            ],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            capture_output=True,
            text=True,
            check=False,
            timeout=15,  # subprocess.run kills and waits for a stuck child.
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"Dispersive did not exit; stdout={exc.stdout!r}; stderr={exc.stderr!r}"
        )

    assert result.returncode == 23, result.stderr
    assert ("runtime returned" in result.stdout) == (mode == "settled")
    lines = log.read_text().splitlines()
    assert lines[-2] == "Dispersive behavior closed"
    assert lines[-1].startswith("GUI teardown complete;")
