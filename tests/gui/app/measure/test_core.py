"""Measure core can be imported without loading Qt."""

import subprocess
import sys

import pytest


@pytest.mark.requires_subprocess
def test_measure_core_import_does_not_load_qt():
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from zcu_tools.gui.app.measure.core import FluxPickResult\n"
            "import sys\n"
            "qt = {'qtpy', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'}\n"
            "loaded = sorted(name for name in sys.modules if name.split('.')[0] in qt)\n"
            "assert not loaded, loaded\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
