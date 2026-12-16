"""Entry-to-provider flux context seam without an analysis target."""

import subprocess
import sys


def test_fluxdep_core_import_does_not_load_qt():
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import importlib, sys\n"
            "importlib.import_module('zcu_tools.gui.app.fluxdep.core')\n"
            "qt = {'qtpy', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'}\n"
            "loaded = sorted(name for name in sys.modules if name.split('.')[0] in qt)\n"
            "assert not loaded, loaded\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
