"""Public component selection for analysis callers without GUI state."""

import subprocess
import sys

from zcu_tools.resources.entry.schema import (
    ComponentSchema,
    ParameterDocument,
    ParameterGeneral,
)
from zcu_tools.resources.parameter_metadata import PARAMETER_FORMAT, PARAMETER_VERSION


def test_fluxonium_components_keep_document_order_and_exclude_other_kinds():
    document = ParameterDocument(
        format=PARAMETER_FORMAT,
        format_version=str(PARAMETER_VERSION),
        schema_version=1,
        general=ParameterGeneral(created_at="2026-01-01T00:00:00Z"),
    )
    document.components = {
        "Z": ComponentSchema(kind="qubit/fluxonium/custom"),
        "R": ComponentSchema(kind="resonator"),
        "X": ComponentSchema(kind="qubit/fluxonium_like"),
        "A": ComponentSchema(kind="qubit/fluxonium"),
    }
    from zcu_tools.gui.app.analysis_project.core import fluxonium_components

    assert fluxonium_components(document) == ("Z", "A")


def test_analysis_project_core_import_does_not_load_qt():
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import importlib, sys\n"
            "importlib.import_module('zcu_tools.gui.app.analysis_project.core')\n"
            "qt = {'qtpy', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'}\n"
            "loaded = sorted(name for name in sys.modules if name.split('.')[0] in qt)\n"
            "assert not loaded, loaded\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
