"""Public component selection for analysis callers without GUI state."""

import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest
from zcu_tools.gui.app.analysis_project import core
from zcu_tools.resources.entry import ResultEntry, component_registry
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


@pytest.fixture
def entry(tmp_path: Path) -> Iterator[ResultEntry]:
    with ExitStack() as cleanup:
        for kind in ("qubit/fluxonium", "resonator"):
            component_registry.register(kind, ComponentSchema)
            cleanup.callback(component_registry.unregister, kind)
        resource = ResultEntry.create(
            "cooldown",
            result_root=tmp_path / "arbitrary",
            database_root=tmp_path / "unused",
        )
        resource.parameters().add_component("Q1", kind="qubit/fluxonium")
        resource.parameters().add_component("R1", kind="resonator")
        yield resource


def test_open_analysis_entry_reads_exact_path_without_creating_files(
    entry: ResultEntry, tmp_path: Path
) -> None:
    before = sorted(tmp_path.rglob("*"))
    opened = core.open_analysis_entry(entry.result_path)

    assert opened.result_path == entry.result_path
    assert core.ExportTarget(opened, "Q1").component == "Q1"
    assert sorted(tmp_path.rglob("*")) == before


def test_non_entry_has_field_ready_diagnostic_and_is_not_created(
    tmp_path: Path,
) -> None:
    not_entry = tmp_path / "ordinary"
    not_entry.mkdir()
    for path in (not_entry, tmp_path / "missing"):
        with pytest.raises(ValueError, match="not an entry directory.*parameters.yaml"):
            core.open_analysis_entry(path)
    assert list(tmp_path.iterdir()) == [not_entry]
    assert not list(not_entry.iterdir())


@pytest.mark.parametrize(
    ("name", "diagnostic"), [("R1", "fluxonium.*resonator"), ("Q2", "does not exist")]
)
def test_target_requires_an_existing_fluxonium(
    entry: ResultEntry, name: str, diagnostic: str
) -> None:
    with pytest.raises(ValueError, match=diagnostic):
        core.ExportTarget(entry, name)
