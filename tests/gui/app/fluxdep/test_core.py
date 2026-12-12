"""Entry-to-provider flux context seam without an analysis target."""

import subprocess
import sys

import pytest
from zcu_tools.analysis.flux import ComponentFluxContext
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.entry.schema import ComponentSchema


def test_component_flux_context_leaves_kind_policy_to_provider(
    fluxonium_entry: ResultEntry,
):
    from zcu_tools.gui.app.fluxdep.core import component_flux_context

    expected = ComponentFluxContext(None, "bias", {"bias": "A"})

    def provider(component: ComponentSchema) -> ComponentFluxContext:
        assert component.kind == "synthetic/resonator"
        return expected

    component_registry.register("synthetic/resonator", ComponentSchema)
    try:
        fluxonium_entry.parameters().add_component("R1", kind="synthetic/resonator")
        assert component_flux_context(fluxonium_entry, "R1", provider) is expected
    finally:
        component_registry.unregister("synthetic/resonator")


def test_component_flux_context_rejects_missing_component_before_calling_provider(
    fluxonium_entry: ResultEntry,
):
    def provider(_component: ComponentSchema) -> ComponentFluxContext:
        pytest.fail("provider called for a missing component")

    from zcu_tools.gui.app.fluxdep.core import component_flux_context

    with pytest.raises(ValueError, match="unlisted"):
        component_flux_context(fluxonium_entry, "unlisted", provider)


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
