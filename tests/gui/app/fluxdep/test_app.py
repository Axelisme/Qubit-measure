"""The fluxdep entry consumes lab definitions before opening a target."""

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from zcu_tools.gui.app.analysis_project.selection import AnalysisSelection
from zcu_tools.gui.app.fluxdep.app import FluxDepGuiBehavior
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.remote.rpc_endpoint import ControlOptions
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.entry.registry import ComponentRegistry

from tests._lab import synthetic_lab
from tests.gui.app._assembly import assembled_controller
from tests.gui.app.fluxdep._components import (
    SyntheticFluxonium,
    skip_calibration,
    synthetic_flux_context,
)
from tests.gui.app.fluxdep._export import aligned_export_state


def test_lab_registration_precedes_target_open_and_supplies_analysis_policies(
    qapp, fluxonium_entry: ResultEntry
) -> None:
    root = fluxonium_entry.result_path.parent.parent
    component_registry.unregister("qubit/fluxonium")

    def register(registry: ComponentRegistry) -> None:
        registry.register("qubit/fluxonium", SyntheticFluxonium)

    lab = replace(
        synthetic_lab(),
        register_components=register,
        fluxdep_export_planner=skip_calibration,
        component_flux_context_provider=synthetic_flux_context,
    )
    try:
        behavior = FluxDepGuiBehavior(
            lab=lab, selection=AnalysisSelection(root, "synthetic")
        )
    finally:
        if "qubit/fluxonium" not in component_registry.kinds():
            component_registry.register("qubit/fluxonium", SyntheticFluxonium)
    with assembled_controller(behavior, Controller, qapp=qapp) as ctrl:
        target = ctrl.state.project
        assert target is not None
        assert target.component == "Q2"
        assert target.result_root == root / "result"
        ctrl.state.put_spectrum(
            replace(
                aligned_export_state(target).get_spectrum("aligned"),
                region_mask=None,
            )
        )
        ctrl.state.set_fit_result((5.0, 1.2, 0.4))
        receipt = ctrl.export_params_receipt()
        assert receipt.flux_writeback.status == "skipped"
        assert receipt.savepath is not None
        assert Path(receipt.savepath).is_file()


def test_empty_selection_leaves_fluxdep_unopened(qapp, tmp_path: Path) -> None:
    behavior = FluxDepGuiBehavior(
        lab=synthetic_lab(), selection=AnalysisSelection(tmp_path)
    )
    with assembled_controller(behavior, Controller, qapp=qapp) as ctrl:
        assert ctrl.state.project is None


def test_assemble_rejects_control_options(qapp, tmp_path: Path) -> None:
    behavior = FluxDepGuiBehavior(synthetic_lab(), AnalysisSelection(tmp_path))
    control = ControlOptions(port=9999, app_slug="fluxdep")
    with (
        pytest.raises(ValueError, match="does not support remote control"),
        assembled_controller(behavior, Controller, qapp=qapp, control=control),
    ):
        pass


def test_component_without_entry_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--component requires --entry"):
        FluxDepGuiBehavior(synthetic_lab(), AnalysisSelection(tmp_path, component="Q1"))


def test_target_open_failure_propagates_from_construction(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not-created"):
        FluxDepGuiBehavior(synthetic_lab(), AnalysisSelection(tmp_path, "not-created"))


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


def construct_with_legacy_keyword(
    constructor: Callable[..., object], keyword: str
) -> None:
    """Exercise dynamic caller keywords at the public constructor boundary."""
    constructor(**{keyword: None})


@pytest.mark.parametrize(
    "keyword", ["project", "export_planner", "flux_context_provider"]
)
def test_behavior_rejects_legacy_keywords(keyword: str) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        construct_with_legacy_keyword(FluxDepGuiBehavior, keyword)
