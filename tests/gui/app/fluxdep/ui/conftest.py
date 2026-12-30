"""Headless Qt fixtures for fluxdep-gui UI tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.models import NativePoints, TransitionDict
from zcu_tools.analysis.fluxdep.search import SearchCancelled
from zcu_tools.analysis.fluxdep.twotone.detect import MergeParams, TwoToneDetectorParams
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.services.progress import ProgressService
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.resources.entry.aliases import EntryAliases
from zcu_tools.resources.entry.schema import ComponentSchema
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepSession,
    FluxdepSpectrum,
    FluxdepTwoTonePick,
    save_fluxdep_session,
)

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_result import perfect_fit_result
from tests.gui.app.fluxdep._search_runtime import ControlledBackground
from tests.gui.app.fluxdep._window import close_discarding_changes
from tests.gui.app.fluxdep.ui._fit_window import BOUNDS, SEARCH_STAGE, FitWindow


@pytest.fixture(autouse=True, name="_drain_qt_events")
def fixture_drain_qt_events(qapp):
    """Drain pending Qt events before and after every test (xdist segfault prevention).

    See tests/gui/conftest.py for the full rationale.
    """
    qapp.processEvents()
    qapp.processEvents()
    yield
    qapp.processEvents()
    qapp.processEvents()


@pytest.fixture
def aligned_twotone() -> FluxdepSpectrum:
    """Return a fresh aligned two-tone scan with one selected and one excluded point."""
    dev = np.linspace(0.0, 3.0, 7)
    freq = np.linspace(4.0, 4.8, 41)
    ii, jj = np.meshgrid(dev, freq, indexing="ij")
    signals = np.exp(-(((jj - 4.2 - ii * 0.1) / 0.045) ** 2)) * (1.0 + 1j)
    picker = np.ones(signals.shape, dtype=np.bool_)
    picker[0, :2] = False
    region = np.ones(signals.shape, dtype=np.bool_)
    region[4, 30:36] = False
    return FluxdepSpectrum(
        spec_type="TwoTone",
        device="coil",
        unit="mA",
        dev_values=dev,
        freqs_ghz=freq,
        signals=signals,
        alignment=FluxdepAlignment(half=1.0, integer=0.0, period=2.0),
        points=NativePoints(
            dev_values=np.array([1.0, 2.0]), freqs=np.array([4.2, 4.66])
        ),
        twotone=FluxdepTwoTonePick(
            params=TwoToneDetectorParams(merge=MergeParams(min_spacing_mhz=27.0)),
            mask=picker,
        ),
        region_mask=region,
    )


@pytest.fixture
def notebook_work(tmp_path: Path, aligned_twotone: FluxdepSpectrum) -> Path:
    """Save the aligned two-tone scan and a single-row scan in a temporary session."""
    freq = aligned_twotone.freqs_ghz
    limited = FluxdepSpectrum(
        spec_type="OneTone",
        device="coil",
        unit="mA",
        dev_values=np.array([1.0]),
        freqs_ghz=freq,
        signals=np.full((1, freq.size), np.nan, dtype=np.complex128),
        alignment=FluxdepAlignment(half=1.0, integer=0.0, period=2.0),
        points=NativePoints(dev_values=np.array([]), freqs=np.array([])),
    )
    path = tmp_path / "Notebook.h5"
    save_fluxdep_session(
        str(path),
        FluxdepSession(
            spectrums={
                "/offline/a/R38/data.h5": aligned_twotone,
                "/offline/b/R38/data.h5": limited,
            },
        ),
    )
    return path


class SyntheticExportQubit(ComponentSchema):
    spans: dict[str, float] = {}


@pytest.fixture
def export_entry(tmp_path: Path) -> Iterator[ResultEntry]:
    kind = "qubit/fluxonium"
    component_registry.register(kind, SyntheticExportQubit)
    try:
        entry = ResultEntry.create(
            "entry", result_root=tmp_path / "result", database_root=tmp_path / "unused"
        )
        params = entry.parameters()
        params.add_component("Q1", kind=kind, spans={"unnamed_device": -1.5})
        params.add_component("Q2", kind=kind)
        entry.aliases().save(EntryAliases(aliases={"qubit": "Q2"}))
        yield entry
    finally:
        component_registry.unregister(kind)


@pytest.fixture
def fit_window(
    qapp: QApplication, cross_controller: Controller, search_database_hdf5: str
) -> Iterator[FitWindow]:
    background = ControlledBackground()
    ctrl = Controller(
        cross_controller.state,
        search_runtime=FluxDepSearchRuntime(
            background, ProgressService(QtProgressTransport())
        ),
    )
    ctrl.set_selection(full_regions(ctrl.state))
    ctrl.set_fit_params(
        search_database_hdf5,
        BOUNDS,
        TransitionDict({"transitions": [(0, 1)]}),
        4.6,
        None,
    )
    flux, freq = ctrl.selected_pointcloud()
    product = perfect_fit_result(flux, freq, BOUNDS)
    view = MainWindow(ctrl)
    view.resize(1200, 800)
    view.show()
    driver = ComponentDriver(view)
    try:
        driver.select_tab("Fit")
        assert driver.tabs("Fit").current == "Fit"
        host = FitWindow(view, driver, background, product)
        host.stage(SEARCH_STAGE)
        yield host
    finally:
        if ctrl.search.active_token is not None:
            ctrl.search.begin_close()
            background.fail(SearchCancelled("teardown"))
        close_discarding_changes(view)
        view.deleteLater()
        qapp.processEvents()
