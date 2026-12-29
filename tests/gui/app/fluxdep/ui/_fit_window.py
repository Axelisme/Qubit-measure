from collections.abc import Iterator
from dataclasses import dataclass, replace

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import (
    DatabaseSearchResult,
    ParamBounds,
    SearchCancelled,
)
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.services.progress import ProgressService

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_result import perfect_fit_result
from tests.gui.app.fluxdep._search_runtime import ControlledBackground
from tests.gui.app.fluxdep._window import close_discarding_changes

SEARCH = "fluxdep.fit.search"
STATUS = "fluxdep.fit.status"
SHOW_STAGE = "fluxdep.fit.stage.show"
SEARCH_STAGE = "fluxdep.fit.stage.search"
CAPTION = "EJ=5.000  EC=1.000  EL=0.500"
BOUNDS = ParamBounds(EJ=(2.0, 15.0), EC=(0.2, 2.0), EL=(0.1, 2.0))


@dataclass
class FitWindow:
    view: MainWindow
    driver: ComponentDriver
    background: ControlledBackground
    result: DatabaseSearchResult

    def stage(self, stage: str) -> None:
        """Click a Fit stage and verify the selected stage indicator."""
        self.driver.click(object_name=stage)
        assert self.driver.observe(object_name=stage).checked

    def start_search(self) -> None:
        """Submit Search and wait for its visible pending state through the click."""
        self.driver.click(object_name=SEARCH)
        assert self.driver.observe(object_name=STATUS).text == "Searching…"
        assert not self.driver.observe(object_name=SEARCH).enabled

    def finish_search(self, ej: float = 5.0) -> None:
        """Deliver a controlled worker result, then verify the Search caption."""
        self.background.deliver(replace(self.result, params=(ej, 1.0, 0.5)))
        assert (
            self.driver.observe(object_name=STATUS).text
            == f"EJ={ej:.3f}  EC=1.000  EL=0.500"
        )
        assert self.driver.observe(object_name=SEARCH_STAGE).checked
        assert self.driver.observe(object_name=SHOW_STAGE).enabled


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
