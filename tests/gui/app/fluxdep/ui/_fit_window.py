from dataclasses import dataclass, replace

from zcu_tools.analysis.fluxdep.search import (
    DatabaseSearchResult,
    ParamBounds,
)
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._search_runtime import ControlledBackground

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
