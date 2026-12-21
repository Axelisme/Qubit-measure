"""Test setup and shared lifecycle for shown J3 component scenarios."""

from collections.abc import Iterator

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone.detect import (
    TwoToneDetectorParams,
    TwoToneInputs,
    detect_twotone,
)
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep.ui.interactive._preview_queue import deliver_preview


@pytest.fixture(scope="session", autouse=True)
def compile_twotone_detector() -> None:
    """Compile the detector once per test worker, before GUI watchdogs start."""
    rng = np.random.default_rng(0)
    signals = rng.normal(size=(16, 121)) + 1j * rng.normal(size=(16, 121))
    spectrum = FluxPickInputs(signals, np.arange(16.0), 4.0 + np.arange(121) / 1000)
    detect_twotone(TwoToneInputs(spectrum), TwoToneDetectorParams())


@pytest.fixture
def shown_picker_widget(
    qapp, picker_inputs: TwoToneInputs
) -> Iterator[FindPointsWidget]:
    plugin = TwoTonePickPlugin(picker_inputs)
    session = plugin.open(ManualOwnerScheduler())
    widget = FindPointsWidget(
        TwoTonePickContext("spectrum", plugin, session), submit_preview=deliver_preview
    )
    widget.resize(1100, 700)
    widget.show()
    try:
        yield widget
    finally:
        widget.teardown()
        widget.close()
        widget.deleteLater()
        session.dispose()
        qapp.processEvents()


@pytest.fixture
def shown_picker(shown_picker_widget: FindPointsWidget) -> ComponentDriver:
    return ComponentDriver(shown_picker_widget)
