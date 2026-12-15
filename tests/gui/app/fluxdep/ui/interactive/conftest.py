"""Shared lifecycle for shown J3 component scenarios."""

from collections.abc import Iterator

import pytest
from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneInputs
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep.ui.interactive._preview_queue import deliver_preview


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
