"""A history tab exposes factory failure and retries through the normal Reset."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.cfg_model import PulseSpec
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.resources.entry.alias_table import AliasRow

from tests.gui._context_reads import capture_focus
from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._history_form_support import history_controller
from tests.gui.app.measure._load_support import write_native_file
from tests.gui.app.measure._record_support import require_target
from tests.program._profiles import load_soccfg


@pytest.fixture(params=["failure", "binding", "success"])
def history_ui(
    request: pytest.FixtureRequest, qapp: QApplication, tmp_path: Path
) -> Iterator[tuple[ComponentDriver, str]]:
    path = tmp_path / "history.h5"
    write_native_file(path, tag="test/saving")
    with history_controller(tmp_path) as ctrl:
        presenter = RecordingDialogPresenter(confirm_answers=[True])
        window = MainWindow(ctrl, templates=lambda: {}, dialog_presenter=presenter)
        ctrl.add_view(window)
        ctrl.entry_control.new_entry(EntryRequest("current"))
        ctrl.entry_control.new_point(PointCreateRequest("p", "", CommandOrigin("gui")))
        ctrl.session_services.soc_connection.install_soc(MagicMock(), load_soccfg())
        ctrl.context_control.add_component(
            "Q1", "history/source", {}, point=ctrl.context_control.current_point_label()
        )
        ctrl.context_control.apply_alias_rows(
            (AliasRow("history", "Q1"),),
            point=ctrl.context_control.current_point_label(),
        )
        window.show()
        qapp.processEvents()
        ctrl.tab_control.open_tab_from_file("history", str(path))
        key = {
            "success": "Q1.pulses.history",
            "failure": "Q1.pulses.retry",
            "binding": "Q1.pulses.template",
        }[request.param]
        ctrl.context_control.set_module(
            require_target(capture_focus(ctrl.context_control)),
            key,
            PulseSpec(ch=0, nqz=1, freq=100.0, gain=0.25, waveform="Q1.waveforms.flat"),
        )
        qapp.processEvents()
        yield ComponentDriver(window), request.param
        ctrl.close()
        window.dispose()
        qapp.processEvents()


def test_history_form_failure_and_reset_are_visible(
    history_ui: tuple[ComponentDriver, str], tmp_path: Path
) -> None:
    ui, variant = history_ui
    reason = "factory: history_source is missing"
    assert ui.observe(object_name="history.form_error").text == reason
    run = ui.observe("Run")
    assert not run.enabled and reason in run.tooltip
    ui.screenshot(tmp_path / f"history-{variant}-before.png")
    ui.click("Defaults")
    if variant == "success":
        assert ui.observe(object_name="form.input.gain").text == "0.25"
        assert ui.observe("Run").enabled
    else:
        reason = (
            "Adapter 'history', pulse: Unknown template 'missing'"
            if variant == "binding"
            else "factory: replacement source is still missing"
        )
        assert ui.observe(object_name="history.form_error").text == reason
        assert not ui.observe("Run").enabled
        assert reason in ui.observe("Run").tooltip
    ui.screenshot(tmp_path / f"history-{variant}-after.png")
