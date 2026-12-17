"""A history tab exposes factory failure and retries through the normal Reset."""

from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.ui.main_window import MainWindow

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._history_form_support import (
    history_controller,
    install_history_context,
    publish_history_pulse,
)
from tests.gui.app.measure._live_form import other_hardware_operation
from tests.gui.app.measure._load_support import write_native_file
from tests.program._profiles import load_soccfg


@pytest.fixture(params=["failure", "binding", "success"])
def history_ui(
    request: pytest.FixtureRequest, qapp: QApplication, tmp_path: Path
) -> Iterator[tuple[ComponentDriver, str, Controller, RecordingDialogPresenter]]:
    path = tmp_path / "history.h5"
    write_native_file(path, tag="test/saving")
    with history_controller(tmp_path) as ctrl:
        presenter = RecordingDialogPresenter(confirm_answers=[True])
        window = MainWindow(ctrl, templates=lambda: {}, dialog_presenter=presenter)
        ctrl.add_view(window)
        install_history_context(ctrl)
        ctrl.session_services.soc_connection.install_soc(MagicMock(), load_soccfg())
        window.show()
        qapp.processEvents()
        ctrl.tab_control.open_tab_from_file("history", str(path))
        name = {"success": "history", "failure": "retry", "binding": "template"}[
            request.param
        ]
        publish_history_pulse(ctrl, name)
        qapp.processEvents()
        try:
            yield ComponentDriver(window), request.param, ctrl, presenter
        finally:
            ctrl.close()
            window.dispose()
            qapp.processEvents()


def test_history_form_failure_and_reset_are_visible(
    history_ui: tuple[ComponentDriver, str, Controller, RecordingDialogPresenter],
    tmp_path: Path,
) -> None:
    ui, variant, _, _ = history_ui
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


@pytest.mark.parametrize("history_ui", ["success"], indirect=True, ids=["recoverable"])
@pytest.mark.parametrize("situation", ["success", "read-failure", "occupied"])
def test_history_defaults_reads_before_recovering_form(
    history_ui: tuple[ComponentDriver, str, Controller, RecordingDialogPresenter],
    situation: str,
) -> None:
    ui, _, ctrl, presenter = history_ui
    bias = SnapshotDevice()
    ctrl.session_services.device.register_device("bias", bias)
    reason = ui.observe(object_name="history.form_error").text
    if situation == "read-failure":
        bias.read_failure = OSError("synthetic timeout")

    hold = (
        ctrl.session_services.runner.inline(other_hardware_operation("run"))
        if situation == "occupied"
        else nullcontext()
    )
    with hold:
        ui.click("Defaults")

    if situation == "success":
        presenter.assert_no_unexpected_messages()
        assert ui.observe(object_name="form.input.gain").text == "0.25"
        assert ui.observe("Run").enabled
        return

    message = (
        "Device 'bias' read failed: synthetic timeout"
        if situation == "read-failure"
        else "run is active for 'other'"
    )
    errors = [call for call in presenter.calls if call.kind == "critical"]
    assert len(errors) == 1
    assert errors[0].title == "Reset config failed"
    assert message in errors[0].message
    assert ui.observe(object_name="history.form_error").text == reason
    assert not ui.observe("Run").enabled
