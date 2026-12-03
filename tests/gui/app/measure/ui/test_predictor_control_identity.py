"""Predictor edit and export availability during a real Measure handover."""

import os
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest
from matplotlib import rc_context
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QFileDialog
from zcu_tools.gui.app.measure.ui.main_window import MainWindow

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure.remote._helpers import call

from ._qt_interactions import modal_action

pytestmark = pytest.mark.requires_loopback


@pytest.fixture
def predictor_ui(
    named_dialog_host: tuple[MainWindow, int],
) -> Iterator[tuple[ComponentDriver, socket.socket]]:
    window, port = named_dialog_host
    main = ComponentDriver(window)
    main.resize_window(1200, 800)
    with socket.create_connection(("127.0.0.1", port), timeout=30) as client:
        yield main, client


def test_predictor_keeps_local_draft_read_only_until_control_returns(
    predictor_ui: tuple[ComponentDriver, socket.socket],
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    evidence = Path(os.environ.get("MEASURE_PREDICTOR_EVIDENCE", str(tmp_path)))
    main, client = predictor_ui
    main.click("Predictor…")
    predictor = main.dialog("Predictor")
    field = "predictor_input_EJ"
    predictor.enter_text(object_name=field, value="5", commit=False)
    assert predictor.observe(object_name=field).text == "5"
    assert predictor.observe("Save as…").enabled
    assert predictor.observe("Save").enabled
    predictor.screenshot(evidence / "01-local-draft.png")

    def refuse_takeover(picker: QFileDialog) -> None:
        chooser = ComponentDriver(picker)
        filename = (
            "02-model-save-picker.png"
            if picker.windowTitle() == "Save predictor as"
            else "03-image-save-picker.png"
        )
        chooser.screenshot(evidence / filename)
        refused = call(client, "control.connect", {"label": "measure-agent"})
        chooser.press_key(Qt.Key.Key_Escape)
        assert refused["error"]["reason"] == "local_busy"

    modal_action(
        qapp, lambda: predictor.click("Save as…"), [(QFileDialog, refuse_takeover)]
    )
    with rc_context({"savefig.directory": ""}):
        modal_action(
            qapp, lambda: predictor.click("Save"), [(QFileDialog, refuse_takeover)]
        )
    assert call(client, "control.connect", {"label": "measure-agent"})["ok"]
    assert "Remote" in main.observe(object_name="control_indicator").text
    predictor.screenshot(evidence / "04-remote-existing.png")
    assert not predictor.observe("Save").enabled
    assert predictor.observe("Zoom").enabled
    assert predictor.observe(object_name=field).text == "5"
    for action in ("Add", "Remove", "Refresh files", "Load", "Calibrate", "Save as…"):
        assert not predictor.observe(action).enabled
    for control in (
        field,
        "predictor_offset",
        "predictor_axis_value",
        "predictor_calibration_frequency_expression",
    ):
        assert not predictor.observe(object_name=control).enabled
    predictor.click_table_cell(0, 0, object_name="predictor_transitions")
    assert not predictor.observe("Calibrate").enabled
    predictor.click("Close")
    main.click("Predictor…")
    predictor = main.dialog("Predictor")
    predictor.screenshot(evidence / "05-remote-reopened.png")
    assert predictor.observe(object_name=field).text == "5"
    assert not predictor.observe("Save as…").enabled
    assert not predictor.observe("Save").enabled

    main.click(object_name="control_indicator")
    assert main.observe(object_name="control_indicator").text == "Local locked"
    assert predictor.observe("Save as…").enabled
    assert predictor.observe("Save").enabled
    assert not predictor.observe("Load").enabled  # no predictor file available
    predictor.enter_text(object_name=field, value="6", commit=False)
    assert predictor.observe(object_name=field).text == "6"
    predictor.screenshot(evidence / "06-local-reclaimed.png")


def test_predictor_opened_under_remote_keeps_plot_viewing_but_disables_export(
    predictor_ui: tuple[ComponentDriver, socket.socket],
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    evidence = Path(os.environ.get("MEASURE_PREDICTOR_EVIDENCE", str(tmp_path)))
    main, client = predictor_ui
    assert call(client, "control.connect", {"label": "measure-agent"})["ok"]
    main.click("Predictor…")
    predictor = main.dialog("Predictor")
    assert not predictor.observe("Save as…").enabled
    for index, tab in enumerate(("Frequency", "|n|", "|phi|"), start=7):
        if tab != "Frequency":
            predictor.select_tab(tab)
        predictor.screenshot(evidence / f"{index:02}-remote-plot.png")
        assert not predictor.observe("Save").enabled
        assert predictor.observe("Zoom").enabled
    main.click(object_name="control_indicator")
    assert predictor.observe("Save").enabled
    assert predictor.observe("Save as…").enabled
    predictor.screenshot(evidence / "10-local-image-export.png")

    def save_plot(picker: QFileDialog) -> None:
        chooser = ComponentDriver(picker)
        chooser.enter_text(
            object_name="fileNameEdit", value="prediction.png", commit=False
        )
        chooser.screenshot(evidence / "11-local-image-filename.png")
        chooser.click("&Save")

    with rc_context({"savefig.directory": ""}):
        modal_action(qapp, lambda: predictor.click("Save"), [(QFileDialog, save_plot)])
    assert (tmp_path / "prediction.png").read_bytes().startswith(b"\x89PNG")
