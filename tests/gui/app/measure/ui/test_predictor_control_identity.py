"""Predictor edit and export availability during a real Measure handover."""

import os
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest
from matplotlib import rc_context
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QApplication, QFileDialog, QMessageBox
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.session.predictor_cache import PredictorSnapshot
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure.remote._helpers import call

from ._qt_interactions import modal_action

pytestmark = pytest.mark.requires_loopback


@pytest.fixture
def predictor_ui(
    named_dialog_host: tuple[MainWindow, int],
    tmp_path: Path,
) -> Iterator[tuple[ComponentDriver, socket.socket]]:
    cache = tmp_path / "cache" / "gui"
    cache.mkdir(parents=True)
    snapshot = PredictorSnapshot(
        params=FluxoniumParams(4.0, 1.0, 1.0),
        flux={"offset": 0.0, "period": {"coil": 1.0}, "unit": {"coil": "A"}},
        device_values={"coil": 0.75},
        axis_device="coil",
    )
    (cache / "predictor.json").write_text(snapshot.model_dump_json(), encoding="utf-8")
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
    # A valid text edit schedules a refresh; wait for the visible plot, not the debounce.
    qt_until(lambda: bool(predictor.plots().axes), label="Local edited plot rendered")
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
    for action in ("Save", "Customize", "Subplots"):
        assert not predictor.observe(action).enabled
    assert predictor.observe("Pan").enabled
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
    assert predictor.plots().axes
    assert predictor.observe(object_name=field).text == "5"
    assert not predictor.observe("Save as…").enabled
    assert not predictor.observe("Save").enabled

    main.click(object_name="control_indicator")
    assert main.observe(object_name="control_indicator").text == "Local locked"
    assert predictor.observe("Save as…").enabled
    assert predictor.observe("Save").enabled
    assert not predictor.observe("Load").enabled  # no predictor file available
    predictor.enter_text(object_name=field, value="6", commit=False)
    qt_until(
        lambda: bool(predictor.plots().axes), label="reclaimed Local plot rendered"
    )
    assert predictor.observe(object_name=field).text == "6"
    predictor.screenshot(evidence / "06-local-reclaimed.png")


@pytest.mark.parametrize(
    ("action", "title", "evidence_name"),
    [
        ("Customize", "Figure options", "12-local-customize.png"),
        ("Subplots", "", "13-local-subplots.png"),
    ],
)
def test_open_predictor_plot_editor_blocks_remote_takeover(
    predictor_ui: tuple[ComponentDriver, socket.socket],
    tmp_path: Path,
    action: str,
    title: str,
    evidence_name: str,
) -> None:
    evidence = Path(os.environ.get("MEASURE_PREDICTOR_EVIDENCE", str(tmp_path)))
    main, client = predictor_ui
    main.click("Predictor…")
    predictor = main.dialog("Predictor")
    predictor.press_key(Qt.Key.Key_Space, action)
    editor = predictor.dialog(title)
    try:
        editor.screenshot(evidence / evidence_name)
        if action == "Customize":
            editor.select_tab("Curves")
            editor.screenshot(evidence / "19-local-customize-curves.png")
        refused = call(client, "control.connect", {"label": "measure-agent"})
        assert not refused["ok"], "Remote took control with a Local plot editor open"
        assert refused["error"]["reason"] == "local_busy"
    finally:
        editor.press_key(Qt.Key.Key_Escape)

    assert call(client, "control.connect", {"label": "measure-agent"})["ok"]


def test_predictor_opened_under_remote_keeps_plot_viewing_but_disables_plot_edits(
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
        for action in ("Save", "Customize", "Subplots"):
            assert not predictor.observe(action).enabled
            predictor.press_key(Qt.Key.Key_Space, action)
        assert predictor.dialogs() == ()
        assert predictor.plots().axes
        assert predictor.observe("Pan").enabled
        assert predictor.observe("Zoom").enabled

    predictor.select_tab("Frequency")
    before = predictor.plots().axes[0]
    # Use the start of the toolbar to anchor gestures inside this left-hand plot.
    home = predictor.observe("Home").bounds
    assert home is not None
    x, y, _, _ = home
    predictor.click("Zoom")
    predictor.drag_at((x + 100, y + 160), (x + 350, y + 580))
    zoomed = predictor.plots().axes[0]
    assert before.xlim[0] < zoomed.xlim[0] < zoomed.xlim[1] < before.xlim[1]
    predictor.screenshot(evidence / "17-remote-zoom.png")

    predictor.click("Pan")
    predictor.drag_at((x + 240, y + 370), (x + 195, y + 370))
    panned = predictor.plots().axes[0]
    assert panned.xlim[0] > zoomed.xlim[0]
    assert panned.xlabel == before.xlabel and panned.ylabel == before.ylabel
    predictor.screenshot(evidence / "18-remote-pan.png")
    predictor.click("Home")

    main.click(object_name="control_indicator")
    for action in ("Save", "Customize", "Subplots", "Save as…"):
        assert predictor.observe(action).enabled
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


def test_predictor_export_failure_stays_visible_during_remote_takeover(
    predictor_ui: tuple[ComponentDriver, socket.socket],
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    evidence = Path(os.environ.get("MEASURE_PREDICTOR_EVIDENCE", str(tmp_path)))
    main, client = predictor_ui
    main.click("Predictor…")
    predictor = main.dialog("Predictor")
    title = "Error saving file"
    refused_replies: list[dict[str, object]] = []

    def unwind_legacy_modal() -> None:
        # Unwind a synchronous QMessageBox from the old path without masking why it fails.
        if isinstance(qapp.activeModalWidget(), QMessageBox):
            notification = predictor.dialog(title)
            try:
                refused_replies.append(
                    call(client, "control.connect", {"label": "measure-agent"})
                )
            finally:
                notification.press_key(Qt.Key.Key_Escape)

    def save_unsupported_format(picker: QFileDialog) -> None:
        chooser = ComponentDriver(picker)
        chooser.enter_text(
            object_name="fileNameEdit", value="prediction.invalid_format", commit=False
        )
        chooser.screenshot(evidence / "14-invalid-image-filename.png")
        chooser.click("&Save")
        QTimer.singleShot(0, unwind_legacy_modal)

    with rc_context({"savefig.directory": ""}):
        modal_action(
            qapp,
            lambda: predictor.click("Save"),
            [(QFileDialog, save_unsupported_format)],
        )
    assert not refused_replies, f"image export opened a modal error: {refused_replies}"

    notification = predictor.dialog(title)
    try:
        observed = next(item for item in predictor.dialogs() if item.title == title)
        assert any(
            "Format 'invalid_format' is not supported" in text
            for text in observed.texts
        )
        notification.screenshot(evidence / "15-image-export-error.png")
        assert call(client, "control.connect", {"label": "measure-agent"})["ok"]
        predictor.dialog(title).screenshot(evidence / "16-error-during-remote.png")
    finally:
        notification.press_key(Qt.Key.Key_Escape)
