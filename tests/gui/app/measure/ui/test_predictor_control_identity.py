"""The Predictor window while control passes between Local and Remote."""

import socket
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import pytest
from matplotlib import rc_context
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QFileDialog
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.session.predictor_cache import PredictorSnapshot
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams

from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure.remote._helpers import call

from ._qt_interactions import modal_action

pytestmark = pytest.mark.requires_loopback

_EJ = "predictor_input_EJ"
_EDITS = ("Save", "Customize", "Subplots")


@pytest.fixture
def predictor_ui(
    named_dialog_host: tuple[MainWindow, int], tmp_path: Path
) -> Iterator[tuple[ComponentDriver, socket.socket]]:
    snapshot = PredictorSnapshot(
        params=FluxoniumParams(4.0, 1.0, 1.0),
        flux={"offset": 0.0, "period": {"coil": 1.0}, "unit": {"coil": "A"}},
        device_values={"coil": 0.75},
        axis_device="coil",
    )
    cache = tmp_path / "cache" / "gui"
    cache.mkdir(parents=True)
    (cache / "predictor.json").write_text(snapshot.model_dump_json(), encoding="utf-8")
    window, port = named_dialog_host
    main = ComponentDriver(window)
    main.resize_window(1200, 800)
    # Matplotlib otherwise remembers the save directory between tests.
    with (
        rc_context({"savefig.directory": ""}),
        socket.create_connection(("127.0.0.1", port), timeout=30) as client,
    ):
        yield main, client


def _open(main: ComponentDriver) -> ComponentDriver:
    main.click("Predictor…")
    return main.dialog("Predictor")


def _enabled(predictor: ComponentDriver, *buttons: str) -> set[bool]:
    return {predictor.observe(button).enabled for button in buttons}


def test_remote_leaves_the_predictor_viewable_and_the_draft_intact(
    predictor_ui: tuple[ComponentDriver, socket.socket],
) -> None:
    main, client = predictor_ui
    indicator = partial(main.click, object_name="control_indicator")
    assert call(client, "control.connect", {"label": "agent"})["ok"]
    predictor = _open(main)
    assert not predictor.observe("Calibrate").enabled
    usable = [w for w in predictor.visible().widgets if w.enabled]
    inputs = ("LineEdit", "SpinBox", "ComboBox", "RadioButton")
    assert not [w for w in usable if w.kind.endswith(inputs)]
    assert [w.text for w in usable if w.kind == "QPushButton"] == ["Close"]
    for tab in ("|n|", "|phi|", "Frequency"):
        predictor.select_tab(tab)
        assert predictor.plots().axes
        assert _enabled(predictor, *_EDITS) == {False}
        assert _enabled(predictor, "Pan", "Zoom") == {True}

    indicator()
    assert _enabled(predictor, *_EDITS, "Save as…", "Add") == {True}
    predictor.enter_text(object_name=_EJ, value="5", commit=False)
    indicator()  # Unlock Local, so that the client may take control again.
    assert call(client, "control.acquire")["ok"]
    assert _enabled(predictor, *_EDITS, "Save as…") == {False}
    predictor.click("Close")
    predictor = _open(main)
    draft = predictor.observe(object_name=_EJ)
    assert (draft.text, draft.enabled) == ("5", False)
    indicator()
    predictor.enter_text(object_name=_EJ, value="6", commit=False)
    assert predictor.observe(object_name=_EJ).text == "6"


def test_open_plot_editors_and_save_dialogs_refuse_remote(
    predictor_ui: tuple[ComponentDriver, socket.socket], qapp: QApplication
) -> None:
    main, client = predictor_ui
    predictor = _open(main)

    def refuse(editor: ComponentDriver) -> None:
        reply = call(client, "control.connect", {"label": "agent"})
        editor.press_key(Qt.Key.Key_Escape)
        assert reply["error"]["reason"] == "local_busy"

    for button, title in (("Customize", "Figure options"), ("Subplots", "")):
        predictor.press_key(Qt.Key.Key_Space, button)
        refuse(predictor.dialog(title))
    for button in ("Save as…", "Save"):
        modal_action(
            qapp,
            partial(predictor.click, button),
            [(QFileDialog, lambda picker: refuse(ComponentDriver(picker)))],
        )
    assert call(client, "control.connect", {"label": "agent"})["ok"]


def test_a_failed_plot_export_says_why_and_does_not_hold_control(
    predictor_ui: tuple[ComponentDriver, socket.socket],
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    main, client = predictor_ui
    predictor = _open(main)

    def save_as(name: str, picker: QFileDialog) -> None:
        chooser = ComponentDriver(picker)
        chooser.enter_text(object_name="fileNameEdit", value=name, commit=False)
        chooser.click("&Save")

    for name in ("prediction.png", "prediction.nonsense"):
        modal_action(
            qapp,
            partial(predictor.click, "Save"),
            [(QFileDialog, partial(save_as, name))],
        )
    assert (tmp_path / "prediction.png").read_bytes().startswith(b"\x89PNG")
    (notice,) = predictor.dialogs()
    assert notice.title == "Error saving file"
    assert any("Format 'nonsense' is not supported" in text for text in notice.texts)
    assert call(client, "control.connect", {"label": "agent"})["ok"]
    predictor.dialog(notice.title).press_key(Qt.Key.Key_Escape)
