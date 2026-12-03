"""Named-window admission and PNG delivery over the Measure loopback RPC."""

import base64
import socket
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from qtpy.QtWidgets import QApplication, QDialog
from zcu_tools.gui.app.measure.ui.main_window import MainWindow

from tests.gui._user_input import ComponentDriver

from ._helpers import Fixture, call, open_client, recv_response, send

_NAMES = {
    "entry",
    "soc",
    "device",
    "predictor",
    "fast_drag_designer",
    "inspect",
    "arb_waveform",
}


@pytest.mark.requires_loopback
def test_holder_can_open_focus_and_capture_all_named_windows(
    named_dialog_host: tuple[MainWindow, int],
) -> None:
    window, port = named_dialog_host
    with open_client(port) as client:
        catalog = call(client, "rpc.catalog")["result"]["methods"]
        for method in ("view.open_dialog", "view.dialog_screenshot"):
            entry = next(
                (entry for entry in catalog if entry["method"] == method), None
            )
            assert entry is not None, f"{method} is missing from the public RPC catalog"
            properties = entry["params"]["properties"]
            assert set(properties) == {"name"}
            assert set(properties["name"]["enum"]) == _NAMES
            assert (
                call(client, method, {"name": "not_a_dialog"})["error"]["code"]
                == "invalid_params"
            )
        before = call(client, "view.dialog_screenshot", {"name": "predictor"})
        assert before["error"]["code"] == "precondition_failed"
        assert call(client, "view.snapshot")["result"]["open_dialogs"] == []

        for name in sorted(_NAMES):
            params = {"name": name}
            assert call(client, "view.open_dialog", params)["result"] == params
            assert name in call(client, "view.snapshot")["result"]["open_dialogs"]
            before = [w for w in window.findChildren(QDialog) if w.isVisible()]
            assert call(client, "view.open_dialog", params)["result"] == params
            assert [w for w in window.findChildren(QDialog) if w.isVisible()] == before
            grab = call(client, "view.dialog_screenshot", params)["result"]
            assert grab["name"] == name
            png = base64.b64decode(grab["png_b64"], validate=True)
            assert len(png) == grab["bytes"]
            with Image.open(BytesIO(png)) as image:
                assert image.format == "PNG"
                image.verify()

        predictor = ComponentDriver(window).dialog("Predictor")
        assert not predictor.observe("Save as…").enabled

        # Capture a different window without transferring focus away from SoC.
        active = QApplication.activeWindow()
        assert active is not None and active.windowTitle() == "SoC"
        assert call(client, "view.dialog_screenshot", {"name": "entry"})["ok"]
        assert QApplication.activeWindow() is active
        assert call(client, "view.open_dialog", {"name": "entry"})["ok"]
        entry_window = QApplication.activeWindow()
        assert entry_window is not None and entry_window.windowTitle() == "Entry"
        entry_window.showMinimized()
        rejected = call(client, "view.dialog_screenshot", {"name": "entry"})
        assert rejected["error"]["code"] == "precondition_failed"
        assert "entry" not in call(client, "view.snapshot")["result"]["open_dialogs"]
        assert call(client, "view.open_dialog", {"name": "entry"})["ok"]
        assert QApplication.activeWindow() is entry_window
        assert not entry_window.isMinimized()

    with socket.create_connection(("127.0.0.1", port), timeout=30) as observer:
        send(
            observer,
            {
                "id": "readonly",
                "method": "control.connect",
                "params": {"label": "observer", "mode": "readonly"},
            },
        )
        assert recv_response(observer, "readonly")["ok"]
        for method in ("view.open_dialog", "view.dialog_screenshot"):
            denied = call(observer, method, {"name": "entry"})
            assert denied["error"]["reason"] == "not_holder"


@pytest.mark.requires_loopback
def test_named_windows_fail_when_no_qt_view_is_attached(qapp, tmp_path: Path) -> None:
    fixture = Fixture(project_root=str(tmp_path), headless=True, empty_project=True)
    try:
        with open_client(fixture.start()) as client:
            for method in ("view.open_dialog", "view.dialog_screenshot"):
                rejected = call(client, method, {"name": "entry"})
                assert rejected["error"]["code"] == "precondition_failed"
                assert "no render view attached" in rejected["error"]["message"]
    finally:
        fixture.stop()
