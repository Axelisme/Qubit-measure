"""Tests for the dispersive file-selection and transpose request contract."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QFileDialog, QPushButton
from zcu_tools.datafile import LabberData
from zcu_tools.gui.app.analysis_project.native_dialog import NativeDeviceChoices
from zcu_tools.gui.app.dispersive.ui.load_dialog import (
    LoadOnetoneDialog,
    LoadOnetoneRequest,
)

from tests.gui._user_input import ComponentDriver
from tests.gui.app.analysis_project._native import native_spectrum_file


def _button(dialog: LoadOnetoneDialog, text: str) -> QPushButton:
    return next(
        button for button in dialog.findChildren(QPushButton) if button.text() == text
    )


def test_dialog_starts_with_no_file_and_disabled_ok(qapp):
    dialog = LoadOnetoneDialog()
    dialog.show()
    try:
        assert dialog.result_request() is None
        assert not ComponentDriver(dialog).observe("OK").enabled
    finally:
        dialog.close()
        dialog.deleteLater()


def test_pasted_path_loads_on_focus_loss_and_clearing_removes_selection(
    qapp, onetone_hdf5, tmp_path
):
    path, *_ = onetone_hdf5
    qapp.clipboard().setText(path)
    dialog = LoadOnetoneDialog()
    try:
        dialog.resize(1100, 700)
        dialog.show()
        qapp.processEvents()
        driver = ComponentDriver(dialog)
        driver.enter_text("", value="", commit=False)
        driver.press_key(Qt.Key.Key_V, modifiers=Qt.KeyboardModifier.ControlModifier)
        driver.screenshot(tmp_path / "pasted-path.png")
        driver.press_key(Qt.Key.Key_Tab)
        driver.screenshot(tmp_path / "loaded-path.png")
        assert driver.plots().axes[0].ylabel == "Frequency"
        assert dialog.result_request() == LoadOnetoneRequest(path, False)
        driver.press_key(Qt.Key.Key_Backtab)
        driver.enter_text("", value="", commit=False)
        driver.press_key(Qt.Key.Key_Tab)
        driver.screenshot(tmp_path / "cleared-path.png")
        assert dialog.result_request() is None
        assert not driver.observe("OK").enabled
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_result_request_after_file_chosen(qapp, onetone_hdf5, monkeypatch):
    path, *_ = onetone_hdf5
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *args, **kwargs: (path, "")
    )
    dialog = LoadOnetoneDialog()
    _button(dialog, "File…").click()
    assert dialog.result_request() == LoadOnetoneRequest(path, False)


@pytest.mark.parametrize("final_transposed", [False, True])
def test_transpose_toggle_flips_request(
    qapp, onetone_hdf5, tmp_path, final_transposed: bool
):
    path, *_ = onetone_hdf5
    dialog = LoadOnetoneDialog()
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)
    try:
        driver.resize_window(1100, 700)
        driver.screenshot(tmp_path / "initial.png")
        driver.enter_text(object_name="load.file", value=path, commit=False)
        driver.screenshot(tmp_path / "entered-path.png")
        driver.press_key(Qt.Key.Key_Tab)
        driver.screenshot(tmp_path / "original.png")
        original = driver.plots().axes[0]
        assert (original.xlabel, original.ylabel) == (
            "Device value (flux)",
            "Frequency",
        )
        assert driver.observe("Axis: X=Flux, Y=Frequency").checked is False

        driver.click("Axis: X=Flux, Y=Frequency")
        driver.screenshot(tmp_path / "transposed.png")
        assert driver.observe("Axis: X=Frequency, Y=Flux").checked is True
        transposed = driver.plots().axes[0]
        assert (transposed.xlabel, transposed.ylabel) == (
            "Frequency",
            "Device value (flux)",
        )
        assert transposed.xlim == pytest.approx(original.ylim)
        assert transposed.ylim == pytest.approx(original.xlim)

        driver.click("Axis: X=Frequency, Y=Flux")
        driver.screenshot(tmp_path / "restored.png")
        assert driver.observe("Axis: X=Flux, Y=Frequency").checked is False
        restored = driver.plots().axes[0]
        assert (restored.xlabel, restored.ylabel) == (original.xlabel, original.ylabel)
        assert restored.xlim == pytest.approx(original.xlim)
        assert restored.ylim == pytest.approx(original.ylim)
        if final_transposed:
            driver.click("Axis: X=Flux, Y=Frequency")
            driver.screenshot(tmp_path / "final-transposed.png")
        driver.click("OK")
        # The accepted dialog has no visible pixels to capture.
        assert not driver.visible().widgets
        assert dialog.result_request() == LoadOnetoneRequest(path, final_transposed)
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_one_dimensional_labber_preview_cannot_be_submitted(qapp, tmp_path):
    path = tmp_path / "one-axis.hdf5"
    frequency = np.array([5e9, 6e9])
    LabberData(("Signal", "a.u.", np.ones(2)), [("Frequency", "Hz", frequency)]).save(
        str(path)
    )
    evidence = Path(os.environ.get("DISPERSIVE_LOAD_EVIDENCE", str(tmp_path)))
    dialog = LoadOnetoneDialog()
    dialog.show()
    driver = ComponentDriver(dialog)
    try:
        assert not driver.observe(object_name="load.axes").enabled
        driver.enter_text(object_name="load.file", value=str(path), commit=False)
        driver.press_key(Qt.Key.Key_Tab, object_name="load.file")
        driver.screenshot(evidence / "one-dimensional.png")
        assert "Not a 2D spectrum" in driver.plots().axes[0].annotations
        assert "Frequency (Hz)" in driver.observe(object_name="load.info").text
        assert not driver.observe("OK").enabled
        assert dialog.result_request() is None
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_native_choices_come_from_predictor_and_are_editable(
    qapp, tmp_path, monkeypatch
):
    path = native_spectrum_file(tmp_path / "native.h5", {})
    monkeypatch.chdir(tmp_path)
    dialog = LoadOnetoneDialog(
        choices=NativeDeviceChoices({"bias": "A", "coil": "V"}, default_device="bias"),
    )
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)
    try:
        driver.screenshot(tmp_path / "before.png")
        driver.choose_file(
            "File…",
            path.relative_to(tmp_path),
            chooser_title="Load spectrum",
            evidence=tmp_path / "chooser.png",
        )
        driver.screenshot(tmp_path / "preselected.png")
        assert driver.observe(object_name="native_variable").text == "signal"
        assert driver.observe(object_name="native_device_axis").text == "bias"
        assert driver.observe(object_name="native_device").text == "bias"
        assert driver.observe("OK").enabled
        driver.select_combo("coil", object_name="native_device")
        driver.screenshot(tmp_path / "selected-coil.png")
        assert driver.observe(object_name="native_device").text == "coil"
        assert driver.observe("V").visible
    finally:
        driver.click("Cancel")
        dialog.deleteLater()
        qapp.processEvents()
