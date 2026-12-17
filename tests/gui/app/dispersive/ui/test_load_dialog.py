"""Tests for the dispersive file-selection and transpose request contract."""

from __future__ import annotations

import os
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from qtpy.QtCore import Qt
from zcu_tools.analysis.flux import DevicePeriod, FluxFrame
from zcu_tools.datafile import LabberData
from zcu_tools.gui.app.dispersive.ui.load_dialog import (
    LoadOnetoneDialog,
    LoadOnetoneRequest,
)

from tests._lab import synthetic_lab
from tests.gui._user_input import ComponentDriver
from tests.gui.app.analysis_project._native import native_spectrum_file

_FRAME = FluxFrame(0.0, {"bias": DevicePeriod(1.0, "A")})


_EXPERIMENTS = synthetic_lab().dispersive_experiments


def test_dialog_starts_with_no_file_and_disabled_ok(qapp):
    dialog = LoadOnetoneDialog(
        _FRAME,
        experiments=_EXPERIMENTS,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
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
    dialog = LoadOnetoneDialog(
        _FRAME,
        experiments=_EXPERIMENTS,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
    try:
        dialog.resize(1100, 700)
        dialog.show()
        qapp.processEvents()
        driver = ComponentDriver(dialog)
        driver.enter_text(object_name="load.file", value="", commit=False)
        driver.press_key(Qt.Key.Key_V, modifiers=Qt.KeyboardModifier.ControlModifier)
        driver.screenshot(tmp_path / "pasted-path.png")
        driver.press_key(Qt.Key.Key_Tab)
        driver.screenshot(tmp_path / "loaded-path.png")
        assert driver.plots().axes[0].ylabel == "Frequency"
        assert dialog.result_request() == LoadOnetoneRequest(path, "bias", False)
        driver.press_key(Qt.Key.Key_Backtab)
        driver.enter_text(object_name="load.file", value="", commit=False)
        driver.press_key(Qt.Key.Key_Tab)
        driver.screenshot(tmp_path / "cleared-path.png")
        assert dialog.result_request() is None
        assert not driver.observe("OK").enabled
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_file_chooser_and_predictor_device_use_visible_controls(
    qapp, onetone_hdf5, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    path = Path("spectrum.hdf5")
    copyfile(onetone_hdf5[0], path)
    evidence = Path(os.environ.get("DISPERSIVE_LOAD_EVIDENCE", str(tmp_path)))
    dialog = LoadOnetoneDialog(
        _FRAME,
        experiments=_EXPERIMENTS,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
    dialog.show()
    driver = ComponentDriver(dialog)
    try:
        driver.resize_window(1100, 700)
        driver.screenshot(evidence / "device-initial.png")
        driver.choose_file(
            "File…",
            path,
            chooser_title="Load spectrum",
            evidence=evidence / "device-chooser.png",
        )
        assert driver.text_input(object_name="load.file").text == str(tmp_path / path)
        assert driver.observe(object_name="native_device").text == "bias"
        driver.screenshot(evidence / "device-default.png")
        driver.enter_text(object_name="load.device.text", value="unknown", commit=False)
        assert (
            "predictor: bias" in driver.observe(object_name="native_input_error").text
        )
        assert not driver.observe("OK").enabled
        driver.screenshot(evidence / "device-invalid.png")
        driver.choose_option(value="bias", object_name="native_device")
        assert driver.observe("OK").enabled
        driver.screenshot(evidence / "device-corrected.png")
        driver.click("OK")
        assert not driver.visible().widgets
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("final_transposed", [False, True])
def test_transpose_toggle_flips_request(
    qapp, onetone_hdf5, tmp_path, final_transposed: bool
):
    path, *_ = onetone_hdf5
    dialog = LoadOnetoneDialog(
        _FRAME,
        experiments=_EXPERIMENTS,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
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
        # The selected mapping assigns the file's inner axis to frequency.
        assert transposed.xlim == pytest.approx(original.xlim)
        assert transposed.ylim == pytest.approx(original.ylim)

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
        assert dialog.result_request() == LoadOnetoneRequest(
            path, "bias", final_transposed
        )
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("source_format", ["labber", "native"])
def test_preview_names_assumed_zero_devices_without_blocking_load(
    qapp, tmp_path, onetone_hdf5, source_format
):
    without_snapshot = (
        onetone_hdf5[0]
        if source_format == "labber"
        else str(
            native_spectrum_file(
                tmp_path / "no-snapshot.h5", None, experiment="no-snapshot-test"
            )
        )
    )
    with_snapshot = native_spectrum_file(
        tmp_path / "recorded.h5",
        {
            "bias": {"value": 0.001, "value_unit": "A"},
            "coil": {"value": 0.002, "value_unit": "A"},
        },
    )
    evidence = Path(os.environ.get("DISPERSIVE_LOAD_EVIDENCE", str(tmp_path)))
    dialog = LoadOnetoneDialog(
        FluxFrame(
            0.0, {"bias": DevicePeriod(1.0, "A"), "coil": DevicePeriod(2.0, "A")}
        ),
        experiments=_EXPERIMENTS,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
    dialog.show()
    driver = ComponentDriver(dialog)
    try:
        driver.resize_window(1100, 700)
        driver.enter_text(object_name="load.file", value=str(with_snapshot))
        driver.screenshot(evidence / f"recorded-before-{source_format}.png")
        assert driver.observe("OK").enabled
        assert not any(
            "assuming zero" in widget.text for widget in driver.visible().widgets
        )

        driver.enter_text(object_name="load.file", value=without_snapshot)
        driver.screenshot(evidence / f"missing-snapshot-{source_format}.png")
        assert driver.observe(object_name="load.info").text.startswith(
            "Labber" if source_format == "labber" else "no-snapshot-test"
        )
        assert driver.observe("OK").enabled
        assert driver.observe("No recorded value for coil; assuming zero.").visible

        driver.choose_option(value="coil", object_name="native_device")
        assert driver.observe("OK").enabled
        assert driver.observe("No recorded value for bias; assuming zero.").visible
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("unrelated_unit", ["", 17])
def test_native_preview_ignores_an_unrelated_device_unit(
    qapp, tmp_path, unrelated_unit
):
    path = native_spectrum_file(
        tmp_path / "unrelated-device.h5",
        {
            "bias": {"value": 0.001, "value_unit": "A"},
            "unrelated": {"value": 0.1, "value_unit": unrelated_unit},
        },
    )
    dialog = LoadOnetoneDialog(
        _FRAME,
        experiments=_EXPERIMENTS,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
    dialog.show()
    driver = ComponentDriver(dialog)
    try:
        driver.enter_text(object_name="load.file", value=str(path))
        assert driver.observe("OK").enabled
        driver.click("OK")
        request = dialog.result_request()
        assert request is not None
        assert request.device == "bias"
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_labber_preview_reports_the_projection_error(qapp, tmp_path):
    path = tmp_path / "three-axes.hdf5"
    axes = [
        ("Device", "mA", np.array([0.0, 1.0])),
        ("Frequency", "Hz", np.array([4e9, 5e9, 6e9])),
        ("Power", "dBm", np.array([-10.0, 0.0])),
    ]
    LabberData(("Signal", "a.u.", np.ones((2, 3, 2))), axes).save(str(path))
    dialog = LoadOnetoneDialog(
        _FRAME,
        experiments=_EXPERIMENTS,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
    dialog.show()
    driver = ComponentDriver(dialog)
    try:
        driver.screenshot(tmp_path / "before-projection.png")
        driver.enter_text(object_name="load.file", value=str(path))
        driver.screenshot(tmp_path / "rejected-projection.png")
        assert not driver.observe("OK").enabled
        error = driver.observe(object_name="native_input_error")
        assert error.visible
        assert "Labber z shape (2, 3, 2)" in error.text
        assert "expected shape (3, 2)" in error.text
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
    dialog = LoadOnetoneDialog(
        _FRAME,
        experiments=_EXPERIMENTS,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
    dialog.show()
    driver = ComponentDriver(dialog)
    try:
        assert not driver.observe(object_name="load.axes").enabled
        driver.enter_text(object_name="load.file", value=str(path), commit=False)
        driver.press_key(Qt.Key.Key_Tab, object_name="load.file")
        driver.screenshot(evidence / "one-dimensional.png")
        error = driver.observe(object_name="native_input_error")
        assert error.visible
        assert "Labber spectrum requires two axes" in error.text
        assert "Frequency (Hz)" in driver.observe(object_name="load.info").text
        assert not driver.observe("OK").enabled
        assert dialog.result_request() is None
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()
