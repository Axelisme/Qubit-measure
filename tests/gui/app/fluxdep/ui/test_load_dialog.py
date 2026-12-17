"""Headless LoadSpectrumDialog tests for preview, transpose, and source choice."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QToolTip
from zcu_tools.gui.app.analysis_project.native_dialog import DeviceChoices
from zcu_tools.gui.app.fluxdep.ui.load_dialog import (
    LoadSpectrumDialog,
    SpectrumTypeChoices,
)
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests._lab import synthetic_lab
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import close_discarding_changes

_SOURCE_IDENTITY = "/datasets/entry/previous-run/data.h5"
_SOURCE_DISPLAY = "previous-run/data.h5"
_LOAD_SOURCE = "load.alignment_source"
_DEVICES = DeviceChoices((), "unnamed_device", closed=False)
_TYPE_CHOICES = SpectrumTypeChoices(synthetic_lab().fluxdep_experiment_types)


@pytest.fixture
def dialog(qapp):
    d = LoadSpectrumDialog(
        {_SOURCE_IDENTITY: (0.5, 1.5)},
        _DEVICES,
        types=_TYPE_CHOICES,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
    yield d
    # Retire focus/signals while the Python dialog is still owned by this fixture.
    d.close()
    d.deleteLater()


@pytest.fixture
def preview_dialog(qapp, spectrum_hdf5, monkeypatch):
    """Start the file chooser in the cwd used to resolve driver input."""
    with (
        TemporaryDirectory(prefix="spectrum-chooser-", dir=Path.cwd()) as directory,
        monkeypatch.context() as context,
    ):
        context.chdir(directory)
        filename = Path("spectrum with spaces.hdf5")
        copyfile(spectrum_hdf5[0], filename)
        d = LoadSpectrumDialog(
            {_SOURCE_IDENTITY: (0.5, 1.5)},
            _DEVICES,
            types=_TYPE_CHOICES,
            recorded_device=synthetic_lab().recorded_flux_device,
        )
        try:
            yield d, filename
        finally:
            d.close()
            d.deleteLater()
            qapp.processEvents()


@pytest.mark.parametrize("final_transposed", [False, True])
def test_preview_axis_labels_follow_transpose_and_restore(
    preview_dialog, qapp, tmp_path: Path, final_transposed: bool
):
    dialog, filename = preview_dialog
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)
    driver.resize_window(1100, 700)
    driver.screenshot(tmp_path / "initial.png")
    driver.choose_file(
        "File…",
        filename,
        chooser_title="Load spectrum",
        evidence=tmp_path / "chooser.png",
    )
    driver.screenshot(tmp_path / "original.png")
    original = driver.plots().axes[0]
    assert (original.xlabel, original.ylabel) == ("Device value (flux)", "Frequency")
    assert original.xlim == pytest.approx((-5.0, 5.0))
    assert original.ylim == pytest.approx((5e9, 6e9))

    assert driver.observe("Axis: X=Flux, Y=Frequency").checked is False
    driver.click("Axis: X=Flux, Y=Frequency")
    assert driver.observe("Axis: X=Frequency, Y=Flux").checked is True
    driver.screenshot(tmp_path / "transposed.png")
    transposed = driver.plots().axes[0]
    assert (transposed.xlabel, transposed.ylabel) == (
        "Frequency",
        "Device value (flux)",
    )
    # The selected mapping assigns the file's inner axis to frequency.
    assert transposed.xlim == pytest.approx(original.xlim)
    assert transposed.ylim == pytest.approx(original.ylim)

    driver.click("Axis: X=Frequency, Y=Flux")
    assert driver.observe("Axis: X=Flux, Y=Frequency").checked is False
    driver.screenshot(tmp_path / "restored.png")
    restored = driver.plots().axes[0]
    # Restore the displayed content, not tight_layout's floating-point pixel bounds.
    assert (restored.xlabel, restored.ylabel) == (original.xlabel, original.ylabel)
    assert restored.visible_curves == original.visible_curves
    assert restored.annotations == original.annotations
    assert restored.xlim == pytest.approx(original.xlim)
    assert restored.ylim == pytest.approx(original.ylim)

    if final_transposed:
        driver.click("Axis: X=Flux, Y=Frequency")
        driver.screenshot(tmp_path / "final-transposed.png")
    driver.click("OK")
    # The accepted dialog has no visible pixels to capture.
    assert not driver.visible().widgets
    request = dialog.result_request()
    assert request is not None
    assert request.transpose_axes is final_transposed


@pytest.mark.parametrize("layout", ["native", "labber"])
def test_preview_keeps_only_measured_traces(
    dialog, write_spectrum, tmp_path: Path, layout, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    evidence = Path(os.environ.get("FLUXDEP_NAN_EVIDENCE", str(tmp_path)))
    source = write_spectrum(
        "early-stop",
        np.array([[1j, 2j], [3j, 4j], [10j, np.nan], [np.nan, np.nan]]),
        layout,
    )
    invalid = write_spectrum("all-nan", np.full((4, 2), np.nan, dtype=complex), layout)
    dialog.show()
    driver = ComponentDriver(dialog)
    driver.resize_window(1100, 700)
    driver.screenshot(evidence / f"{layout}-initial.png")

    driver.choose_file(
        "File…",
        source.relative_to(tmp_path),
        chooser_title="Load spectrum",
        evidence=evidence / f"{layout}-chooser.png",
    )
    driver.screenshot(evidence / f"{layout}-trimmed.png")
    assert driver.observe("OK").enabled
    assert driver.plots().axes[0].xlim == pytest.approx((0.0, 1.0))
    assert driver.plots().axes[0].image_limits == ((1.0, 4.0),)

    driver.choose_file(
        "File…",
        invalid.relative_to(tmp_path),
        chooser_title="Load spectrum",
        evidence=evidence / f"{layout}-invalid-chooser.png",
    )
    driver.screenshot(evidence / f"{layout}-rejected.png")
    assert not driver.observe("OK").enabled
    error = driver.observe(object_name="native_input_error")
    assert error.visible and "No traces remain" in error.text


def test_swapped_labber_preview_validates_the_selected_trace_axis(
    dialog, write_spectrum, tmp_path: Path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    evidence = Path(os.environ.get("FLUXDEP_NAN_EVIDENCE", str(tmp_path)))
    source = write_spectrum(
        "swapped", np.array([[1j, 2j], [3j, 4j], [np.nan, np.nan]]), "swapped-labber"
    )
    dialog.show()
    driver = ComponentDriver(dialog)
    driver.resize_window(1100, 700)
    driver.screenshot(evidence / "swapped-initial.png")
    driver.choose_file(
        "File…",
        source.relative_to(tmp_path),
        chooser_title="Load spectrum",
        evidence=evidence / "swapped-chooser.png",
    )
    driver.screenshot(evidence / "swapped-rejected.png")
    assert not driver.observe("OK").enabled
    assert driver.observe("Axis: X=Flux, Y=Frequency").enabled

    driver.choose_option(object_name=_LOAD_SOURCE, value=_SOURCE_DISPLAY)
    driver.click("Axis: X=Flux, Y=Frequency")
    driver.screenshot(evidence / "swapped-trimmed.png")
    assert driver.observe("OK").enabled
    axes = driver.plots().axes[0]
    assert (axes.xlabel, axes.ylabel) == ("Frequency", "Device value (flux)")
    assert axes.xlim == pytest.approx((4e9, 5e9))
    assert axes.ylim == pytest.approx((0.0, 1.0))
    assert axes.image_limits == ((1.0, 4.0),)
    # At 0.5, the half line intersects the Device axis, not the GHz axis.
    # The integer line at 1.5 is outside the fixed Device extent.
    assert axes.visible_curves == 1

    driver.click("Axis: X=Frequency, Y=Flux")
    driver.screenshot(evidence / "swapped-back-to-rejected.png")
    assert not driver.observe("OK").enabled
    error = driver.observe(object_name="native_input_error")
    assert error.visible and "No traces remain" in error.text


@pytest.fixture
def alignment_source_window(qapp, cross_controller):
    source = cross_controller.state.get_spectrum("a")
    cross_controller.remove_spectrum("a")
    cross_controller.state.put_spectrum(replace(source, name=_SOURCE_IDENTITY))
    cross_controller.link_alignment("b", _SOURCE_IDENTITY)
    empty = cross_controller.state.get_spectrum("empty")
    cross_controller.remove_spectrum("empty")
    cross_controller.state.put_spectrum(replace(empty, aligned=False))
    window = MainWindow(cross_controller)
    window.resize(1100, 720)
    window.show()
    yield window
    close_discarding_changes(window)
    window.deleteLater()
    qapp.processEvents()


def test_add_spectrum_offers_independent_sources_and_loads_already_aligned(
    alignment_source_window, spectrum_hdf5, tmp_path
):
    driver = ComponentDriver(alignment_source_window)
    evidence = Path(os.environ.get("FLUXDEP_SPECTRUM_EVIDENCE", str(tmp_path)))
    driver.click("Add spectrum…")
    dialog = driver.dialog("Load spectrum")
    try:
        assert dialog.observe("Alignment source:").visible
        assert dialog.observe(object_name=_LOAD_SOURCE).text == "None"
        dialog.enter_text(value=spectrum_hdf5[0], object_name="load.file", commit=False)
        dialog.press_key(Qt.Key.Key_Tab, object_name="load.file")
        dialog.choose_option(object_name="load.type", value="OneTone")
        dialog.screenshot(evidence / "load-source-none.png")
        for ineligible in ("b", "empty"):
            with pytest.raises(LookupError):
                dialog.choose_option(object_name=_LOAD_SOURCE, value=ineligible)
        dialog.choose_option(object_name=_LOAD_SOURCE, value=_SOURCE_DISPLAY)
        assert dialog.observe(object_name=_LOAD_SOURCE).text == _SOURCE_DISPLAY
        assert dialog.plots().axes[0].visible_curves == 2
        dialog.screenshot(evidence / "load-source-preview.png")
    except Exception:
        dialog.click("Cancel")
        raise
    dialog.click("OK")
    assert driver.observe(object_name="fluxdep.stage.align").text.endswith("Align ✓")
    assert driver.observe(object_name="fluxdep.stage.align").checked
    assert not driver.observe(object_name="fluxdep.stage.sample").checked
    assert driver.observe(object_name="fluxdep.spectrum.select").text.endswith(
        "OneTone · aligned · 0 pts"
    )
    assert (
        driver.observe(object_name="fluxdep.picker.alignment_source").text
        == _SOURCE_DISPLAY
    )
    driver.screenshot(evidence / "load-source-aligned.png")


def test_alignment_source_option_shows_full_identity(dialog, tmp_path):
    dialog.show()
    driver = ComponentDriver(dialog)
    evidence = Path(os.environ.get("FLUXDEP_SPECTRUM_EVIDENCE", str(tmp_path)))
    driver.click(object_name=_LOAD_SOURCE)
    try:
        assert (
            driver.hover_option(
                "Alignment source:",
                _SOURCE_DISPLAY,
                evidence=evidence / "load-source-tooltip.png",
            )
            == _SOURCE_IDENTITY
        )
    finally:
        # Qt owns the tooltip; request dismissal and wait for the visible result.
        QToolTip.hideText()
        qt_until(lambda: driver.visible_tooltip() is None, label="tooltip dismissed")


def test_builds_with_no_file(dialog):
    dialog.show()
    assert dialog.result_request() is None
    assert not ComponentDriver(dialog).observe("OK").enabled


def test_load_choices_accept_an_edited_device_name(preview_dialog, tmp_path):
    dialog, filename = preview_dialog
    evidence = Path(os.environ.get("FLUXDEP_SPECTRUM_EVIDENCE", str(tmp_path)))
    dialog.show()
    driver = ComponentDriver(dialog)
    driver.resize_window(1100, 700)
    driver.screenshot(evidence / "device-initial.png")
    driver.choose_file(
        "File…",
        filename,
        chooser_title="Load spectrum",
        evidence=evidence / "device-chooser.png",
    )
    assert driver.text_input(object_name="load.file").text == str(Path.cwd() / filename)
    assert driver.observe(object_name="load.type").text == "TwoTone"
    assert driver.observe(object_name="native_device").text == "unnamed_device"
    driver.screenshot(evidence / "device-default.png")
    driver.choose_option(object_name=_LOAD_SOURCE, value=_SOURCE_DISPLAY)
    driver.enter_text(object_name="load.device.text", value="bias", commit=False)
    assert driver.observe(_SOURCE_DISPLAY).visible
    assert driver.observe(object_name="native_device").text == "bias"
    assert driver.observe("OK").enabled
    driver.screenshot(evidence / "device-edited.png")
    driver.click("OK")
    assert not driver.visible().widgets
