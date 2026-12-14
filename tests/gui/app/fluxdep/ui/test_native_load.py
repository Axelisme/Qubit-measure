"""Native input choices use real user input and visible dialog facts."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from qtpy.QtCore import Qt
from zcu_tools.analysis.flux import ComponentFluxContext, DevicePeriod, FluxFrame
from zcu_tools.datafile import Axis, load, save
from zcu_tools.gui.app.fluxdep.ui.load_dialog import LoadSpectrumDialog

from tests.gui._user_input import ComponentDriver
from tests.gui.app.analysis_project._native import native_spectrum_file


@pytest.fixture(autouse=True)
def chooser_cwd(tmp_path, monkeypatch):
    """Send relative chooser paths without typing a hidden ancestor directory."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def uncalibrated_native_dialog(qapp, tmp_path):
    """Show native loading without a calibrated component frame."""
    path = native_spectrum_file(tmp_path / "valid.h5", None)
    context = ComponentFluxContext(None, "bias", {"bias": "A"})
    dialog = LoadSpectrumDialog({}, flux_context=context)
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)
    try:
        yield driver, path
    finally:
        driver.click("Cancel")
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_native_uncalibrated_context_preserves_source_unit(
    uncalibrated_native_dialog, tmp_path
):
    driver, path = uncalibrated_native_dialog
    driver.screenshot(tmp_path / "initial.png")
    driver.choose_file(
        "File…",
        path.relative_to(tmp_path),
        chooser_title="Load spectrum",
        evidence=tmp_path / "chooser.png",
    )
    driver.screenshot(tmp_path / "uncalibrated.png")
    assert driver.observe(object_name="native_device").text == "unnamed_device"
    assert driver.observe("OK").enabled
    assert any(
        widget.kind == "QLabel" and widget.text == "A"
        for widget in driver.visible().widgets
    ), "The uncalibrated native source must display its A axis unit"


def test_native_read_failure_disables_submission_and_recovers(
    uncalibrated_native_dialog, tmp_path
):
    driver, valid = uncalibrated_native_dialog
    broken = tmp_path / "broken.h5"
    broken.write_bytes(b"not an HDF5 file")
    driver.screenshot(tmp_path / "initial.png")
    driver.choose_file(
        "File…",
        valid.relative_to(tmp_path),
        chooser_title="Load spectrum",
        evidence=tmp_path / "valid-chooser.png",
    )
    driver.screenshot(tmp_path / "valid.png")
    assert driver.observe("OK").enabled

    driver.choose_file(
        "File…",
        broken.relative_to(tmp_path),
        chooser_title="Load spectrum",
        evidence=tmp_path / "broken-chooser.png",
    )
    driver.screenshot(tmp_path / "broken.png")
    error = driver.observe(object_name="native_input_error")
    assert error.visible
    assert "file signature" in error.text
    assert not driver.observe("OK").enabled
    for name in ("native_variable", "native_device_axis"):
        control = driver.observe(object_name=name)
        assert not control.enabled
        assert control.text == ""
    assert not driver.observe(object_name="native_device").enabled

    driver.choose_file(
        "File…",
        valid.relative_to(tmp_path),
        chooser_title="Load spectrum",
        evidence=tmp_path / "recovery-chooser.png",
    )
    driver.screenshot(tmp_path / "recovered.png")
    assert driver.observe("OK").enabled
    assert driver.observe(object_name="native_input_error").text == ""
    assert driver.observe(object_name="native_variable").text == "signal"
    assert driver.observe(object_name="native_variable").enabled
    assert driver.observe(object_name="native_device_axis").text == "bias"
    assert driver.observe(object_name="native_device_axis").enabled
    assert driver.observe(object_name="native_device").text == "unnamed_device"
    assert driver.observe("A").visible


def test_native_unique_preselection_and_ambiguous_manual_selection(qapp, tmp_path):
    unique = native_spectrum_file(tmp_path / "unique.h5", None)
    container = load(unique)
    ambiguous = tmp_path / "ambiguous.h5"
    save(
        ambiguous,
        replace(container, vars={**container.vars, "second": container.vars["signal"]}),
    )
    dialog = LoadSpectrumDialog({})
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)
    try:
        assert not driver.observe(object_name="load.axes").enabled
        driver.screenshot(tmp_path / "before-native.png")
        driver.choose_file(
            "File…",
            unique.relative_to(tmp_path),
            chooser_title="Load spectrum",
            evidence=tmp_path / "unique-chooser.png",
        )
        driver.screenshot(tmp_path / "unique.png")
        assert (
            driver.observe(object_name="load.axes").text == "Axis: X=Flux, Y=Frequency"
        )
        assert driver.observe(object_name="load.axes").checked is False
        assert not driver.observe(object_name="load.axes").enabled
        assert driver.observe(object_name="native_variable").text == "signal"
        assert driver.observe(object_name="native_device_axis").text == "bias"
        assert driver.observe(object_name="native_device").text == "unnamed_device"
        assert driver.observe("A").visible
        assert driver.observe("OK").enabled

        driver.choose_file(
            "File…",
            ambiguous.relative_to(tmp_path),
            chooser_title="Load spectrum",
            evidence=tmp_path / "ambiguous-chooser.png",
        )
        driver.screenshot(tmp_path / "ambiguous.png")
        assert driver.observe(object_name="native_variable").text == "(choose variable)"
        assert not driver.observe("OK").enabled
        driver.select_combo("second", object_name="native_variable")
        driver.screenshot(tmp_path / "manual.png")
        assert driver.observe(object_name="native_device_axis").text == "bias"
        assert driver.observe("OK").enabled
    finally:
        driver.click("Cancel")
        dialog.deleteLater()
        qapp.processEvents()


def test_native_axis_ambiguity_requires_explicit_choice_and_shows_context_error(
    qapp, tmp_path
):
    path = native_spectrum_file(tmp_path / "two-frequency-axes.h5", None)
    source = load(path)
    variable = source.vars["signal"]
    save(
        path,
        replace(
            source,
            vars={
                "signal": replace(
                    variable,
                    axes=(
                        Axis("bias", "GHz", np.array([0.001, 0.002])),
                        variable.axes[1],
                    ),
                )
            },
        ),
        replace=True,
    )
    dialog = LoadSpectrumDialog(
        {},
        context_error="No component flux provider configured for component 'Q1' (kind 'qubit/fluxonium')",
    )
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)
    try:
        driver.choose_file(
            "File…",
            path.relative_to(tmp_path),
            chooser_title="Load spectrum",
            evidence=tmp_path / "chooser.png",
        )
        driver.screenshot(tmp_path / "axis-required.png")
        assert driver.observe(object_name="native_device_axis").text == "(choose axis)"
        assert not driver.observe("OK").enabled
        assert "Q1" in driver.observe(object_name="native_input_error").text
        assert (
            "qubit/fluxonium" in driver.observe(object_name="native_input_error").text
        )
        driver.select_combo("bias", object_name="native_device_axis")
        driver.screenshot(tmp_path / "axis-selected.png")
        assert driver.observe("OK").enabled
        assert driver.observe(object_name="native_device").text == "unnamed_device"
    finally:
        driver.click("Cancel")
        dialog.deleteLater()
        qapp.processEvents()


@pytest.fixture
def mixed_runs(tmp_path, spectrum_hdf5) -> Path:
    """Synthetic mixed sources; the first accepted file is nested in a subfolder."""
    runs = tmp_path / "runs"
    group = runs / "b-group"
    group.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    native_spectrum_file(outside / "hidden.h5", None, experiment="OneTone/flux")
    (runs / "a-link").symlink_to(outside, target_is_directory=True)
    (runs / "note.txt").touch()
    other = native_spectrum_file(runs / "a-other.h5", None, experiment="T1")
    native_spectrum_file(
        group / "a-one.h5",
        None,
        experiment="onetone/flux_dep",
        point="q1",
        started_at="2026-12-15T12:00:00+00:00",
    )
    native_spectrum_file(group / "b-two.H5", None, experiment="TwoTone/flux")
    save(runs / "c-no-metadata.h5", replace(load(other), docs={}))
    copyfile(spectrum_hdf5[0], runs / "d-labber.hdf5")
    native_spectrum_file(runs / "e-two.hdf5", None, experiment="twotone/flux_dep/freq")
    return runs


def test_folder_browse_filters_native_runs_and_can_visit_every_file(
    qapp, tmp_path, mixed_runs
):
    dialog = LoadSpectrumDialog({}, last_type="OneTone")
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)

    evidence = (
        Path(os.environ.get("FLUXDEP_SPECTRUM_EVIDENCE", str(tmp_path)))
        / "folder-navigation"
    )

    def check_file(
        index: int, path: str, shot: str, spec_type: str | None = None
    ) -> None:
        driver.screenshot(evidence / f"{shot}.png")
        assert driver.observe(object_name="load.position").text == f"{index} / 6"
        assert driver.text_input(object_name="load.file").text == str(mixed_runs / path)
        if spec_type is not None:
            assert driver.observe(object_name="load.type").text == spec_type

    try:
        driver.screenshot(evidence / "folder-initial.png")
        driver.enter_text(object_name="load.file", value=str(mixed_runs), commit=False)
        driver.press_key(Qt.Key.Key_Tab, object_name="load.file")
        check_file(2, "b-group/a-one.h5", "folder-first", "OneTone")
        info = driver.observe(object_name="load.info").text
        assert "onetone/flux_dep" in info and "point q1" in info
        assert "2026-12-15T12:00:00+00:00" in info
        assert not driver.observe(object_name="load.axes").enabled
        assert driver.observe("OK").enabled
        driver.click("▶")
        check_file(3, "b-group/b-two.H5", "folder-old-two", "TwoTone")
        assert "point —" in driver.observe(object_name="load.info").text
        driver.click("▶")
        check_file(6, "e-two.hdf5", "folder-last", "TwoTone")
        driver.click("▶")
        check_file(6, "e-two.hdf5", "folder-boundary", "TwoTone")
        assert "No more matching files" in driver.observe(object_name="load.hint").text
        driver.click("◀")
        check_file(3, "b-group/b-two.H5", "folder-back")
        driver.click("Skip other experiments")
        driver.click("▶")
        check_file(4, "c-no-metadata.h5", "folder-unfiltered", "OneTone")
        driver.click("▶")
        check_file(5, "d-labber.hdf5", "folder-labber", "OneTone")
        assert "Frequency (Hz)" in driver.observe(object_name="load.info").text
        assert driver.observe(object_name="load.axes").enabled
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_native_device_choice_uses_injected_default_and_units(qapp, tmp_path):
    path = native_spectrum_file(tmp_path / "data.h5", None)
    context = ComponentFluxContext(
        FluxFrame(
            0.25, {"bias": DevicePeriod(1.0, "A"), "coil": DevicePeriod(2.0, "A")}
        ),
        "bias",
        {"bias": "A", "coil": "A"},
    )
    dialog = LoadSpectrumDialog({}, flux_context=context)
    dialog.show()
    qapp.processEvents()
    driver = ComponentDriver(dialog)
    try:
        driver.choose_file(
            "File…",
            path.relative_to(tmp_path),
            chooser_title="Load spectrum",
            evidence=tmp_path / "chooser.png",
        )
        driver.screenshot(tmp_path / "default-bias.png")
        assert driver.observe(object_name="native_device").text == "bias"
        assert driver.observe("OK").enabled
        driver.select_combo("coil", object_name="native_device")
        driver.screenshot(tmp_path / "selected-coil.png")
        assert driver.observe(object_name="native_device").text == "coil"
        assert driver.observe("A").visible
    finally:
        driver.click("Cancel")
        dialog.deleteLater()
        qapp.processEvents()
