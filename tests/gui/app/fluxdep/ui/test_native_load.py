"""Native input choices use real user input and visible dialog facts."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import pytest
from qtpy.QtCore import Qt
from zcu_tools.datafile import DataArray, load, save
from zcu_tools.gui.app.analysis_project.native_dialog import DeviceChoices
from zcu_tools.gui.app.fluxdep.ui.load_dialog import (
    LoadSpectrumDialog,
    SpectrumTypeChoices,
)

from tests._lab import synthetic_lab
from tests.gui._user_input import ComponentDriver
from tests.gui.app.analysis_project._native import native_spectrum_file

_DEVICES = DeviceChoices((), "unnamed_device", closed=False)
_TYPE_CHOICES = SpectrumTypeChoices(synthetic_lab().fluxdep_experiment_types)


@pytest.fixture(autouse=True)
def chooser_cwd(tmp_path, monkeypatch):
    """Send relative chooser paths without typing a hidden ancestor directory."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def native_dialog(qapp, tmp_path):
    """Show a standalone dialog with the default device for an empty collection."""
    path = native_spectrum_file(tmp_path / "valid.h5", None)
    dialog = LoadSpectrumDialog(
        {},
        _DEVICES,
        types=_TYPE_CHOICES,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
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


def test_native_read_failure_disables_submission_and_recovers(native_dialog, tmp_path):
    driver, valid = native_dialog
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


def test_native_device_menu_offers_numeric_snapshot_names(native_dialog, tmp_path):
    driver, _ = native_dialog
    path = native_spectrum_file(
        tmp_path / "snapshot.h5",
        {
            "coil": {"value": 0.2, "value_unit": "V"},
            "rf_source": {"value": "off"},
        },
    )
    driver.enter_text(object_name="load.file", value=str(path), commit=False)
    driver.press_key(Qt.Key.Key_Tab, object_name="load.file")
    with pytest.raises(LookupError):
        driver.choose_option(value="rf_source", object_name="native_device")
    driver.choose_option(value="coil", object_name="native_device")
    assert driver.observe(object_name="native_device").text == "coil"
    driver.enter_text(object_name="load.device.text", value="manual", commit=False)
    assert driver.observe("OK").enabled


def test_native_without_physical_coordinates_explains_disabled_load(
    native_dialog, tmp_path
):
    driver, path = native_dialog
    container = load(path)
    save(
        path,
        replace(container, vars={"signal": container.vars["signal"]}),
        replace=True,
    )
    driver.screenshot(tmp_path / "before-unmapped.png")
    driver.enter_text(object_name="load.file", value=path.name, commit=False)
    driver.press_key(Qt.Key.Key_Tab, object_name="load.file")
    driver.screenshot(tmp_path / "unmapped.png")
    assert not driver.observe("OK").enabled
    error = driver.observe(object_name="native_input_error")
    assert error.visible
    assert "coordinate" in error.text


def test_empty_native_axis_keeps_ok_disabled(native_dialog, tmp_path):
    driver, _ = native_dialog
    path = native_spectrum_file(tmp_path / "empty.h5", None, device_points=0)
    evidence = Path(os.environ.get("FLUXDEP_NATIVE_EVIDENCE", str(tmp_path)))
    driver.enter_text(object_name="load.file", value=path.name, commit=False)
    driver.press_key(Qt.Key.Key_Tab, object_name="load.file")
    driver.screenshot(evidence / "empty-native-axis.png")
    assert not driver.observe("OK").enabled
    error = driver.observe(object_name="native_input_error")
    assert error.visible
    assert "empty axis" in error.text


def test_native_unique_preselection_and_ambiguous_manual_selection(qapp, tmp_path):
    unique = native_spectrum_file(tmp_path / "unique.h5", None)
    container = load(unique)
    # A diagnostic matrix without physical coordinates is not a second spectrum.
    diagnostic = DataArray(container.vars["signal"].values, ("row", "column"))
    save(
        unique,
        replace(container, vars={**container.vars, "diagnostic": diagnostic}),
        replace=True,
    )
    ambiguous = tmp_path / "ambiguous.h5"
    save(
        ambiguous,
        replace(container, vars={**container.vars, "second": container.vars["signal"]}),
    )
    dialog = LoadSpectrumDialog(
        {},
        _DEVICES,
        types=_TYPE_CHOICES,
        recorded_device=synthetic_lab().recorded_flux_device,
    )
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


def test_native_axis_ambiguity_requires_explicit_choice(qapp, tmp_path):
    path = native_spectrum_file(tmp_path / "two-frequency-axes.h5", None)
    source = load(path)
    save(
        path,
        replace(
            source,
            vars={**source.vars, "bias": replace(source.vars["bias"], unit="GHz")},
        ),
        replace=True,
    )
    dialog = LoadSpectrumDialog(
        {},
        _DEVICES,
        types=_TYPE_CHOICES,
        recorded_device=synthetic_lab().recorded_flux_device,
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
        assert (
            "Choose a variable and device axis"
            in driver.observe(object_name="native_input_error").text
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
    native_spectrum_file(outside / "hidden.h5", None, experiment="synthetic/one-old")
    (runs / "a-link").symlink_to(outside, target_is_directory=True)
    (runs / "note.txt").touch()
    other = native_spectrum_file(runs / "a-other.h5", None, experiment="T1")
    native_spectrum_file(
        group / "a-one.h5",
        None,
        experiment="synthetic/one",
        point="q1",
        started_at="2026-12-15T12:00:00+00:00",
    )
    native_spectrum_file(group / "b-two.H5", None, experiment="synthetic/two-old")
    save(runs / "c-no-metadata.h5", replace(load(other), docs={}))
    copyfile(spectrum_hdf5[0], runs / "d-labber.hdf5")
    native_spectrum_file(runs / "e-two.hdf5", None, experiment="synthetic/two-freq")
    return runs


def test_folder_browse_filters_native_runs_and_can_visit_every_file(
    qapp, tmp_path, mixed_runs
):
    dialog = LoadSpectrumDialog(
        {},
        _DEVICES,
        types=replace(_TYPE_CHOICES, fallback="OneTone"),
        recorded_device=synthetic_lab().recorded_flux_device,
    )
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
        assert "synthetic/one" in info and "point q1" in info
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
