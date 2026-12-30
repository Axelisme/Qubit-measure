from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QFileDialog
from zcu_tools.datafile import DataArray, load, save
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.lab import SpectrumLoadLab
from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpectrumEntry
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests._lab import synthetic_lab
from tests.gui._user_input import ComponentDriver, deliver_file_choice
from tests.gui.app.analysis_project._native import native_spectrum_file
from tests.gui.app.fluxdep._window import SPECTRUM_CHOICE, close_discarding_changes

_FILE = "load.file"
_TYPE = "load.type"
_DEVICE = "native_device"
_ERROR = "native_input_error"
_ALIGN = "fluxdep.stage.align"
_SOURCE = "/archive/qubits/previous-run/data.h5"
_SHORT = "previous-run/data.h5"


@pytest.fixture
def controller() -> Controller:
    return Controller(FluxDepState())


@pytest.fixture
def window(
    qapp, controller: Controller, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ComponentDriver]:
    monkeypatch.chdir(tmp_path)
    lab = synthetic_lab()
    view = MainWindow(
        controller,
        load_lab=SpectrumLoadLab(
            lab.fluxdep_experiment_types, lab.recorded_flux_device
        ),
    )
    view.resize(1100, 780)
    view.show()
    driver = ComponentDriver(view)
    try:
        yield driver
    finally:
        if any(item.title == "Load spectrum" for item in driver.dialogs()):
            driver.dialog("Load spectrum").click("Cancel")
        close_discarding_changes(view)
        view.deleteLater()
        qapp.processEvents()


def _open(driver: ComponentDriver) -> ComponentDriver:
    driver.click("Add spectrum…")
    return driver.dialog("Load spectrum")


def _file(dialog: ComponentDriver, path: Path) -> None:
    dialog.choose_file("File…", path, chooser_title="Load spectrum")
    assert dialog.text_input(object_name=_FILE).text == str(path.absolute())


def _cancel_file(dialog: ComponentDriver, expected_directory: Path) -> None:
    def answer(chooser: QFileDialog, check_active: Callable[[], None]) -> None:
        check_active()
        driver = ComponentDriver(chooser)
        assert driver.observe(object_name="lookInCombo").text == str(expected_directory)
        driver.click("Cancel")

    deliver_file_choice("Load spectrum", lambda: dialog.click("File…"), answer)


def test_add_previews_and_opens_align(window: ComponentDriver, tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    native_spectrum_file(run / "scan.h5", None, experiment="synthetic/one")
    dialog = _open(window)
    assert not dialog.observe("OK").enabled
    _file(dialog, Path("run/scan.h5"))
    assert dialog.observe("OK").enabled
    view = dialog.plots().axes[0]
    assert view.xlim == pytest.approx((0.001, 0.002))
    assert view.image_limits == ((1.0, 6.0),)

    _cancel_file(dialog, run)
    assert dialog.text_input(object_name=_FILE).text == str(run / "scan.h5")
    assert dialog.observe("OK").enabled
    dialog.click("OK")
    assert window.dialogs() == ()
    assert (
        window.observe(object_name=SPECTRUM_CHOICE).text
        == "1/1 · run/scan.h5 — OneTone · aligned · 0 pts"
    )
    assert window.observe(object_name=_ALIGN).checked


def test_bad_file_shows_reason_and_replacement_restores_preview(
    window: ComponentDriver, tmp_path: Path
) -> None:
    (tmp_path / "broken.h5").write_bytes(b"not HDF5")
    native_spectrum_file(tmp_path / "readable.h5", None)
    dialog = _open(window)
    _file(dialog, Path("readable.h5"))
    assert dialog.observe("OK").enabled
    _file(dialog, Path("broken.h5"))
    error = dialog.observe(object_name=_ERROR)
    assert error.visible and "file signature" in error.text
    assert not dialog.observe("OK").enabled
    for name in ("native_variable", "native_device_axis"):
        control = dialog.observe(object_name=name)
        assert (control.enabled, control.text) == (False, "")
    assert not dialog.observe(object_name=_DEVICE).enabled

    _file(dialog, Path("readable.h5"))
    assert dialog.observe(object_name=_ERROR).text == ""
    assert dialog.observe(object_name="native_variable").text == "signal"
    assert dialog.observe(object_name="native_device_axis").text == "bias"
    assert dialog.observe("OK").enabled


@pytest.fixture
def alignment_source(controller: Controller) -> None:
    bias = np.array([0.0, 1.0, 2.0, 3.0])
    for name in (_SOURCE, "follower", "unaligned"):
        controller.state.put_spectrum(
            SpectrumEntry(
                name=name,
                spec_type="OneTone",
                raw={
                    "dev_values": bias,
                    "fluxs": bias,
                    "freqs": np.array([4.0, 5.0]),
                    "signals": np.ones((4, 2), dtype=complex),
                },
                points={"dev_values": np.empty(0), "freqs": np.empty(0)},
            )
        )
    controller.set_alignment(_SOURCE, 0.25, 0.75)
    controller.link_alignment("follower", _SOURCE)


def test_labber_axes_recompute_preview_and_load_follows_source(
    window: ComponentDriver,
    alignment_source: None,
    write_spectrum: Callable[[str, np.ndarray, str], Path],
) -> None:
    path = write_spectrum(
        "swapped", np.array([[1j, 2j], [3j, 4j], [np.nan, np.nan]]), "swapped-labber"
    )
    dialog = _open(window)
    _file(dialog, Path(path.name))
    assert not dialog.observe("OK").enabled
    assert "No traces remain" in dialog.observe(object_name=_ERROR).text
    dialog.click("Axis: X=Flux, Y=Frequency")
    assert dialog.observe("Axis: X=Frequency, Y=Flux").checked
    assert dialog.observe("OK").enabled
    axes = dialog.plots().axes[0]
    assert (axes.xlabel, axes.ylabel) == ("Frequency", "Device value (flux)")
    assert axes.xlim == pytest.approx((4e9, 5e9))
    assert axes.ylim == pytest.approx((0.0, 1.0))
    assert axes.image_limits == ((1.0, 4.0),)

    source = "load.alignment_source"
    assert dialog.observe(object_name=source).text == "None"
    assert axes.visible_curves == 0
    for ineligible in ("follower", "unaligned"):
        with pytest.raises(LookupError):
            dialog.choose_option(object_name=source, value=ineligible)
    dialog.click(object_name=source)
    assert dialog.hover_option("Alignment source:", _SHORT) == _SOURCE
    dialog.click(object_name=source)
    assert dialog.observe(object_name=source).text == "None"
    dialog.choose_option(object_name=source, value=_SHORT)
    assert dialog.observe(object_name=source).text == _SHORT
    assert dialog.plots().axes[0].visible_curves == 2
    dialog.click("OK")
    assert window.dialogs() == ()
    assert window.observe(object_name=_ALIGN).checked
    assert window.observe(object_name=_ALIGN).text == "1 Align ✓"
    assert window.observe(object_name="fluxdep.picker.alignment_source").text == _SHORT
    assert float(window.text_input(object_name="fluxdep.picker.half").text) == 0.25
    assert float(window.text_input(object_name="fluxdep.picker.integer").text) == 0.75
    assert window.observe(object_name=SPECTRUM_CHOICE).text.endswith(
        "TwoTone · aligned · 0 pts"
    )


def test_choose_native_variable_and_axis_before_loading(
    window: ComponentDriver, tmp_path: Path
) -> None:
    unique = native_spectrum_file(tmp_path / "unique.h5", None)
    container = load(unique)
    signal = container.vars["signal"]
    # A diagnostic matrix without coordinates is not a second spectrum.
    diagnostic = DataArray(signal.values, ("row", "column"))
    save(
        unique,
        replace(container, vars={**container.vars, "diagnostic": diagnostic}),
        replace=True,
    )
    # Either axis of these spectra can be the frequency.
    two_axes = {
        **container.vars,
        "bias": replace(container.vars["bias"], unit="GHz"),
        "second": signal,
    }
    save(tmp_path / "ambiguous.h5", replace(container, vars=two_axes))
    dialog = _open(window)
    _file(dialog, Path(unique.name))
    assert dialog.observe(object_name="native_variable").text == "signal"
    assert dialog.observe(object_name="native_device_axis").text == "bias"
    assert dialog.observe("OK").enabled
    # Taking the frequency axis as the device leaves bias, in A, as the frequency.
    dialog.choose_option(object_name="native_device_axis", value="frequency")
    assert "Invalid frequency unit 'A'" in dialog.observe(object_name=_ERROR).text
    assert not dialog.observe("OK").enabled

    _file(dialog, Path("ambiguous.h5"))
    assert dialog.observe(object_name="native_variable").text == "(choose variable)"
    assert not dialog.observe("OK").enabled
    assert (
        "Choose a variable and device axis" in dialog.observe(object_name=_ERROR).text
    )
    dialog.choose_option(object_name="native_variable", value="second")
    assert dialog.observe(object_name="native_device_axis").text == "(choose axis)"
    assert not dialog.observe("OK").enabled
    dialog.choose_option(object_name="native_device_axis", value="bias")
    assert dialog.observe("OK").enabled
    assert dialog.plots().axes[0].image_limits == ((1.0, 6.0),)


def test_folder_skip_and_type_defaults_survive_reopening(
    window: ComponentDriver, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    for filename, experiment in (
        ("a.h5", "synthetic/one-old"),
        ("b.h5", "T1"),
        ("c.h5", "synthetic/two"),
    ):
        native_spectrum_file(runs / filename, None, experiment=experiment)

    def choose_folder(chooser: QFileDialog, check_active: Callable[[], None]) -> None:
        check_active()
        view = ComponentDriver(chooser)
        view.enter_text(value="runs", object_name="fileNameEdit", commit=False)
        view.click("&Choose")

    dialog = _open(window)
    deliver_file_choice(
        "Load spectra from folder", lambda: dialog.click("Folder…"), choose_folder
    )
    assert dialog.observe(object_name="load.position").text == "1 / 3"
    assert dialog.observe(object_name=_TYPE).text == "OneTone"
    dialog.click("OK")
    assert window.dialogs() == ()
    assert window.observe(object_name=SPECTRUM_CHOICE).text.startswith(
        "1/1 · runs/a.h5"
    )

    dialog = _open(window)
    assert dialog.observe(object_name="load.position").text == "1 / 3"
    assert "▶ to continue" in dialog.observe(object_name="load.info").text
    assert not dialog.observe("OK").enabled
    dialog.click("▶")
    assert dialog.observe(object_name="load.position").text == "3 / 3"
    assert dialog.observe(object_name=_TYPE).text == "TwoTone"
    assert "· point — ·" in dialog.observe(object_name="load.info").text
    dialog.click("◀")
    assert dialog.observe(object_name="load.position").text == "1 / 3"
    dialog.click("▶")
    assert dialog.observe(object_name="load.position").text == "3 / 3"
    dialog.click("▶")
    assert "No more matching files" in dialog.observe(object_name="load.hint").text
    assert dialog.observe(object_name="load.position").text == "3 / 3"
    dialog.click("Skip other experiments")
    assert not dialog.observe("Skip other experiments").checked
    dialog.click("◀")
    assert dialog.text_input(object_name=_FILE).text == str(runs / "b.h5")
    assert dialog.observe(object_name=_TYPE).text == "OneTone"
    dialog.choose_option(object_name=_TYPE, value="TwoTone")
    assert dialog.observe(object_name=_TYPE).text == "TwoTone"
    dialog.click("Cancel")
    assert window.dialogs() == ()

    dialog = _open(window)
    assert dialog.observe(object_name="load.position").text == "2 / 3"
    assert dialog.observe(object_name=_TYPE).text == "OneTone"


def test_typed_folder_lists_nested_files_and_opens_every_format_without_skip(
    window: ComponentDriver,
    tmp_path: Path,
    write_spectrum: Callable[[str, np.ndarray, str], Path],
) -> None:
    runs = tmp_path / "runs"
    (runs / "a-group").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    native_spectrum_file(outside / "linked.h5", None, experiment="synthetic/one")
    (runs / "0-link").symlink_to(outside, target_is_directory=True)
    (runs / "0-note.txt").touch()
    nested = native_spectrum_file(
        runs / "a-group" / "one.H5",
        None,
        experiment="synthetic/one",
        point="q1",
        started_at="2026-12-15T12:00:00+00:00",
    )
    save(runs / "b-no-metadata.h5", replace(load(nested), docs={}))
    labber = write_spectrum("runs/c-labber", np.array([[1j, 2j], [3j, 4j]]), "labber")

    dialog = _open(window)
    dialog.enter_text(value="runs", object_name=_FILE, commit=False)
    dialog.press_key(Qt.Key.Key_Tab, object_name=_FILE)
    assert dialog.observe(object_name="load.position").text == "1 / 3"
    assert dialog.text_input(object_name=_FILE).text == str(nested)
    assert (
        dialog.observe(object_name="load.info").text
        == "synthetic/one · point q1 · started 2026-12-15T12:00:00+00:00"
    )
    dialog.click("▶")
    assert dialog.observe(object_name="load.position").text == "1 / 3"
    dialog.click("Skip other experiments")
    dialog.click("▶")
    assert dialog.observe(object_name="load.position").text == "2 / 3"
    assert dialog.observe(object_name=_TYPE).text == "TwoTone"
    assert dialog.observe("OK").enabled
    dialog.click("▶")
    assert dialog.text_input(object_name=_FILE).text == str(labber)
    assert "frequency (Hz)" in dialog.observe(object_name="load.info").text
    assert dialog.observe(object_name="load.axes").enabled
    assert dialog.observe("OK").enabled
    dialog.click("◀")
    assert dialog.observe(object_name="load.position").text == "2 / 3"
    assert not dialog.observe(object_name="load.axes").enabled


def test_device_choices_include_used_and_snapshot_names_and_allow_typing(
    window: ComponentDriver, tmp_path: Path
) -> None:
    native_spectrum_file(tmp_path / "first.h5", None)
    native_spectrum_file(
        tmp_path / "second.h5",
        {"coil": {"value": 0.2, "value_unit": "V"}, "rf_source": {"value": "off"}},
    )
    dialog = _open(window)
    _file(dialog, Path("first.h5"))
    assert dialog.observe(object_name=_DEVICE).text == "unnamed_device"
    dialog.enter_text(value="   ", object_name="load.device.text", commit=False)
    assert not dialog.observe("OK").enabled
    assert "Enter a device name" in dialog.observe(object_name=_ERROR).text
    dialog.enter_text(value="bias", object_name="load.device.text", commit=False)
    assert dialog.observe("OK").enabled
    dialog.click("OK")
    assert window.observe(object_name=SPECTRUM_CHOICE).text.startswith(
        f"1/1 · {tmp_path.name}/first.h5"
    )

    dialog = _open(window)
    _file(dialog, Path("second.h5"))
    assert dialog.observe(object_name=_DEVICE).text == "bias"
    with pytest.raises(LookupError):
        dialog.choose_option(value="rf_source", object_name=_DEVICE)
    dialog.choose_option(value="coil", object_name=_DEVICE)
    assert dialog.observe(object_name=_DEVICE).text == "coil"
    dialog.choose_option(value="bias", object_name=_DEVICE)
    assert dialog.observe(object_name=_DEVICE).text == "bias"
    dialog.enter_text(value="manual", object_name="load.device.text", commit=False)
    assert dialog.observe(object_name=_DEVICE).text == "manual"
    assert dialog.observe("OK").enabled
    dialog.click("OK")
    assert window.observe(object_name=SPECTRUM_CHOICE).text.startswith(
        f"2/2 · {tmp_path.name}/second.h5"
    )
