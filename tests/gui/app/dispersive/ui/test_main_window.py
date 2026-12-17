"""Tests for the dispersive MainWindow shell."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.app.dispersive.state import DispersiveState
from zcu_tools.gui.app.dispersive.ui.main_window import MainWindow
from zcu_tools.resources.predictor_file import (
    PredictorFlux,
    load_predictor_file,
    save_predictor_file,
)

from tests._lab import synthetic_lab
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui._user_input.menus import deliver_file_choice
from tests.gui.app.analysis_project._native import native_spectrum_file


def test_main_window_builds_with_pipeline_panel(qapp):
    from zcu_tools.gui.app.dispersive.ui.pipeline_panel import PipelinePanelWidget

    state = DispersiveState()
    window = MainWindow(Controller(state))

    assert isinstance(window.centralWidget(), PipelinePanelWidget)


@pytest.fixture
def folder_with_one_tones_and_predictor(predictor_path, tmp_path) -> Path:
    """Match the standalone predictor to the native axis and interleave run types."""
    save_predictor_file(
        predictor_path,
        replace(
            load_predictor_file(predictor_path),
            flux=PredictorFlux(
                1.25, {"bias": -0.002, "coil": 0.01}, {"bias": "A", "coil": "A"}
            ),
        ),
    )
    runs = tmp_path / "runs"
    runs.mkdir()
    native_spectrum_file(runs / "a-two.h5", {}, experiment="synthetic/two")
    first_one = runs / "b-one"
    first_one.mkdir()
    native_spectrum_file(first_one / "data.h5", {}, experiment="synthetic/one-old")
    native_spectrum_file(runs / "c-two.h5", {}, experiment="synthetic/two-old")
    return native_spectrum_file(runs / "d-one.h5", {}, experiment="synthetic/one")


def _select_predictor(driver: ComponentDriver, predictor: Path, evidence: Path) -> None:
    assert driver.text_input(object_name="dispersive.predictor_path").text == ""
    driver.click(object_name="dispersive.predictor_browse")
    chooser = driver.dialog("Open predictor")
    assert chooser.observe(object_name="lookInCombo").text == str(Path.cwd())
    chooser.screenshot(evidence / "02-predictor-choice.png")
    chooser.enter_text(value=str(predictor), object_name="fileNameEdit", commit=False)
    chooser.click("&Open")
    assert driver.text_input(object_name="dispersive.predictor_path").text == str(
        predictor
    )


def _choose_onetone_device(dialog: ComponentDriver, evidence: Path) -> None:
    assert dialog.observe(object_name="native_device").text == "bias"
    dialog.enter_text(value="unknown", object_name="load.device.text", commit=False)
    assert not dialog.observe("OK").enabled
    assert (
        "predictor: bias, coil" in dialog.observe(object_name="native_input_error").text
    )
    dialog.screenshot(evidence / "06a-unknown-device.png")
    dialog.choose_option(value="coil", object_name="native_device")
    assert dialog.observe(object_name="native_device").text == "coil"
    assert dialog.observe("OK").enabled
    dialog.screenshot(evidence / "06b-predictor-device.png")


def test_predictor_and_folder_resume_are_driven_through_visible_controls(
    qapp, predictor_path, tmp_path, monkeypatch, folder_with_one_tones_and_predictor
):
    monkeypatch.chdir(tmp_path)
    evidence = Path(os.environ.get("DISPERSIVE_LOAD_EVIDENCE", str(tmp_path)))
    window = MainWindow(
        Controller(DispersiveState()),
        experiments=synthetic_lab().dispersive_experiments,
    )
    window.show()
    qapp.processEvents()
    driver = ComponentDriver(window)

    def select_folder(chooser, check):
        source = ComponentDriver(chooser)
        source.screenshot(evidence / "05-folder-chooser.png")
        source.enter_text(object_name="fileNameEdit", value="runs", commit=False)
        check()
        source.click("&Choose")

    try:
        driver.screenshot(evidence / "01-initial.png")
        _select_predictor(driver, predictor_path, evidence)
        driver.screenshot(evidence / "03-predictor-loaded.png")
        assert "offset=1.25 Φ0" in driver.observe(object_name="predictorInfo").text
        driver.click("Load one-tone…")
        dialog = driver.dialog("Load one-tone spectrum")
        dialog.screenshot(evidence / "04-source-dialog.png")
        deliver_file_choice(
            "Load spectra from folder", lambda: dialog.click("Folder…"), select_folder
        )
        dialog.screenshot(evidence / "06-first-one-tone.png")
        assert dialog.observe(object_name="load.position").text == "2 / 4"
        assert "synthetic/one-old" in dialog.observe(object_name="load.info").text
        _choose_onetone_device(dialog, evidence)
        dialog.click("OK")
        qt_until(
            lambda: driver.observe("Load one-tone…").enabled,
            label="spectrum load and preprocessing settled",
        )
        driver.screenshot(evidence / "07-source-loaded.png")
        loaded = driver.observe("Loaded: b-one/data.h5")
        assert loaded.visible
        assert loaded.tooltip == str((tmp_path / "runs/b-one/data.h5").resolve())

        driver.click("Load one-tone…")
        dialog = driver.dialog("Load one-tone spectrum")
        dialog.screenshot(evidence / "08-reopened.png")
        assert dialog.observe(object_name="load.position").text == "2 / 4"
        assert not dialog.observe("OK").enabled
        dialog.click("▶")
        dialog.screenshot(evidence / "09-next-one-tone.png")
        assert dialog.text_input(object_name="load.file").text == str(
            folder_with_one_tones_and_predictor
        )
        assert dialog.observe(object_name="load.position").text == "4 / 4"
    finally:
        if any(item.title == "Load one-tone spectrum" for item in driver.dialogs()):
            driver.dialog("Load one-tone spectrum").click("Cancel")
        window.close()
        window.deleteLater()
        qapp.processEvents()
