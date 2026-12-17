"""Dispersive assembly and local process boundaries."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from zcu_tools.gui.app.dispersive.app import DispersiveGuiBehavior
from zcu_tools.gui.app.dispersive.controller import Controller
from zcu_tools.gui.app.dispersive.ui.main_window import MainWindow
from zcu_tools.gui.remote.rpc_endpoint import ControlOptions
from zcu_tools.resources.predictor_file import (
    PredictorFlux,
    load_predictor_file,
    save_predictor_file,
)

from tests._lab import synthetic_lab
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app._assembly import assembled_controller
from tests.gui.app.analysis_project._native import native_spectrum_file


def test_native_load_and_output_browse_defaults(
    qapp, tmp_path: Path, predictor_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    evidence = Path(os.environ.get("DISPERSIVE_DEFAULTS_EVIDENCE", str(tmp_path)))
    periods = {"bias": 1.0, "coil": 2.0, "local": 3.0}
    save_predictor_file(
        predictor_path,
        replace(
            load_predictor_file(predictor_path),
            flux=PredictorFlux(0.0, periods, dict.fromkeys(periods, "A")),
        ),
    )
    path = native_spectrum_file(
        tmp_path / "onetone.h5",
        {
            "local": {"value": 0.03, "value_unit": "A"},
            "coil": {"value": 0.02, "value_unit": "A"},
            "rf_source": {"value": 6.0, "value_unit": "GHz"},
        },
        experiment="synthetic/one",
    )
    behavior = DispersiveGuiBehavior(
        replace(synthetic_lab(), recorded_flux_device=lambda _source: "local")
    )
    assembly = behavior.assemble(None)
    window = assembly.window
    assert isinstance(window, MainWindow)
    window.show()
    driver = ComponentDriver(window)
    try:
        driver.enter_text(
            object_name="dispersive.predictor_path", value=str(predictor_path)
        )
        driver.click("Load one-tone…")
        load_dialog = driver.dialog("Load one-tone spectrum")
        try:
            _assert_device_choices(load_dialog, path, evidence)
        except Exception:
            load_dialog.click("Cancel")
            raise
        load_dialog.click("OK")
        qt_until(lambda: driver.observe("Load one-tone…").enabled, label="load settled")
        _assert_output_names(driver, evidence)
    finally:
        window.close()
        behavior.close(assembly)
        window.deleteLater()
        qapp.processEvents()


def _assert_device_choices(dialog: ComponentDriver, path: Path, evidence: Path) -> None:
    dialog.enter_text(object_name="load.file", value=str(path))
    dialog.screenshot(evidence / "01-recorded.png")
    assert dialog.observe(object_name="native_device").text == "local"
    with pytest.raises(LookupError):
        dialog.choose_option(value="bias", object_name="native_device")
    dialog.choose_option(value="coil", object_name="native_device")
    dialog.screenshot(evidence / "02-snapshot-choice.png")
    dialog.enter_text(object_name="load.device.text", value="bias", commit=False)
    assert dialog.observe("OK").enabled
    dialog.screenshot(evidence / "03-typed-predictor-device.png")


def _assert_output_names(driver: ComponentDriver, evidence: Path) -> None:
    field = "dispersive.output_path"
    assert driver.text_input(object_name=field).text == ""
    driver.click(object_name="dispersive.output_browse")
    chooser = driver.dialog("Save dispersive output")
    try:
        chooser.screenshot(evidence / "04-first-output.png")
        assert (
            chooser.text_input(object_name="fileNameEdit").text
            == "onetone_dispersive.json"
        )
    finally:
        chooser.click("Cancel")
    assert driver.text_input(object_name=field).text == ""
    driver.enter_text(object_name=field, value="different.json")
    driver.click(object_name="dispersive.output_browse")
    chooser = driver.dialog("Save dispersive output")
    try:
        chooser.screenshot(evidence / "05-typed-output.png")
        assert chooser.text_input(object_name="fileNameEdit").text == "different.json"
    finally:
        chooser.click("Cancel")


def test_assemble_rejects_control_options(qapp) -> None:
    behavior = DispersiveGuiBehavior(synthetic_lab())
    control = ControlOptions(port=9999, app_slug="dispersive")
    with (
        pytest.raises(ValueError, match="does not support remote control"),
        assembled_controller(behavior, Controller, qapp=qapp, control=control),
    ):
        pass


@pytest.mark.requires_subprocess
@pytest.mark.parametrize("mode", ["stuck", "settled"])
def test_dispersive_close_preserves_qt_exit_code_and_flushes_log(
    tmp_path: Path, mode: str
) -> None:
    log = tmp_path / "close.log"
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.gui.app.dispersive._shutdown_process",
                mode,
                str(log),
            ],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            capture_output=True,
            text=True,
            check=False,
            timeout=15,  # subprocess.run kills and waits for a stuck child.
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"Dispersive did not exit; stdout={exc.stdout!r}; stderr={exc.stderr!r}"
        )

    assert result.returncode == 23, result.stderr
    assert ("runtime returned" in result.stdout) == (mode == "settled")
    lines = log.read_text().splitlines()
    assert lines[-2] == "Dispersive behavior closed"
    assert lines[-1].startswith("GUI teardown complete;")
