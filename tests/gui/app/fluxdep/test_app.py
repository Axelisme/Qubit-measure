"""Fluxdep assembly and local process boundaries."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from zcu_tools.gui.app.fluxdep.app import FluxDepGuiBehavior
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.gui.remote.rpc_endpoint import ControlOptions

from tests._lab import synthetic_lab
from tests.gui._user_input import ComponentDriver
from tests.gui.app._assembly import assembled_controller
from tests.gui.app.analysis_project._native import native_spectrum_file
from tests.gui.app.fluxdep._window import close_discarding_changes


def test_load_reselects_device_for_each_run(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "coil-sweep"
    run.mkdir()
    new = native_spectrum_file(
        run / "data.h5",
        {"coil": {"value": 0.01, "value_unit": "A"}},
        experiment="synthetic/one",
    )
    native_spectrum_file(run / "older.h5", None, experiment="synthetic/one-old")
    lab = replace(
        synthetic_lab(),
        recorded_flux_device=lambda source: (
            "coil" if source.docs["metadata"]["experiment"] == "synthetic/one" else None
        ),
    )
    evidence = Path(os.environ.get("FLUXDEP_DEFAULTS_EVIDENCE", str(tmp_path)))
    behavior = FluxDepGuiBehavior(lab, tmp_path)
    assembly = behavior.assemble(None)
    window = assembly.window
    assert isinstance(window, MainWindow)
    window.show()
    driver = ComponentDriver(window)
    try:
        driver.click("Add spectrum…")
        load_dialog = driver.dialog("Load spectrum")
        try:
            load_dialog.enter_text(object_name="load.file", value=str(run))
            load_dialog.screenshot(evidence / "01-recorded.png")
            assert load_dialog.observe(object_name="native_device").text == "coil"
            load_dialog.enter_text(
                object_name="load.device.text", value="manual", commit=False
            )
            load_dialog.click("▶")
            load_dialog.screenshot(evidence / "02-older.png")
            assert (
                load_dialog.observe(object_name="native_device").text
                == "unnamed_device"
            )
            load_dialog.click("◀")
            assert load_dialog.observe(object_name="native_device").text == "coil"
            assert load_dialog.observe(object_name="load.file").text == str(new)
            load_dialog.screenshot(evidence / "03-back-to-recorded.png")
            load_dialog.click("OK")
        except Exception:
            load_dialog.click("Cancel")
            raise
        _assert_save_names(driver, evidence)
    finally:
        close_discarding_changes(window)
        behavior.close(assembly)
        window.deleteLater()
        qapp.processEvents()


def _assert_save_names(driver: ComponentDriver, evidence: Path) -> None:
    driver.click("Save…")
    chooser = driver.dialog("Save Fluxdep session")
    try:
        chooser.screenshot(evidence / "04-first-save.png")
        assert (
            chooser.text_input(object_name="fileNameEdit").text
            == "coil-sweep_fluxdep.hdf5"
        )
    finally:
        chooser.click("Cancel")
    driver.click("Save…")
    chooser = driver.dialog("Save Fluxdep session")
    chooser.enter_text(
        object_name="fileNameEdit", value="my-session.hdf5", commit=False
    )
    chooser.click("&Save")
    driver.click("Save…")
    chooser = driver.dialog("Save Fluxdep session")
    try:
        chooser.screenshot(evidence / "05-previous-save.png")
        assert chooser.text_input(object_name="fileNameEdit").text == "my-session.hdf5"
    finally:
        chooser.click("Cancel")


def test_assemble_rejects_control_options(qapp, tmp_path: Path) -> None:
    behavior = FluxDepGuiBehavior(synthetic_lab(), tmp_path)
    control = ControlOptions(port=9999, app_slug="fluxdep")
    with (
        pytest.raises(ValueError, match="does not support remote control"),
        assembled_controller(behavior, Controller, qapp=qapp, control=control),
    ):
        pass


@pytest.mark.requires_subprocess
@pytest.mark.parametrize("mode", ["idle", "settled", "force"])
def test_fluxdep_process_preserves_qt_exit_code_and_flushes_close_log(
    tmp_path: Path, mode: str
) -> None:
    log = tmp_path / "close.log"
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.gui.app.fluxdep._shutdown_process",
                mode,
                str(log),
            ],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            capture_output=True,
            text=True,
            check=False,
            timeout=15,  # Watchdog: the force worker never releases on its own.
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"Fluxdep did not exit; stdout={exc.stdout!r}; stderr={exc.stderr!r}"
        )

    assert result.returncode == 23, result.stderr
    assert ("runtime returned" in result.stdout) == (mode != "force")
    lines = log.read_text().splitlines()
    assert lines[-2] == "Fluxdep behavior closed"
    assert lines[-1].startswith("GUI teardown complete;")
