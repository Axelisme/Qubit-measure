"""Visible predictor editing and curve interactions with synthetic query results."""

from __future__ import annotations

from functools import partial

import pytest
from qtpy.QtCore import QTimer
from zcu_tools.gui.session.ui.predictor_dialog import PredictorDialog
from zcu_tools.resources.predictor_file import PredictorFlux
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.session.ui._predictor_support import SyntheticCurves


@pytest.fixture
def predictor_ui(qapp, monkeypatch: pytest.MonkeyPatch):
    # Qt scheduling is the external clock seam; completion is still visible state.
    original = QTimer.setInterval

    def immediate_debounce(timer: QTimer, milliseconds: int) -> None:
        original(timer, 0 if milliseconds == 150 else milliseconds)

    monkeypatch.setattr(QTimer, "setInterval", immediate_debounce)
    dialog = PredictorDialog(
        SyntheticCurves(),
        params=FluxoniumParams(4.0, 1.0, 1.0),
    )
    dialog.set_flux(PredictorFlux(0.0, {"coil": 1.0}, {"coil": "A"}), {"coil": 0.0})
    dialog.show()
    driver = ComponentDriver(dialog)
    qt_until(lambda: driver.observe("Refresh files").visible, label="predictor shown")
    yield driver
    dialog.close()
    dialog.deleteLater()
    qapp.processEvents()


def _has_curve(driver: ComponentDriver, ylabel: str) -> bool:
    return any(
        axes.ylabel == ylabel and axes.visible_curves >= 5
        for axes in driver.plots().axes
    )


def test_predictor_model_tabs_and_nullable_fields(predictor_ui) -> None:
    driver = predictor_ui
    for tab, ylabel in (
        ("Frequency", "Frequency (MHz)"),
        ("|n|", "|<i|n|j>|"),
        ("|phi|", "|<i|phi|j>|"),
    ):
        driver.select_tab(tab)
        qt_until(partial(_has_curve, driver, ylabel), label=f"{tab} curves")
        assert driver.tabs(tab).current == tab
        assert driver.legends().texts == ("0→1", "0→2", "0→3", "1→2", "1→3")

    driver.choose_option("Model:", "SQUID transmon")
    qt_until(lambda: _has_curve(driver, "Frequency (MHz)"), label="transmon curves")
    assert driver.tabs("Frequency").current == "Frequency"
    driver.select_tab("|n|")
    assert driver.tabs("Frequency").current == "Frequency"
    driver.select_tab("|phi|")
    assert driver.tabs("Frequency").current == "Frequency"

    driver.choose_option("Model:", "Fluxonium")
    driver.select_tab("|n|")
    qt_until(lambda: _has_curve(driver, "|<i|n|j>|"), label="matrix restored")
    assert driver.tabs("|n|").current == "|n|"

    driver.enter_text(object_name="predictor_input_EJ", value="", commit=False)
    qt_until(
        lambda: "EJ" in driver.observe(object_name="predictor_status").text,
        label="missing energy",
    )
    assert driver.observe(object_name="predictor_input_EJ").text == ""
    assert not _has_curve(driver, "|<i|n|j>|")
    driver.enter_text(object_name="predictor_input_EJ", value="4.0", commit=False)
    qt_until(lambda: _has_curve(driver, "|<i|n|j>|"), label="energy recovered")
    assert driver.observe(object_name="predictor_input_EJ").text == "4.0"


def test_predictor_calibration_button_tracks_input_blockers(predictor_ui) -> None:
    driver = predictor_ui
    assert not driver.observe("Calibrate").enabled
    assert (
        driver.observe("Calibrate").tooltip
        == "Select exactly one transition to calibrate."
    )

    driver.select_table_row("0→1", object_name="predictor_transitions")
    assert not driver.observe("Calibrate").enabled
    assert driver.observe("Calibrate").tooltip == "Calibration frequency is unresolved."

    driver.enter_text(object_name="predictor_input_EJ", value="oops", commit=False)
    assert not driver.observe("Calibrate").enabled
    assert (
        driver.observe("Calibrate").tooltip
        == "EJ: enter a finite number or leave blank."
    )

    driver.enter_text(object_name="predictor_input_EJ", value="4.0", commit=False)
    driver.enter_text(object_name="predictor_value_coil", value="", commit=False)
    assert not driver.observe("Calibrate").enabled
    assert driver.observe("Calibrate").tooltip == "coil: enter a finite number"

    driver.enter_text(object_name="predictor_value_coil", value="0", commit=False)
    driver.enter_text(
        object_name="predictor_calibration_frequency_expression",
        value="1e10",
        commit=False,
    )
    assert not driver.observe("Calibrate").enabled
    assert driver.observe("Calibrate").tooltip == "Calibration frequency is unresolved."

    driver.enter_text(
        object_name="predictor_calibration_frequency_expression",
        value="1000",
        commit=False,
    )
    assert driver.observe("Calibrate").enabled
    assert driver.observe("Calibrate").tooltip == ""
