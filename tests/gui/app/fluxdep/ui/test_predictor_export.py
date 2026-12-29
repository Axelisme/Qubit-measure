from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from qtpy.QtWidgets import (
    QApplication,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QWidget,
)
from zcu_tools.analysis.fluxdep.flux_frame import DerivedFluxFrame
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.core import ComponentExportPlan
from zcu_tools.gui.app.fluxdep.ui._predictor_export import PredictorExportBox
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow
from zcu_tools.resources import predictor_file
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.entry.schema import ComponentSchema
from zcu_tools.resources.entry.views import source_path

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._export import aligned_export_state
from tests.gui.app.fluxdep._window import close_discarding_changes, named
from tests.gui.app.fluxdep.ui._export_fields import ENTRY, EXPORT, PREDICTOR, QUBIT
from tests.gui.app.fluxdep.ui._export_fields import export_entry as export_entry

_MESSAGE = "fluxdep.fit.export_message"
_BROWSE = "fluxdep.fit.predictor_browse"


def _plan_periods(
    model: ComponentSchema, derived: DerivedFluxFrame
) -> ComponentExportPlan:
    return ComponentExportPlan(
        {
            f"spans.{name}": device.period
            for name, device in derived.frame.devices.items()
        },
        ("Check the period against an independent sweep.",)
        + tuple(
            f"Calibration note {i}: repeat the sweep close to the chosen operating point before using this predictor."
            for i in range(7)
        ),
    )


@pytest.fixture
def export_panel(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[QWidget, ComponentDriver]]:
    monkeypatch.chdir(tmp_path)
    state = aligned_export_state()
    state.put_spectrum(
        replace(
            state.get_spectrum("aligned"),
            name="second",
            device="local",
            unit="V",
            region_mask=None,
        )
    )
    ctrl = Controller(state, export_planner=_plan_periods)
    panel = MainWindow(ctrl)
    panel.resize(1100, 600)
    panel.show()
    driver = ComponentDriver(panel)
    try:
        driver.select_tab("Fit")
        assert driver.tabs("Fit").current == "Fit"
        driver.click(object_name="fluxdep.fit.stage.search")
        assert driver.observe(object_name="fluxdep.fit.stage.search").checked
        yield panel, driver
    finally:
        close_discarding_changes(panel)
        panel.deleteLater()
        qapp.processEvents()


def _choose_output(driver: ComponentDriver, tmp_path: Path) -> None:
    assert driver.text_input(object_name=PREDICTOR).text == ""
    assert not driver.observe(object_name=EXPORT).enabled
    driver.click(object_name=_BROWSE)
    chooser = driver.dialog("Save predictor")
    assert chooser.observe(object_name="lookInCombo").text == str(tmp_path)
    assert (
        chooser.text_input(object_name="fileNameEdit").text == "aligned_predictor.json"
    )
    chooser.enter_text(value="selected.json", object_name="fileNameEdit", commit=False)
    assert chooser.text_input(object_name="fileNameEdit").text == "selected.json"
    chooser.click("&Save")
    assert driver.text_input(object_name=PREDICTOR).text == str(
        tmp_path / "selected.json"
    )
    assert driver.observe(object_name=EXPORT).enabled


def _choose_qubit(driver: ComponentDriver, entry: ResultEntry, tmp_path: Path) -> None:
    driver.click(object_name="analysis.export.entry_browse")
    chooser = driver.dialog("Select entry directory")
    assert chooser.observe(object_name="lookInCombo").text == str(tmp_path)
    chooser.enter_text(
        value=str(entry.result_path.relative_to(tmp_path)),
        object_name="fileNameEdit",
        commit=False,
    )
    assert chooser.text_input(object_name="fileNameEdit").text == str(
        entry.result_path.relative_to(tmp_path)
    )
    chooser.click("Choose")
    assert driver.text_input(object_name=ENTRY).text == str(entry.result_path)
    assert driver.observe(object_name=QUBIT).text == "Q2"
    driver.choose_option(value="Q1", object_name=QUBIT)
    assert driver.observe(object_name=QUBIT).text == "Q1"


def _scroll_receipt(panel: QWidget, driver: ComponentDriver) -> None:
    receipt = driver.observe(object_name=_MESSAGE)
    # The receipt scroll area is unnamed; use public Qt geometry to aim the wheel.
    label = named(panel, QLabel, _MESSAGE)
    scroll = next(
        area for area in panel.findChildren(QScrollArea) if area.widget() is label
    )
    viewport, bar = scroll.viewport(), scroll.verticalScrollBar()
    assert viewport is not None and bar is not None
    assert bar.isVisible() and bar.maximum() > 0
    assert receipt.bounds is not None
    search_db = driver.observe(object_name="fluxdep.fit.search_db")
    assert search_db.fully_visible
    wheel = bar.mapToGlobal(bar.rect().center())
    while bar.value() < bar.maximum():
        previous = bar.value()
        driver.wheel_at((wheel.x(), wheel.y()), steps=-6)
        assert bar.value() > previous
    assert bar.value() == bar.maximum() and bar.value() > 0
    bottom = driver.observe(object_name=_MESSAGE).bounds
    assert bottom is not None and bottom[1] < receipt.bounds[1]
    viewport_end = viewport.mapToGlobal(viewport.rect().bottomRight()).y() + 1
    assert bottom[1] + bottom[3] <= viewport_end
    for button in (EXPORT, "fluxdep.fit.search", "fluxdep.fit.cancel"):
        assert driver.observe(object_name=button).fully_visible
    assert driver.observe(object_name="fluxdep.fit.search_db") == search_db


def test_export_browse_and_choose_target_then_read_scrollable_receipt(
    export_panel: tuple[QWidget, ComponentDriver],
    export_entry: ResultEntry,
    tmp_path: Path,
) -> None:
    panel, driver = export_panel
    _choose_output(driver, tmp_path)
    _choose_qubit(driver, export_entry, tmp_path)
    driver.click(object_name=EXPORT)
    message = driver.observe(object_name=_MESSAGE).text
    for line in (
        "Predictor written using 2 aligned spectra.",
        "Offset: 0.15 Φ₀",
        "unnamed_device: +2 native/Φ₀",
        "local: +2 V/Φ₀",
        "Updated component 'Q1'.",
        "unnamed_device: -1.5 → +2",
        "local: +2 (new)",
        "Check the period against an independent sweep.",
    ):
        assert line in message.splitlines()
    assert "No snapshots available" in message
    assert "guessing positive relative directions" in message
    assert message.splitlines()[-1].startswith("Calibration note 6:")
    _scroll_receipt(panel, driver)


def test_export_reports_partial_success_when_predictor_write_fails(
    export_panel: tuple[QWidget, ComponentDriver],
    export_entry: ResultEntry,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, driver = export_panel
    output = str(tmp_path / "failed.json")
    driver.enter_text(value=output, object_name=PREDICTOR)
    assert driver.text_input(object_name=PREDICTOR).text == output
    driver.enter_text(value=str(export_entry.result_path), object_name=ENTRY)
    assert driver.observe(object_name=QUBIT).text == "Q2"

    def disk_full(*args, **kwargs):
        raise OSError("predictor disk is full")

    # Fail only the atomic predictor write; validation and global writeback still run.
    with monkeypatch.context() as patch:
        patch.setattr(predictor_file, "atomic_replace", disk_full)
        driver.click(object_name=EXPORT)
    receipt = driver.observe(object_name=_MESSAGE).text
    assert (
        "Component 'Q2' global parameters were updated, but the predictor was not written"
        in receipt
    )
    assert "predictor disk is full" in receipt
    assert driver.observe(object_name=EXPORT).enabled
    driver.click(object_name=EXPORT)
    assert (
        "Predictor written using 2 aligned spectra."
        in driver.observe(object_name=_MESSAGE).text
    )


def test_rejected_export_shows_why_and_leaves_global_unchanged(
    qapp: QApplication, export_entry: ResultEntry
) -> None:
    ctrl = Controller(aligned_export_state(), export_planner=_plan_periods)
    box = PredictorExportBox(ctrl)
    parameters = source_path(export_entry.parameters())
    before = parameters.read_bytes()
    try:
        named(box, QLineEdit, ENTRY).setText(str(export_entry.result_path))
        named(box, QLineEdit, PREDICTOR).setText(str(parameters))
        export = named(box, QPushButton, EXPORT)
        assert export.isEnabled()
        export.click()
        message = named(box, QLabel, _MESSAGE).text()
        assert message.startswith("Export failed: ") and "global" in message
        assert parameters.read_bytes() == before
    finally:
        box.dispose()
        box.deleteLater()
        qapp.processEvents()
