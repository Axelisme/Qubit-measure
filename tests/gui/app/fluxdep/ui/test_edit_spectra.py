"""Modal spectrum editing through visible controls and confirmation prompts."""

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import QModelIndex, Qt
from qtpy.QtWidgets import QComboBox, QListWidget
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpectrumEntry
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._window import (
    SPECTRUM_CHOICE,
    close_discarding_changes,
    named,
)

_EDIT = "fluxdep.spectrum.edit"
_TYPE = "fluxdep.edit.type"
_DEVICE = "fluxdep.edit.device"
_DEVICE_TEXT = "fluxdep.edit.device_text"
_JUMP = "Flux jump before this spectrum"


@pytest.fixture
def spectra_controller() -> tuple[Controller, InteractiveQueue]:
    queue = InteractiveQueue()
    ctrl = Controller(FluxDepState(), interactive_background=queue.submit)
    bias = np.linspace(-0.4, 0.6, 80)
    ghz = np.linspace(1.0, 7.0, 100)
    line = 0.8 + 4.5 * np.abs(np.sin(4 * (bias - 0.11)))
    signals = (1 + 1j) * np.exp(-(((ghz[None, :] - line[:, None]) / 0.09) ** 2))
    for stem, device in (("a", "coil"), ("b", "local"), ("c", "coil")):
        name = f"runs/{stem}.hdf5"
        ctrl.state.put_spectrum(
            SpectrumEntry(
                name=name,
                spec_type="TwoTone",
                device=device,
                unit="V",
                device_snapshot={f"snapshot_{stem}": {"unit": "V", "value": 0.4}},
                raw={
                    "dev_values": bias,
                    "freqs": ghz,
                    "fluxs": bias,
                    "signals": signals,
                },
                points={"dev_values": np.empty(0), "freqs": np.empty(0)},
            )
        )
        ctrl.set_alignment(name, -0.2, 0.35)
    ctrl.set_active_spectrum("runs/b.hdf5")
    ctrl.set_points(
        "runs/b.hdf5",
        np.array([0.11, 0.48]),
        np.array([0.8, 5.2]),
        synthetic_pick_state(ctrl.state, "runs/b.hdf5"),
    )
    ctrl.set_flux_jump("runs/c.hdf5", flux_jump=True)
    return ctrl, queue


@pytest.fixture
def spectra_window(
    qapp, spectra_controller
) -> Iterator[tuple[MainWindow, InteractiveQueue]]:
    ctrl, queue = spectra_controller
    window = MainWindow(ctrl)
    window.show()
    try:
        yield window, queue
    finally:
        close_discarding_changes(window)
        window.deleteLater()


def _focus_device(edit: ComponentDriver) -> None:
    # The driver's direct mouse delivery does not assign keyboard focus.
    for _ in range(8):
        if edit.focused_input().object_name in {_DEVICE, _DEVICE_TEXT}:
            return
        edit.press_key(Qt.Key.Key_Tab)
    raise AssertionError("Tab did not reach Device")


def _edit_device(edit: ComponentDriver, evidence: Path) -> None:
    _focus_device(edit)
    edit.enter_text(value="  new_bias  ", object_name=_DEVICE_TEXT, commit=False)
    edit.press_key(Qt.Key.Key_Tab)
    assert edit.observe(object_name=_DEVICE).text == "new_bias"
    _focus_device(edit)
    edit.enter_text(value="  ", object_name=_DEVICE_TEXT, commit=False)
    edit.press_key(Qt.Key.Key_Tab)
    assert edit.observe(object_name=_DEVICE).text == "new_bias"
    edit.choose_option(value="coil", object_name=_DEVICE)
    assert edit.observe(object_name=_DEVICE).text == "coil"
    edit.choose_option(value="snapshot_b", object_name=_DEVICE)
    assert edit.observe(object_name=_DEVICE).text == "snapshot_b"
    edit.enter_text(value="  local_coil  ", object_name=_DEVICE_TEXT)
    assert edit.observe(object_name=_DEVICE).text == "local_coil"
    edit.screenshot(evidence / "03-device.png")


def test_edit_spectra_applies_five_actions_without_switching_on_row_selection(
    spectra_window, tmp_path: Path
):
    window, _ = spectra_window
    driver = ComponentDriver(window)
    evidence = Path(os.environ.get("FLUXDEP_EDIT_EVIDENCE", str(tmp_path)))
    active = driver.observe(object_name=SPECTRUM_CHOICE).text
    driver.click("Edit…")
    edit = driver.dialog("Edit spectra")
    edit.screenshot(evidence / "01-open.png")
    assert edit.observe(object_name=_TYPE).text == "TwoTone"

    edit.click("↑")
    assert edit.observe(_JUMP).enabled is False
    assert edit.list_rows()[0].selected
    edit.click("↓")
    edit.click("↓")
    assert edit.list_rows()[-1].selected
    edit.screenshot(evidence / "02-moved.png")
    edit.click("↑")
    _edit_device(edit, evidence)

    edit.select_combo("OneTone", object_name=_TYPE)
    warning = edit.dialog("Change type")
    warning.screenshot(evidence / "04-type-confirm.png")
    assert any(
        "2 points will be lost. Alignment is kept." in text
        for d in edit.dialogs()
        for text in d.texts
    )
    warning.click("Cancel")
    assert edit.observe(object_name=_TYPE).text == "TwoTone"
    edit.select_combo("OneTone", object_name=_TYPE)
    edit.dialog("Change type").click("Change")
    assert edit.observe(object_name=_TYPE).text == "OneTone"
    edit.screenshot(evidence / "05-type-changed.png")

    edit.click(_JUMP)
    assert edit.observe(_JUMP).checked
    edit.screenshot(evidence / "06-jump.png")
    last = edit.list_rows()[-1].text
    edit.select_list_row(last)
    # Switching the dialog's row, or attempting a main-window action, does not switch the active spectrum.
    driver.click(object_name="fluxdep.stage.sample")
    assert driver.observe(object_name=SPECTRUM_CHOICE).text.startswith(
        active.split(" — ")[0]
    )
    assert edit.observe(_JUMP).checked
    edit.click("Remove")
    warning = edit.dialog("Remove spectrum")
    warning.screenshot(evidence / "07-remove-confirm.png")
    warning.click("Cancel")
    assert len(edit.list_rows()) == 3
    edit.click("Remove")
    edit.dialog("Remove spectrum").click("Remove")
    assert len(edit.list_rows()) == 2
    edit.screenshot(evidence / "08-removed.png")
    edit.click("Close")
    assert (
        "b.hdf5 — OneTone · aligned · 0 pts"
        in driver.observe(object_name=SPECTRUM_CHOICE).text
    )
    assert not driver.observe(object_name="fluxdep.stage.sample").checked
    driver.click(object_name=SPECTRUM_CHOICE)
    driver.screenshot(evidence / "09-spectrum-menu.png")
    driver.press_key(Qt.Key.Key_Escape)


def test_row_drag_updates_controller_list_and_spectrum_menu(
    spectra_window, spectra_controller
):
    window, _ = spectra_window
    ctrl, _ = spectra_controller
    driver = ComponentDriver(window)
    driver.click("Edit…")
    edit = driver.dialog("Edit spectra")
    listing = named(window, QListWidget, "fluxdep.edit.list")
    menu = named(window, QComboBox, SPECTRUM_CHOICE)
    model = listing.model()
    assert model is not None
    root = QModelIndex()
    # Offscreen Qt cannot complete a native drag. moveRow delivers the same
    # pre-move insertion slot to the editor's rowsMoved handler.
    for source, destination, order in (
        (1, 3, ("runs/a.hdf5", "runs/c.hdf5", "runs/b.hdf5")),
        (2, 0, ("runs/b.hdf5", "runs/a.hdf5", "runs/c.hdf5")),
    ):
        assert model.moveRow(root, source, root, destination)
        assert ctrl.list_spectrums() == list(order)
        assert [
            next(line for line in row.text.splitlines() if ".hdf5" in line)
            for row in edit.list_rows()
        ] == [f"{i}   {name}" for i, name in enumerate(order, 1)]
        captions = [menu.itemText(i) for i in range(menu.count())]
        assert [text.split(" — ")[0] for text in captions if ".hdf5" in text] == [
            f"{i}/3 · {name}" for i, name in enumerate(order, 1)
        ]
    edit.click("Close")


def test_edit_is_disabled_while_sample_computes(spectra_window):
    window, queue = spectra_window
    driver = ComponentDriver(window)
    driver.select_combo(
        "1/3 · runs/a.hdf5 — TwoTone · aligned · 0 pts", object_name=SPECTRUM_CHOICE
    )
    driver.click(object_name="fluxdep.stage.sample")
    assert not driver.observe(object_name=_EDIT).enabled
    queue.jobs.pop(0).on_error(RuntimeError("synthetic completion"))
    assert driver.observe(object_name=_EDIT).enabled


def test_flux_jump_follows_order_in_align_and_edit(spectra_window):
    window, _ = spectra_window
    driver = ComponentDriver(window)
    align_jump = "fluxdep.picker.flux_jump"
    driver.click(object_name=align_jump)
    driver.click("Edit…")
    edit = driver.dialog("Edit spectra")
    assert edit.observe(_JUMP).checked
    edit.click("↑")
    assert edit.observe(_JUMP).checked and not edit.observe(_JUMP).enabled
    edit.click("Close")
    assert driver.observe(object_name=align_jump).checked
    assert not driver.observe(object_name=align_jump).enabled


def test_last_active_removal_selects_previous_and_main_close_retires_edit(
    spectra_window,
):
    window, _ = spectra_window
    driver = ComponentDriver(window)
    driver.select_combo(
        "3/3 · runs/c.hdf5 — TwoTone · aligned · 0 pts", object_name=SPECTRUM_CHOICE
    )
    driver.click("Edit…")
    edit = driver.dialog("Edit spectra")
    edit.click("Remove")
    edit.dialog("Remove spectrum").click("Remove")
    edit.click("Close")
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
        "2/2 · runs/b.hdf5 — TwoTone · sampled · 2 pts"
    )

    driver.click("Edit…")
    driver.dialog("Edit spectra").click("Remove")
    # A host/OS close request can arrive while user input is window-modal.
    close_discarding_changes(window)
    assert driver.dialogs() == ()


def test_type_without_points_returns_to_preview_and_clears_align_undo(spectra_window):
    window, _ = spectra_window
    driver = ComponentDriver(window)
    align = "fluxdep.stage.align"
    driver.select_combo(
        "1/3 · runs/a.hdf5 — TwoTone · aligned · 0 pts", object_name=SPECTRUM_CHOICE
    )
    driver.click(object_name=align)
    driver.click("Swap Lines")
    assert driver.observe("Undo").enabled

    driver.click("Edit…")
    edit = driver.dialog("Edit spectra")
    edit.select_combo("OneTone", object_name=_TYPE)
    assert edit.dialogs() == ()
    edit.click("Close")
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == (
        "1/3 · runs/a.hdf5 — OneTone · aligned · 0 pts"
    )
    assert driver.observe(object_name="fluxdep.spectrum.preview").visible
    driver.click(object_name=align)
    assert not driver.observe("Undo").enabled


def test_unfocused_fields_ignore_mouse_wheel(spectra_window):
    window, _ = spectra_window
    driver = ComponentDriver(window)
    driver.click("Edit…")
    edit = driver.dialog("Edit spectra")
    for field, value in ((_TYPE, "TwoTone"), (_DEVICE, "local")):
        assert edit.focused_input().object_name != field
        bounds = edit.observe(object_name=field).bounds
        assert bounds is not None
        x, y, width, height = bounds
        edit.wheel_at((x + width - 6, y + height // 2), steps=1)
        assert edit.observe(object_name=field).text == value
    assert edit.dialogs() == ()
    edit.click("Close")
