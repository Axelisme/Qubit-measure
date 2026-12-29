from collections.abc import Iterator

import numpy as np
import pytest
from qtpy.QtCore import QModelIndex
from qtpy.QtWidgets import QListWidget
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpectrumEntry
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._window import (
    SPECTRUM_CHOICE,
    close_discarding_changes,
    named,
)

_A = "/measurements/calibration/runs/a.hdf5"
_B = "/measurements/calibration/runs/b.hdf5"
_C = "/measurements/calibration/runs/c.hdf5"
_TYPE = "fluxdep.edit.type"
_DEVICE = "fluxdep.edit.device"
_JUMP = "Flux jump before this spectrum"
_ALIGN_JUMP = "fluxdep.picker.flux_jump"
_ALIGN = "fluxdep.stage.align"
_PREVIEW = "fluxdep.spectrum.preview"


@pytest.fixture
def collection(qapp) -> Iterator[tuple[MainWindow, ComponentDriver]]:
    ctrl = Controller(FluxDepState())
    bias = np.linspace(0.0, 1.0, 6)
    ghz = np.array([4.0, 4.5, 5.0])
    for name, device in ((_A, "coil"), (_B, "local"), (_C, "coil")):
        ctrl.state.put_spectrum(
            SpectrumEntry(
                name=name,
                spec_type="TwoTone",
                device=device,
                unit="V",
                device_snapshot={"snapshot": {"unit": "V", "value": 0.4}},
                raw={
                    "dev_values": bias,
                    "freqs": ghz,
                    "fluxs": bias,
                    "signals": np.ones((bias.size, ghz.size), dtype=complex),
                },
                points={"dev_values": np.empty(0), "freqs": np.empty(0)},
            )
        )
        ctrl.set_alignment(name, 0.2, 0.8)
    ctrl.set_points(
        _B,
        np.array([0.4, 0.6]),
        np.array([4.5, 5.0]),
        synthetic_pick_state(ctrl.state, _B),
    )
    ctrl.set_selection(full_regions(ctrl.state, erased={_B: [(2, 1)]}))
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    view = MainWindow(ctrl)
    view.resize(1100, 780)
    view.show()
    driver = ComponentDriver(view)
    try:
        yield view, driver
    finally:
        close_discarding_changes(view)
        view.deleteLater()
        qapp.processEvents()


def _select(driver: ComponentDriver, caption: str) -> None:
    driver.select_combo(caption, object_name=SPECTRUM_CHOICE)
    assert driver.observe(object_name=SPECTRUM_CHOICE).text == caption


def _edit(driver: ComponentDriver) -> ComponentDriver:
    driver.click("Edit…")
    return driver.dialog("Edit spectra")


def _order(edit: ComponentDriver, *expected: str) -> None:
    rows = edit.list_rows()
    assert tuple(row.tooltip for row in rows) == expected
    assert [
        next(line for line in row.text.splitlines() if ".hdf5" in line) for row in rows
    ] == [
        f"{index}   runs/{name.rsplit('/', 1)[1]}"
        for index, name in enumerate(expected, 1)
    ]


def test_select_spectrum_shows_caption_full_source_and_preview(
    collection: tuple[MainWindow, ComponentDriver],
) -> None:
    _, driver = collection
    _select(driver, "1/3 · runs/a.hdf5 — TwoTone · aligned · 0 pts")
    assert driver.observe(object_name=_PREVIEW).visible
    _select(driver, "2/3 · runs/b.hdf5 — TwoTone · sampled · 2 pts · 1 excluded")
    assert driver.observe(object_name=SPECTRUM_CHOICE).tooltip == _B
    driver.click(object_name=SPECTRUM_CHOICE)
    for caption, source in (
        ("1/3 · runs/a.hdf5 — TwoTone · aligned · 0 pts", _A),
        ("3/3 · runs/c.hdf5 — TwoTone · aligned · 0 pts", _C),
    ):
        assert driver.hover_option("Spectrum", caption) == source
    driver.click(object_name=SPECTRUM_CHOICE)
    assert driver.observe(object_name=_PREVIEW).visible
    assert not driver.observe(object_name=_ALIGN).checked
    assert not driver.observe(object_name="fluxdep.stage.sample").checked
    driver.click(object_name=_ALIGN)
    assert driver.observe(object_name=_ALIGN).checked
    assert _PREVIEW not in {widget.object_name for widget in driver.visible().widgets}


def _require_fresh_fit(driver: ComponentDriver) -> None:
    driver.select_tab("Fit")
    assert driver.tabs("Fit").current == "Fit"
    driver.click(object_name="fluxdep.fit.stage.search")
    assert driver.observe(object_name="fluxdep.fit.stage.search").checked
    assert driver.observe(object_name="fluxdep.fit.freshness").text == ""
    driver.click(object_name="fluxdep.fit.stage.show")
    assert (
        driver.observe(object_name="fluxdep.show.result").text
        == "EJ=5.000  EC=1.000  EL=0.500 GHz"
    )
    driver.select_tab("Spectra")
    assert driver.tabs("Spectra").current == "Spectra"


def _jump_agrees_without_staling_fit(driver: ComponentDriver) -> None:
    driver.click(object_name=_ALIGN)
    assert not driver.observe(object_name=_ALIGN_JUMP).checked
    driver.click(object_name=_ALIGN_JUMP)
    assert driver.observe(object_name=_ALIGN_JUMP).checked
    _require_fresh_fit(driver)

    edit = _edit(driver)
    assert edit.observe(_JUMP).checked
    edit.click("↑")
    _order(edit, _B, _A, _C)
    assert edit.observe(_JUMP).checked and not edit.observe(_JUMP).enabled
    edit.click("Close")
    assert driver.observe(object_name=_ALIGN_JUMP).checked
    assert not driver.observe(object_name=_ALIGN_JUMP).enabled
    edit = _edit(driver)
    edit.click("↓")
    _order(edit, _A, _B, _C)
    assert edit.observe(_JUMP).checked and edit.observe(_JUMP).enabled
    edit.click(_JUMP)
    assert not edit.observe(_JUMP).checked
    edit.click("Close")
    assert driver.dialogs() == ()
    assert not driver.observe(object_name=_ALIGN_JUMP).checked
    _require_fresh_fit(driver)


def _change_type_with_points(edit: ComponentDriver) -> None:
    edit.select_combo("OneTone", object_name=_TYPE)
    assert any(
        "2 points will be lost. Alignment is kept." in text
        for d in edit.dialogs()
        for text in d.texts
    )
    edit.dialog("Change type").click("Cancel")
    assert edit.observe(object_name=_TYPE).text == "TwoTone"
    edit.select_combo("OneTone", object_name=_TYPE)
    assert edit.dialog("Change type").observe("Change").enabled
    edit.dialog("Change type").click("Change")
    assert not edit.dialogs()
    assert edit.observe(object_name=_TYPE).text == "OneTone"


def test_edit_applies_changes_without_selecting_its_row_in_main_window(
    collection: tuple[MainWindow, ComponentDriver],
) -> None:
    _, driver = collection
    _select(driver, "2/3 · runs/b.hdf5 — TwoTone · sampled · 2 pts · 1 excluded")
    _jump_agrees_without_staling_fit(driver)
    edit = _edit(driver)
    _order(edit, _A, _B, _C)
    for field, value in ((_TYPE, "TwoTone"), (_DEVICE, "local")):
        assert edit.focused_input().object_name != field
        bounds = edit.observe(object_name=field).bounds
        assert bounds is not None
        x, y, width, height = bounds
        edit.wheel_at((x + width - 6, y + height // 2), steps=1)
        assert edit.observe(object_name=field).text == value
    assert edit.dialogs() == ()

    edit.click("↑")
    _order(edit, _B, _A, _C)
    assert not edit.observe(_JUMP).enabled
    edit.click("↓")
    _order(edit, _A, _B, _C)
    assert edit.observe(_JUMP).enabled
    edit.choose_option(value="snapshot", object_name=_DEVICE)
    assert edit.observe(object_name=_DEVICE).text == "snapshot"
    edit.enter_text(value="  new_bias  ", object_name="fluxdep.edit.device_text")
    assert edit.observe(object_name=_DEVICE).text == "new_bias"
    edit.enter_text(value="   ", object_name="fluxdep.edit.device_text")
    assert edit.observe(object_name=_DEVICE).text == "new_bias"
    _change_type_with_points(edit)

    edit.select_list_row(edit.list_rows()[-1].text)
    assert (
        edit.list_rows()[-1].selected
        and edit.observe(object_name=_TYPE).text == "TwoTone"
    )
    assert (
        driver.observe(object_name=SPECTRUM_CHOICE).text
        == "2/3 · runs/b.hdf5 — OneTone · aligned · 0 pts"
    )
    edit.click("Remove")
    assert edit.dialog("Remove spectrum").observe("Remove").enabled
    edit.dialog("Remove spectrum").click("Cancel")
    _order(edit, _A, _B, _C)
    edit.click("Close")
    assert driver.observe(object_name=_PREVIEW).visible
    driver.click(object_name=_ALIGN)
    assert driver.observe(object_name=_ALIGN).checked
    driver.click("Swap Lines")
    assert driver.observe("Undo").enabled
    edit = _edit(driver)
    edit.select_combo("TwoTone", object_name=_TYPE)
    assert edit.dialogs() == ()
    assert edit.observe(object_name=_TYPE).text == "TwoTone"
    edit.click("Close")
    assert driver.observe(object_name=_PREVIEW).visible
    driver.click(object_name=_ALIGN)
    assert not driver.observe("Undo").enabled


def _drag_first_to_last(view: MainWindow, edit: ComponentDriver) -> None:
    listing = named(view, QListWidget, "fluxdep.edit.list")
    # Offscreen Qt cannot complete native DnD; this delivers the drop's rowsMoved signal.
    model = listing.model()
    assert model is not None
    root = QModelIndex()
    assert model.moveRow(root, 0, root, 3)
    _order(edit, _B, _C, _A)


def _remove(edit: ComponentDriver, *remaining: str) -> None:
    edit.click("Remove")
    assert edit.dialog("Remove spectrum").observe("Remove").enabled
    edit.dialog("Remove spectrum").click("Remove")
    _order(edit, *remaining)
    edit.click("Close")


def test_drag_and_remove_refresh_order_and_main_close_retires_edit(
    collection: tuple[MainWindow, ComponentDriver],
) -> None:
    view, driver = collection
    _select(driver, "2/3 · runs/b.hdf5 — TwoTone · sampled · 2 pts · 1 excluded")
    edit = _edit(driver)
    _drag_first_to_last(view, edit)
    edit.click("Close")
    assert (
        driver.observe(object_name=SPECTRUM_CHOICE).text
        == "1/3 · runs/b.hdf5 — TwoTone · sampled · 2 pts · 1 excluded"
    )
    _select(driver, "2/3 · runs/c.hdf5 — TwoTone · aligned · 0 pts")
    _remove(_edit(driver), _B, _A)
    assert (
        driver.observe(object_name=SPECTRUM_CHOICE).text
        == "2/2 · runs/a.hdf5 — TwoTone · aligned · 0 pts"
    )
    _remove(_edit(driver), _B)
    assert (
        driver.observe(object_name=SPECTRUM_CHOICE).text
        == "1/1 · runs/b.hdf5 — TwoTone · sampled · 2 pts · 1 excluded"
    )

    edit = _edit(driver)
    edit.click("Remove")
    assert edit.dialog("Remove spectrum").observe("Remove").enabled
    # The modal blocks user input; the host may still issue a Qt close request.
    view.close()
    if any(dialog.title == "Unsaved changes" for dialog in driver.dialogs()):
        driver.dialog("Unsaved changes").click("Don't save")
    assert driver.dialogs() == ()
    assert driver.visible().widgets == ()
