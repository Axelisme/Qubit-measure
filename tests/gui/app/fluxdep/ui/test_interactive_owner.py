from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from qtpy.QtCore import Qt
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.state import spectrum_version_key

from tests.gui._observations import PlotAxesObservation
from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._interactive_runtime import InteractiveQueue
from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._window import COLD_COMPILE_MS, SPECTRUM_CHOICE
from tests.gui.app.fluxdep.ui.interactive._picker_window import (
    TOOLBAR,
    float_toolbar,
    picker_window,
    spectrum_axes,
    toolbar_on_screen,
)

SAMPLE = "fluxdep.stage.sample"
ALIGN = "fluxdep.stage.align"
SPECTRUM = "fluxdep.picker.spectrum"
STATUS = "fluxdep.picker.status"
DOCK = "fluxdep.picker.detection"


def test_alignment_display_and_conjugation_do_not_publish(
    onetone_controller: Controller,
):
    ctrl = onetone_controller
    line = ctrl.interactive.begin_line_pick("one")
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    key = spectrum_version_key("one")
    version = ctrl.state.version.get(key)
    line.plugin.actions.conjugate.execute(line.session, True)
    assert line.session.snapshot().conjugate
    assert ctrl.state.version.get(key) == version
    line.session.commit(
        lambda state: replace(state, magnitude_only=True), record_undo=False
    )
    assert line.session.snapshot().magnitude_only
    assert ctrl.state.version.get(key) == version
    line.session.commit(
        lambda state: replace(state, align_signal="magnitude"), record_undo=False
    )
    assert line.session.snapshot().align_signal == "magnitude"
    assert ctrl.state.version.get(key) == version
    assert not ctrl.state.fit_stale_reasons


def _wait_picker(ui: ComponentDriver) -> None:
    qt_until(
        lambda: ui.observe(object_name=STATUS).text.startswith("Points:"),
        label="Sample preview published",
        watchdog_ms=COLD_COMPILE_MS,
    )


def test_twotone_publication_gates_commands_and_recovers_without_replacing_last_points(
    qapp, twotone_controller: Controller
):
    queue = InteractiveQueue()
    ctrl = Controller(twotone_controller.state, interactive_background=queue.submit)
    with picker_window(ctrl) as ui:
        ui.click(object_name=SAMPLE)
        _check_busy(ui)
        assert len(queue.jobs) >= 1
        queue.jobs.pop(0).complete()
        assert ui.observe(object_name=SAMPLE).text == "2 Sample ✓"
        caption = ui.observe(object_name=SPECTRUM_CHOICE).text
        assert "· sampled ·" in caption and not caption.endswith(" 0 pts")
        qt_until(lambda: bool(queue.jobs), label="initial TwoTone preview queued")
        queue.jobs.pop(0).complete()
        _wait_picker(ui)

        ui.click("Erase all")
        _check_busy(ui)
        queue.jobs.pop(0).on_error(RuntimeError("detector ran out of memory"))
        failure = ui.observe(object_name=SAMPLE)
        assert failure.text == "2 Sample · unpublished"
        assert failure.tooltip == "detector ran out of memory"
        assert ui.observe(object_name=SPECTRUM_CHOICE).text == caption
        for command in ("Edit…", "Open…", "Save…"):
            assert ui.observe(command).enabled

        ui.select_tab("Fit")
        assert ui.tabs("Fit").current == "Fit"
        ui.select_tab("Spectra")
        assert ui.tabs("Fit").current == "Spectra"
        # The failed erase left a draft. A new detector setting retries that draft.
        ui.enter_text(object_name="fluxdep.picker.min_spacing_mhz", value="35")
        assert ui.text_input(object_name="fluxdep.picker.min_spacing_mhz").text == "35"
        assert ui.observe(object_name=SAMPLE).text == "2 Sample · computing"
        queue.jobs.pop(0).complete()
        assert ui.observe(object_name=SAMPLE).text == "2 Sample ✓"
        assert (
            ui.observe(object_name=SPECTRUM_CHOICE).text
            == "1/1 · two — TwoTone · sampled · 0 pts"
        )


@pytest.mark.parametrize(
    ("stage", "write", "label"),
    [
        (ALIGN, "set_alignment", "1 Align"),
        ("fluxdep.fit.stage.filter", "set_selection", "1 Filter"),
    ],
)
def test_stage_button_shows_write_failure_until_next_success(
    qapp,
    onetone_controller: Controller,
    cross_controller: Controller,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    write: str,
    label: str,
):
    ctrl = onetone_controller if stage == ALIGN else cross_controller

    def unavailable(*_args: object, **_kwargs: object) -> None:
        raise ValueError("State rejected the result")

    with picker_window(ctrl) as ui:
        if stage == ALIGN:
            ui.click(object_name=ALIGN)
        else:
            ui.select_tab("Fit")

        def edit(half: str) -> None:
            if stage == ALIGN:
                ui.enter_text(object_name="fluxdep.picker.half", value=half)
            else:
                ui.click("Erase all")

        assert ui.observe(object_name=stage).text == f"{label} ✓"
        # The window borrows Controller's owner, which takes no publication port.
        with monkeypatch.context() as rejected:
            rejected.setattr(ctrl.state, write, unavailable)
            edit("0.4")
            failure = ui.observe(object_name=stage)
            assert failure.text == f"{label} · unpublished"
            assert failure.tooltip == "State rejected the result"
        edit("0.3")
        assert ui.observe(object_name=stage).text == f"{label} ✓"


def _check_busy(ui: ComponentDriver) -> None:
    assert ui.observe(object_name=SAMPLE).text == "2 Sample · computing"
    for name in (ALIGN, SAMPLE, SPECTRUM_CHOICE):
        assert not ui.observe(object_name=name).enabled
    for command in ("Edit…", "Open…", "Save…"):
        assert not ui.observe(command).enabled
    ui.select_tab("Fit")
    assert ui.tabs("Fit").current == "Spectra"
    # Fit owns both Search and Export; a rejected switch leaves neither reachable.
    assert not {"fluxdep.fit.search", "fluxdep.fit.export_params"}.intersection(
        w.object_name for w in ui.visible().widgets
    )


@pytest.fixture
def two_spectra(twotone_controller: Controller) -> Iterator[Controller]:
    state = twotone_controller.state
    state.put_spectrum(replace(state.get_spectrum("two"), name="other.h5"))
    ctrl = Controller(
        state, interactive_background=lambda work, done, error: done(work())
    )
    yield ctrl
    ctrl.interactive.dispose()


def test_twotone_view_and_history_survive_switches_and_outside_edits_leave_fit_visible(
    qapp, two_spectra: Controller
):
    with picker_window(two_spectra) as ui:
        ui.click(object_name=SAMPLE)
        _wait_picker(ui)
        before = ui.observe(object_name=STATUS).text.splitlines()[0]
        ui.click("Erase all")
        assert ui.observe(object_name=STATUS).text.startswith("Points: 0")
        caption = ui.observe(object_name=SPECTRUM_CHOICE).text
        ui.enter_text(object_name="fluxdep.picker.gray_lower", value="-0.5")
        assert ui.text_input(object_name="fluxdep.picker.gray_lower").text == "-0.5"
        ui.press_key(Qt.Key.Key_S, object_name=SPECTRUM)
        assert ui.observe("Select (S)").checked
        ui.press_key(Qt.Key.Key_BracketRight, object_name=SPECTRUM)
        assert ui.observe(object_name="fluxdep.picker.brush_radius").text == "16 px"
        ui.wheel_at(ui.plot_point(0, 4.8, object_name=SPECTRUM), steps=2)
        limits = spectrum_axes(ui)
        assert limits.xlim[1] - limits.xlim[0] < 2
        ui.select_tab("Source 2")
        _wait_picker(ui)
        assert ui.tabs("Display").current == "Source 2"
        ui.select_combo(
            "2/2 · other.h5 — TwoTone · aligned · 0 pts", object_name=SPECTRUM_CHOICE
        )
        assert "other.h5" in ui.observe(object_name=SPECTRUM_CHOICE).text
        ui.select_combo(caption, object_name=SPECTRUM_CHOICE)
        assert ui.observe(object_name=SPECTRUM_CHOICE).text == caption
        _check_restored_view(ui, limits, before)
        _check_fit_stays_visible(ui, two_spectra)


def _check_restored_view(
    ui: ComponentDriver, limits: PlotAxesObservation, before: str
) -> None:
    assert ui.tabs("Display").current == "Source 2"
    assert ui.observe("Select (S)").checked
    assert ui.observe(object_name="fluxdep.picker.brush_radius").text == "16 px"
    assert spectrum_axes(ui).xlim == limits.xlim
    ui.click(object_name=ALIGN)
    assert ui.observe(object_name=ALIGN).checked
    ui.click(object_name=SAMPLE)
    _wait_picker(ui)
    assert ui.tabs("Display").current == "Source 2"
    assert spectrum_axes(ui).ylim == limits.ylim
    ui.select_tab("Display")
    _wait_picker(ui)
    assert ui.text_input(object_name="fluxdep.picker.gray_lower").text == "-0.5"
    assert ui.observe(object_name=STATUS).text.startswith("Points: 0")
    ui.click("Undo (Ctrl+Z)")
    _wait_picker(ui)
    assert ui.observe(object_name=STATUS).text.splitlines()[0] == before
    ui.click(object_name="fluxdep.picker.redo")
    _wait_picker(ui)
    assert ui.observe(object_name=STATUS).text.startswith("Points: 0")


def _check_fit_stays_visible(ui: ComponentDriver, ctrl: Controller) -> None:
    ctrl.set_points(
        "other.h5",
        np.array([0.0]),
        np.array([4.8]),
        synthetic_pick_state(ctrl.state, "other.h5"),
    )
    ui.select_tab("Fit")
    assert ui.tabs("Fit").current == "Fit"
    filter_button = "fluxdep.fit.stage.filter"
    ui.click(object_name=filter_button)
    assert ui.observe(object_name=filter_button).checked
    row = "fluxdep.picker.spectrum_row.other.h5"
    before = ui.observe(object_name=row).text
    # The local Spectrum and Align controls are hidden on Fit; upstream owners can still edit.
    ctrl.set_active_spectrum("other.h5")
    assert ui.tabs("Fit").current == "Fit"
    assert ui.observe(object_name=row).text == before
    ctrl.set_alignment("other.h5", -0.2, 0.5)
    assert ui.tabs("Fit").current == "Fit"
    assert ui.observe(object_name=filter_button).checked
    assert "flux -0.07–1.36" in ui.observe(object_name=row).text
    ui.select_tab("Spectra")
    assert "other.h5" in ui.observe(object_name=SPECTRUM_CHOICE).text
    ui.click(object_name=ALIGN)
    assert ui.text_input(object_name="fluxdep.picker.half").text == "-0.2"
    assert ui.text_input(object_name="fluxdep.picker.integer").text == "0.5"


def test_floating_detection_is_retracted_on_leaving_sample(
    qapp, two_spectra: Controller
):
    with picker_window(two_spectra) as ui:
        ui.click(object_name=SAMPLE)
        _wait_picker(ui)
        assert ui.observe(object_name=DOCK).visible
        assert not ui.observe(object_name=DOCK).top_level
        ui.click(object_name="qt_dockwidget_floatbutton")
        assert ui.observe(object_name=DOCK).top_level
        ui.select_tab("Signal")
        assert ui.tabs("Display").current == "Signal"
        ui.click(object_name=ALIGN)
        assert ui.observe(object_name=ALIGN).checked
        assert not any(w.object_name == DOCK for w in ui.visible().widgets)
        ui.click(object_name=SAMPLE)
        assert ui.observe(object_name=DOCK).visible
        assert not ui.observe(object_name=DOCK).top_level
        assert ui.tabs("Display").current == "Signal"


def test_floating_sample_toolbar_shows_only_on_sample(qapp, two_spectra: Controller):
    with picker_window(two_spectra) as ui:
        ui.click(object_name=SAMPLE)
        _wait_picker(ui)
        before = ui.observe(object_name=STATUS).text.splitlines()[0]
        float_toolbar(ui)
        ui.click("Erase all")
        _wait_picker(ui)
        assert ui.observe(object_name=STATUS).text.startswith("Points: 0")
        ui.click(object_name=ALIGN)
        assert ui.observe(object_name=ALIGN).checked
        assert not toolbar_on_screen(ui)
        ui.click(object_name=SAMPLE)
        assert ui.observe(object_name=TOOLBAR).top_level
        # Shortcuts need the main window active, not the returning toolbar.
        ui.click_at(
            *ui.plot_point(0, 4.8, object_name=SPECTRUM),
            button=Qt.MouseButton.RightButton,
        )
        ui.press_key(
            Qt.Key.Key_Z,
            object_name=SPECTRUM,
            modifiers=Qt.KeyboardModifier.ControlModifier,
        )
        _wait_picker(ui)
        assert ui.observe(object_name=STATUS).text.splitlines()[0] == before
