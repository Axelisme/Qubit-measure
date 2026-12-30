from dataclasses import replace

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import PathCollection
from matplotlib.patches import Rectangle
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QToolBar
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import DatabaseSearchResult, ParamBounds
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.services.fit import FitService, PbarFactory, SearchInput
from zcu_tools.gui.session.adapters.qt_progress_transport import QtProgressTransport
from zcu_tools.gui.session.services.progress import ProgressService

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._search_result import perfect_fit_for_capture
from tests.gui.app.fluxdep._search_runtime import ControlledBackground
from tests.gui.app.fluxdep._window import (
    COLD_COMPILE_MS,
    SPECTRUM_CHOICE,
    picker_control,
)
from tests.gui.app.fluxdep.ui.interactive._picker_window import (
    TOOLBAR,
    analysis_window,
    float_toolbar,
    full_draws,
    picker_window,
    spectrum_axes,
    toolbar_on_screen,
)

FILTER = "fluxdep.fit.stage.filter"
SEARCH_STAGE = "fluxdep.fit.stage.search"
SHOW_STAGE = "fluxdep.fit.stage.show"
SEARCH = "fluxdep.fit.search"
STATUS = "fluxdep.picker.status"
SPECTRUM = "fluxdep.picker.spectrum"


def _status(ui: ComponentDriver, count: str) -> None:
    assert (
        ui.observe(object_name=STATUS).text == f"Points: {count} kept (checked spectra)"
    )


def _fit(ui: ComponentDriver) -> None:
    ui.select_tab("Fit")
    assert ui.tabs("Fit").current == "Fit"


def _spectra(ui: ComponentDriver) -> None:
    ui.select_tab("Spectra")
    assert ui.tabs("Fit").current == "Spectra"


def _point(ui: ComponentDriver, x: float, y: float) -> tuple[int, int]:
    return ui.plot_point(x, y, object_name=SPECTRUM)


def test_filter_opens_all_selected_and_brush_history_survives_reopen(
    qapp, cross_controller: Controller
):
    with analysis_window(cross_controller) as window:
        ui = ComponentDriver(window)
        _fit(ui)
        assert ui.observe(object_name=FILTER).text == "1 Filter ✓"
        assert ui.observe(object_name=SEARCH_STAGE).enabled
        _status(ui, "4/4")
        qt_until(
            lambda: len(spectrum_axes(ui).image_limits) == 2,
            label="Filter backgrounds delivered",
            watchdog_ms=COLD_COMPILE_MS,
        )
        ui.click("Erased")
        assert ui.observe("Erased").checked is False
        start, end = _point(ui, 0.2, 4.3), _point(ui, 0.4, 4.3)
        canvas = picker_control(window, "spectrum", FigureCanvasQTAgg)
        with full_draws(canvas) as draws, ui.hold_at(*start) as move:
            move(end)
            _status(ui, "2/4")
            assert ui.plot_marker_count(object_name=SPECTRUM) == 2
            assert not ui.observe("Undo (Ctrl+Z)").enabled
            assert draws == []
        _status(ui, "2/4")
        assert ui.observe("Undo (Ctrl+Z)").enabled
        ui.click("Erased area")
        assert ui.observe("Erased area").checked
        assert len(spectrum_axes(ui).image_limits) == 4
        ui.click(object_name=SEARCH_STAGE)
        assert ui.observe(object_name=SEARCH_STAGE).checked
        ui.click(object_name=FILTER)
        _status(ui, "2/4")
        assert ui.observe("Erased area").checked
        assert not ui.observe("Erased").checked
        assert len(spectrum_axes(ui).image_limits) == 4
        ui.click("Undo (Ctrl+Z)")
        _status(ui, "4/4")
        assert not ui.observe("Undo (Ctrl+Z)").enabled
        ui.click(object_name="fluxdep.picker.redo")
        _status(ui, "2/4")
        ui.click("Select (S)")
        assert ui.observe("Select (S)").checked
        ui.drag_at(end, start)
        _status(ui, "4/4")


def test_filter_toolbar_stays_usable_and_remembers_each_background_range(
    qapp, twotone_controller: Controller
):
    ctrl = twotone_controller
    ctrl.set_points(
        "two",
        np.array([-0.2, 0.2]),
        np.array([4.74, 4.86]),
        synthetic_pick_state(ctrl.state, "two"),
    )
    with picker_window(ctrl) as ui:
        _fit(ui)
        _status(ui, "2/2")
        _change_and_revisit_gray_ranges(ui)
        _move_toolbar(ui)
        ui.click("Select (S)")
        assert ui.observe("Select (S)").checked
        ui.click("Erase all")
        _status(ui, "0/2")
        ui.click("Restore all")
        _status(ui, "2/2")
        ui.click_at(*_point(ui, 0.5, 4.8), button=Qt.MouseButton.RightButton)
        _status(ui, "2/2")
        ui.click(object_name="fluxdep.picker.undo")
        _status(ui, "0/2")
        ui.close_window()
        assert ui.dialogs()[0].title == "Unsaved changes"
        ui.dialog("Unsaved changes").click("Don't save")
        qt_until(
            lambda: not ui.visible().widgets,
            label="Filter and its moved toolbar closed",
        )


def test_filter_brush_covers_its_chosen_radius_and_less_data_after_zooming_in(
    qapp, cross_controller: Controller
):
    with picker_window(cross_controller) as ui:
        _fit(ui)
        _status(ui, "4/4")
        # Two points share the grid cell centred here; the brush selects by cell.
        x, y = _point(ui, 0.4, 4.3)
        beside = (x + 50, y)
        ui.click_at(*beside)
        _status(ui, "4/4")
        ui.wheel_at(beside, steps=100, modifiers=Qt.KeyboardModifier.ControlModifier)
        assert ui.observe(object_name="fluxdep.picker.brush_radius").text == "80 px"
        ui.click_at(*beside)
        _status(ui, "2/4")
        ui.click("Undo (Ctrl+Z)")
        _status(ui, "4/4")
        # Zoom keeps the data under the pointer, so the cell moves out of reach.
        ui.wheel_at(beside, steps=6)
        ui.click_at(*beside)
        _status(ui, "4/4")


def test_floating_filter_toolbar_shows_only_on_filter_and_closes_with_the_window(
    qapp, cross_controller: Controller
):
    with picker_window(cross_controller) as ui:
        _fit(ui)
        float_toolbar(ui)
        ui.click("Select (S)")
        assert ui.observe("Select (S)").checked
        ui.click("Erase all")
        _status(ui, "0/4")
        ui.click(object_name=SEARCH_STAGE)
        assert ui.observe(object_name=SEARCH_STAGE).checked
        assert not toolbar_on_screen(ui)
        ui.click(object_name=FILTER)
        assert ui.observe(object_name=TOOLBAR).top_level
        # Shortcuts need the main window active, not the returning toolbar.
        ui.click_at(*_point(ui, 0.4, 4.3), button=Qt.MouseButton.RightButton)
        ui.press_key(
            Qt.Key.Key_Z,
            object_name=SPECTRUM,
            modifiers=Qt.KeyboardModifier.ControlModifier,
        )
        _status(ui, "4/4")
        _spectra(ui)
        assert not toolbar_on_screen(ui)
        _fit(ui)
        assert ui.observe(object_name=TOOLBAR).top_level
        ui.close_window()
        ui.dialog("Unsaved changes").click("Don't save")
        qt_until(
            lambda: not ui.visible().widgets, label="Filter and its toolbar closed"
        )


def test_floating_toolbar_hidden_by_the_user_stays_hidden_on_return(
    qapp, cross_controller: Controller
):
    with analysis_window(cross_controller) as window:
        ui = ComponentDriver(window)
        _fit(ui)
        float_toolbar(ui)
        # The driver cannot join Qt's own dock-area menu; this is its Tools entry.
        tools_entry = picker_control(window, "tools", QToolBar).toggleViewAction()
        assert tools_entry is not None
        tools_entry.trigger()
        assert not toolbar_on_screen(ui)
        ui.click(object_name=SEARCH_STAGE)
        ui.click(object_name=FILTER)
        assert ui.observe(object_name=FILTER).checked
        assert not toolbar_on_screen(ui)
        tools_entry.trigger()
        assert ui.observe(object_name=TOOLBAR).top_level


def _change_and_revisit_gray_ranges(ui: ComponentDriver) -> None:
    prefix = "fluxdep.picker.filter_background_"
    edited = {}
    for mode, label in (("z", "|z| (σ)"), ("s", "S (σ)"), ("mag", "Mag (a.u.)")):
        ui.click(object_name=prefix + mode)
        assert ui.observe(object_name=prefix + mode).checked
        qt_until(
            lambda: len(spectrum_axes(ui).image_limits) == 1,
            label=f"{mode} background delivered",
            watchdog_ms=COLD_COMPILE_MS,
        )
        (hist,) = [axis for axis in ui.plots().axes if axis.xlabel == label]
        (bounds,) = spectrum_axes(ui).image_limits
        low, high = bounds
        assert low is not None and high is not None and low < high
        target = (low + high) / 2
        y = (hist.ylim[0] * hist.ylim[1]) ** 0.5
        start = ui.plot_point(high, y, object_name="fluxdep.picker.filter_histogram")
        end = ui.plot_point(target, y, object_name="fluxdep.picker.filter_histogram")
        ui.drag_at(start, end)
        (result,) = spectrum_axes(ui).image_limits
        assert result == pytest.approx((low, target), abs=(high - low) * 0.03)
        edited[mode] = result
    # QAction shortcuts use the real focus, which the last histogram drag held.
    ui.click_at(*_point(ui, 0.5, 4.8), button=Qt.MouseButton.RightButton)
    _status(ui, "2/2")
    for mode in ("z", "s", "mag"):
        ui.press_key(Qt.Key.Key_V, object_name=SPECTRUM)
        assert ui.observe(object_name=prefix + mode).checked
        assert spectrum_axes(ui).image_limits == (edited[mode],)
    assert not ui.observe("Undo (Ctrl+Z)").enabled


def _move_toolbar(ui: ComponentDriver) -> None:
    top = ui.observe(object_name=TOOLBAR).bounds
    canvas = ui.observe(object_name=SPECTRUM).bounds
    assert top is not None and canvas is not None
    x, y, _, height = top
    _, canvas_y, _, canvas_h = canvas
    with ui.hold_at(x + 7, y + height // 2) as move:
        move((x + 33, y + height // 2))
        move((x + 33, canvas_y + canvas_h - 2))
    bottom = ui.observe(object_name=TOOLBAR).bounds
    assert bottom is not None and bottom[1] > canvas_y + canvas_h // 2


def test_unchecked_spectrum_cannot_be_edited_but_still_contributes_to_search(
    qapp,
    cross_controller: Controller,
    search_database_hdf5: str,
    monkeypatch: pytest.MonkeyPatch,
):
    state = cross_controller.state
    source = state.get_spectrum("b")
    state.remove_spectrum("b")
    state.put_spectrum(
        replace(source, raw={**source.raw, "freqs": np.array([4.0, 4.3, 5.2])})
    )
    background = ControlledBackground()
    progress = QtProgressTransport()
    ctrl = Controller(
        cross_controller.state,
        search_runtime=FluxDepSearchRuntime(background, ProgressService(progress)),
    )
    ctrl.set_fit_params(
        search_database_hdf5,
        ParamBounds(EJ=(3, 12), EC=(0.3, 1.5), EL=(0.2, 1.2)),
        TransitionDict({"transitions": [(0, 1)]}),
        None,
        None,
    )

    # Replace only the numeric kernel; its output echoes the real captured cloud into Show.
    def fit(
        _service: FitService,
        inputs: SearchInput,
        *,
        pbar_factory: PbarFactory | None = None,
        cancel_requested=None,
    ) -> DatabaseSearchResult:
        return perfect_fit_for_capture(inputs)

    monkeypatch.setattr(FitService, "compute_search", fit)
    try:
        with analysis_window(ctrl) as window:
            ui = ComponentDriver(window)
            _fit(ui)
            canvas = picker_control(window, "spectrum", FigureCanvasQTAgg)
            _check_hidden_spectrum(ui, canvas)
            ui.click(object_name=SEARCH_STAGE)
            assert ui.observe(object_name=SEARCH_STAGE).checked
            assert ui.observe(object_name=SEARCH).enabled
            ui.click(object_name=SEARCH)
            assert ui.observe(object_name="fluxdep.fit.cancel").enabled
            assert background.work is not None
            background.deliver(background.work())
            assert ui.observe(object_name=SHOW_STAGE).enabled
            ui.click(object_name=SHOW_STAGE)
            assert any(
                "Explained 1 of 1 points" in w.text for w in ui.visible().widgets
            )
    finally:
        progress.deleteLater()


def _check_hidden_spectrum(ui: ComponentDriver, canvas: FigureCanvasQTAgg) -> None:
    hidden = "fluxdep.picker.spectrum_row.b"
    visible = "fluxdep.picker.spectrum_row.a"
    qt_until(
        lambda: len(spectrum_axes(ui).image_limits) == 2,
        label="both scan backgrounds delivered",
        watchdog_ms=COLD_COMPILE_MS,
    )
    ui.click(object_name=hidden)
    assert not ui.observe(object_name=hidden).checked
    ui.plot_pointer_at(_point(ui, 0.4, 4.3), object_name=SPECTRUM)
    assert ui.plot_marker_count(object_name=SPECTRUM) == 3
    assert len(spectrum_axes(ui).image_limits) == 1

    def visible_frames() -> list[Rectangle]:
        return [
            p
            for p in canvas.figure.axes[0].patches
            if isinstance(p, Rectangle) and p.get_visible()
        ]

    assert not visible_frames()
    row_text = ui.observe(object_name=hidden).text
    assert ui.hover(row_text) == "b"
    (frame,) = visible_frames()
    assert frame.get_bbox().bounds == pytest.approx((0, 4, 1, 1.2))
    assert ui.plot_marker_count(object_name=SPECTRUM) == 4
    assert len(spectrum_axes(ui).image_limits) == 1
    ui.click_at(*_point(ui, 0.4, 4.3))
    assert "2 of 3 points kept" in ui.observe(object_name=visible).text
    assert "1 of 1 points kept" in ui.observe(object_name=hidden).text
    ui.hover(ui.observe(object_name=visible).text)
    (frame,) = visible_frames()
    assert frame.get_bbox().bounds == pytest.approx((0, 4, 1, 1))
    ui.click("Erase all")
    _status(ui, "0/3")
    assert "0 of 3 points kept" in ui.observe(object_name=visible).text
    assert "1 of 1 points kept" in ui.observe(object_name=hidden).text
    assert not ui.observe(object_name=hidden).checked


def test_filter_refreshes_from_alignment_and_new_points_without_losing_zoom(
    qapp, onetone_controller: Controller
):
    ctrl = onetone_controller
    with analysis_window(ctrl) as window:
        ui = ComponentDriver(window)

        def plot() -> Axes:
            # Sample keeps a hidden canvas of the same name.
            (canvas,) = (
                c
                for c in window.findChildren(FigureCanvasQTAgg, SPECTRUM)
                if c.isVisible()
            )
            return canvas.figure.axes[0]

        def background() -> tuple[float, ...]:
            # The driver reports colour limits, not where an image lies.
            return next((tuple(i.get_extent()) for i in plot().get_images()), ())

        def marked_fluxes() -> list[float]:
            return sorted(
                float(x)
                for marks in plot().collections
                if isinstance(marks, PathCollection) and marks.get_visible()
                for x, _ in np.asarray(marks.get_offsets()).tolist()
            )

        ui.click(object_name="fluxdep.stage.sample")
        assert ui.observe(object_name=STATUS).text == "Threshold: 1, points: 2"
        _fit(ui)
        _status(ui, "2/2")
        before = spectrum_axes(ui)
        ui.wheel_at(_point(ui, sum(before.xlim) / 2, sum(before.ylim) / 2), steps=1)
        zoom = spectrum_axes(ui)
        assert zoom.xlim != before.xlim
        row = "fluxdep.picker.spectrum_row.one"
        assert "flux 0.30–1.30" in ui.observe(object_name=row).text
        qt_until(lambda: bool(background()), label="first background delivered")
        old_background, old_marks = background(), marked_fluxes()
        _spectra(ui)
        ui.click(object_name="fluxdep.stage.align")
        assert ui.observe(object_name="fluxdep.stage.align").checked
        ui.enter_text(value="0.25", object_name="fluxdep.picker.half")
        assert ui.text_input(object_name="fluxdep.picker.half").text == "0.25"
        _fit(ui)
        _status(ui, "2/2")
        assert "flux 0.22–1.33" in ui.observe(object_name=row).text
        qt_until(
            lambda: background() not in ((), old_background),
            label="background moved to the new alignment",
        )
        assert background()[:2] == pytest.approx((0.22, 1.33), abs=0.02)
        assert len(marked_fluxes()) == 2 and marked_fluxes() != old_marks
        assert (spectrum_axes(ui).xlim, spectrum_axes(ui).ylim) == (
            zoom.xlim,
            zoom.ylim,
        )
        _spectra(ui)
        ui.click(object_name="fluxdep.stage.sample")
        assert ui.observe(object_name=STATUS).text == "Threshold: 1, points: 2"
        ui.press_key(Qt.Key.Key_End, object_name="fluxdep.picker.threshold")
        assert ui.observe(object_name=STATUS).text == "Threshold: 100, points: 0"
        _fit(ui)
        assert ui.observe("Select points on a spectrum first.").visible
        _spectra(ui)
        ui.click("Undo")
        assert ui.observe(object_name=STATUS).text == "Threshold: 1, points: 2"
        _fit(ui)
        _status(ui, "2/2")
        assert (spectrum_axes(ui).xlim, spectrum_axes(ui).ylim) == (
            zoom.xlim,
            zoom.ylim,
        )
        _spectra(ui)
        ctrl.set_points(
            "one",
            np.array([0.5]),
            np.array([5.5]),
            synthetic_pick_state(ctrl.state, "one"),
        )
        _fit(ui)
        _status(ui, "1/1")
        # Half 0.25 and integer 0.7 give a 0.9 period around flux 0.5.
        assert marked_fluxes() == pytest.approx([0.5 + 0.25 / 0.9])


def test_filter_locks_unaligned_points_and_search_waits_for_new_mask(
    qapp, cross_controller: Controller, onetone_controller: Controller
):
    state = cross_controller.state
    state.remove_spectrum("a")
    source = state.get_spectrum("b")
    state.remove_spectrum("b")
    state.put_spectrum(replace(source, aligned=False))
    state.put_spectrum(onetone_controller.state.get_spectrum("one"))
    cross_controller.set_active_spectrum("one")
    with picker_window(cross_controller) as ui:
        _fit(ui)
        for button in (FILTER, SEARCH_STAGE, SHOW_STAGE):
            assert not ui.observe(object_name=button).enabled
        assert ui.observe("Align all spectra with points to use Filter.").visible
        _spectra(ui)
        ui.select_combo(
            "2/3 · b — TwoTone · loaded · 1 pts", object_name=SPECTRUM_CHOICE
        )
        assert "b —" in ui.observe(object_name=SPECTRUM_CHOICE).text
        ui.click(object_name="fluxdep.stage.align")
        assert ui.observe(object_name="fluxdep.stage.align").text == "1 Align ✓"
        _fit(ui)
        _status(ui, "1/1")
        assert ui.observe(object_name=SEARCH_STAGE).enabled
        ui.click(object_name=SEARCH_STAGE)
        assert ui.observe(object_name=SEARCH_STAGE).checked
        _spectra(ui)
        ui.select_combo(
            "3/3 · one — OneTone · aligned · 0 pts", object_name=SPECTRUM_CHOICE
        )
        assert "one" in ui.observe(object_name=SPECTRUM_CHOICE).text
        ui.click(object_name="fluxdep.stage.sample")
        assert ui.observe(object_name=STATUS).text == "Threshold: 1, points: 2"
        _fit(ui)
        assert ui.observe(object_name=SEARCH_STAGE).checked
        assert not ui.observe(object_name="fluxdep.fit.search_db").enabled
        assert not ui.observe(object_name=SEARCH).enabled
        ui.click(object_name=FILTER)
        assert ui.observe(object_name=FILTER).text == "1 Filter ✓"
        _status(ui, "3/3")
        ui.click(object_name=SEARCH_STAGE)
        assert ui.observe(object_name="fluxdep.fit.search_db").enabled
