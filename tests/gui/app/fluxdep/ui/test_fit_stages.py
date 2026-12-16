"""Fit page stages: Filter -> Search -> Show locks and the resident Filter stage."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QLineEdit,
    QPushButton,
    QToolBar,
)
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_result import (
    perfect_fit_result,
    synthetic_search_input,
)
from tests.gui.app.fluxdep._window import (
    click_fit_stage,
    close_discarding_changes,
    fit_stage_button,
    fit_stage_status,
    named,
    show_canvas,
)


def _record_fit(ctrl: Controller, search_db: str) -> None:
    ctrl.set_fit_params(
        search_db,
        ParamBounds(EJ=(3.0, 12.0), EC=(0.3, 1.5), EL=(0.2, 1.2)),
        TransitionDict({"transitions": [(0, 1)]}),
        None,
        None,
    )
    bounds = ParamBounds(EJ=(3.0, 12.0), EC=(0.3, 1.5), EL=(0.2, 1.2))
    fluxs, freqs = ctrl.selected_pointcloud()
    ctrl.record_search_result(
        perfect_fit_result(fluxs, freqs, bounds),
        synthetic_search_input(ctrl.state, fluxs, freqs, bounds),
    )


def _statuses(panel: AnalyzePanelWidget) -> tuple[str, str, str]:
    return (
        fit_stage_status(panel, "filter"),
        fit_stage_status(panel, "search"),
        fit_stage_status(panel, "show"),
    )


@pytest.fixture
def panel(qapp, cross_controller):
    widget = AnalyzePanelWidget(cross_controller)
    widget.show()
    yield widget, cross_controller
    widget.quiesce()
    widget.detach()
    widget.dispose()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


@pytest.fixture
def window(qapp, cross_controller):
    view = MainWindow(cross_controller)
    view.show()
    yield view, cross_controller
    close_discarding_changes(view)
    view.deleteLater()
    qapp.processEvents()


def _red_tint_area(path) -> int:
    with Image.open(path) as screenshot:
        red, green, blue = np.asarray(
            screenshot.convert("RGB"), dtype=np.int16
        ).transpose(2, 0, 1)
        return int(np.count_nonzero((red - green > 20) & (red - blue > 20)))


def test_opening_filter_enables_search_and_reopening_keeps_display_and_undo(
    window, tmp_path
):
    view, _ = window
    driver = ComponentDriver(view)
    driver.select_tab("Fit")
    assert driver.observe(object_name="fluxdep.fit.stage.search").enabled
    assert driver.observe(object_name="fluxdep.fit.stage.filter").text == "1 Filter ✓"
    driver.screenshot(tmp_path / "01-filter-open.png")

    driver.click("Erase all")
    driver.click("Show changes")
    assert driver.observe("Undo (Ctrl+Z)").enabled
    assert driver.observe("Show changes").checked is False
    status = "fluxdep.picker.status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 0/4"))
    erased = "fluxdep.picker.show_erased"
    assert driver.observe(object_name=erased).checked is False
    canvas = "fluxdep.picker.spectrum"
    driver.wheel_at(driver.plot_point(0.5, 4.5, object_name=canvas), steps=1)
    zoom = driver.plots().axes[0].xlim
    without_tint = driver.screenshot(tmp_path / "02-filter-erased-tint-off.png")
    driver.click(object_name=erased)
    assert driver.observe(object_name=erased).checked is True
    with_tint = driver.screenshot(tmp_path / "03-filter-erased-tint-on.png")
    assert _red_tint_area(with_tint) > _red_tint_area(without_tint) + 10_000

    driver.click(object_name="fluxdep.fit.stage.search")
    driver.screenshot(tmp_path / "04-search-unlocked.png")
    driver.click(object_name="fluxdep.fit.stage.filter")
    assert driver.observe("Show changes").checked is False
    assert driver.observe(object_name=erased).checked is True
    # Returning to unchanged data keeps the completed preview, not a new debounce.
    assert driver.observe(object_name=status).text.startswith("Selected 0/4")
    assert driver.plots().axes[0].xlim == zoom
    reopened = driver.screenshot(tmp_path / "05-filter-reopened.png")
    assert _red_tint_area(reopened) > _red_tint_area(without_tint) + 10_000
    assert driver.observe("Undo (Ctrl+Z)").enabled
    driver.click("Undo (Ctrl+Z)")
    qt_until(
        lambda: driver.observe(object_name="fluxdep.picker.status").text.startswith(
            "Selected 4/4"
        ),
        label="Filter projection after Undo",
    )
    restored = driver.screenshot(tmp_path / "06-filter-restored.png")
    assert _red_tint_area(restored) < _red_tint_area(reopened) - 10_000


def test_filter_refreshes_after_align_and_sample_edits_without_losing_zoom(
    qapp, onetone_controller, tmp_path
):
    view = MainWindow(onetone_controller)
    view.show()
    driver = ComponentDriver(view)
    canvas = "fluxdep.picker.spectrum"
    status = "fluxdep.picker.status"
    try:
        driver.click(object_name="fluxdep.stage.sample")
        driver.select_tab("Fit")
        qt_until(
            lambda: driver.observe(object_name=status).text.startswith("Selected 2/2")
        )
        first_axes = driver.plots().axes[0]
        driver.wheel_at(
            driver.plot_point(
                sum(first_axes.xlim) / 2, sum(first_axes.ylim) / 2, object_name=canvas
            ),
            steps=1,
        )
        zoom = driver.plots().axes[0].xlim
        driver.screenshot(tmp_path / "01-filter-zoomed.png")

        driver.select_tab("Spectra")
        driver.click(object_name="fluxdep.stage.align")
        driver.enter_text(value="0.25", object_name="fluxdep.picker.half")
        driver.screenshot(tmp_path / "02-alignment-edited.png")
        driver.select_tab("Fit")
        qt_until(
            lambda: driver.observe(object_name=status).text.startswith("Selected 2/2")
        )
        assert driver.plots().axes[0].xlim == zoom
        driver.screenshot(tmp_path / "03-filter-realigned.png")
        driver.click("Reset view (Home)")
        assert driver.plots().axes[0].xlim != first_axes.xlim

        driver.select_tab("Spectra")
        driver.click(object_name="fluxdep.stage.sample")
        driver.press_key(Qt.Key.Key_End, object_name="fluxdep.picker.threshold")
        driver.screenshot(tmp_path / "04-sample-no-points.png")
        driver.select_tab("Fit")
        assert driver.observe("Select points on a spectrum first.").visible
        driver.screenshot(tmp_path / "05-filter-no-points.png")

        driver.select_tab("Spectra")
        driver.click("Undo")
        driver.select_tab("Fit")
        qt_until(
            lambda: driver.observe(object_name=status).text.startswith("Selected 2/2")
        )
        driver.screenshot(tmp_path / "06-filter-restored.png")
    finally:
        close_discarding_changes(view)
        view.deleteLater()
        qapp.processEvents()


def test_search_inputs_lock_until_every_sampled_spectrum_has_a_published_mask(
    panel, search_database_hdf5
):
    widget, ctrl = panel
    driver = ComponentDriver(widget)
    assert _statuses(widget) == ("open", "locked", "locked")
    assert not fit_stage_button(widget, "search").isEnabled()
    ctrl.set_selection(full_regions(ctrl.state, erased={"a": [(2, 1)]}), 0.0)
    assert _statuses(widget) == ("done", "open", "locked")
    click_fit_stage(widget, "search")
    assert widget.current_tab == "search"
    assert fit_stage_button(widget, "search").isChecked()
    _record_fit(ctrl, search_database_hdf5)
    assert _statuses(widget) == ("done", "done", "open")
    click_fit_stage(widget, "show")
    assert widget.current_tab == "show"
    # The first points for a never-filtered spectrum make Filter incomplete.
    # The previous fit stays exportable while new searches and Show are locked.
    ctrl.set_points(
        "empty",
        np.array([0.2]),
        np.array([4.3]),
        synthetic_pick_state(ctrl.state, "empty"),
    )
    assert _statuses(widget) == ("open", "done", "locked")
    assert not fit_stage_button(widget, "show").isEnabled()
    # Show stays shown: Display is off, the local view toolbar stays on.
    assert widget.current_tab == "show"
    assert _show_inputs_enabled(widget) == (False, False)
    assert named(widget, QToolBar, "fluxdep.show.toolbar").isEnabled()

    driver.click(object_name="fluxdep.fit.stage.search")
    assert not driver.observe(object_name="fluxdep.fit.search_db").enabled
    assert not driver.observe(object_name="fluxdep.fit.bounds_preset").enabled
    assert not driver.observe(object_name="fluxdep.fit.search").enabled
    driver.enter_text(value="predictor.json", object_name="fluxdep.fit.predictor_path")
    assert driver.observe(object_name="fluxdep.fit.export_params").enabled


def test_unaligned_points_lock_filter_search_and_show(
    window, search_database_hdf5, tmp_path
):
    view, ctrl = window
    # Load a sampled but not yet aligned source through State's entry seam.
    entry = ctrl.state.get_spectrum("b")
    ctrl.remove_spectrum("b")
    ctrl.state.put_spectrum(replace(entry, aligned=False))
    ctrl.set_active_spectrum("b")
    driver = ComponentDriver(view)

    driver.select_tab("Fit")
    driver.screenshot(tmp_path / "01-fit-locked.png")
    for stage in ("filter", "search", "show"):
        assert not driver.observe(object_name=f"fluxdep.fit.stage.{stage}").enabled
    assert driver.observe("Align all spectra with points to use Filter.").visible

    driver.select_tab("Spectra")
    driver.click(object_name="fluxdep.stage.align")
    driver.screenshot(tmp_path / "02-align-b.png")
    driver.select_tab("Fit")
    driver.screenshot(tmp_path / "03-fit-unlocked.png")
    for stage in ("filter", "search"):
        assert driver.observe(object_name=f"fluxdep.fit.stage.{stage}").enabled


def _search_inputs_enabled(panel: AnalyzePanelWidget) -> tuple[bool, bool]:
    """Whether the Search database field and bounds preset take input."""
    return (
        named(panel, QLineEdit, "fluxdep.fit.search_db").isEnabled(),
        named(panel, QComboBox, "fluxdep.fit.bounds_preset").isEnabled(),
    )


def _show_inputs_enabled(panel: AnalyzePanelWidget) -> tuple[bool, bool]:
    """Whether Show's Auto limits and Apply take input."""
    return (
        named(panel, QPushButton, "fluxdep.show.auto_limits").isEnabled(),
        named(panel, QPushButton, "fluxdep.show.apply").isEnabled(),
    )


def test_a_locked_search_is_shown_disabled_until_it_unlocks(panel):
    widget, ctrl = panel
    widget.show_tab("search")
    assert widget.current_tab == "search"
    assert fit_stage_status(widget, "search") == "locked"
    assert _search_inputs_enabled(widget) == (False, False)
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    assert _search_inputs_enabled(widget) == (True, True)


def test_search_stays_shown_but_disabled_when_it_locks_later(panel):
    widget, ctrl = panel
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    click_fit_stage(widget, "search")
    assert _search_inputs_enabled(widget) == (True, True)
    # Republishing points for a previously filtered spectrum preserves completion.
    ctrl.set_points(
        "b", np.array([0.8]), np.array([4.8]), synthetic_pick_state(ctrl.state, "b")
    )
    assert widget.current_tab == "search"
    assert _search_inputs_enabled(widget) == (True, True)
    # The first points for a spectrum without a region lock Search again.
    ctrl.set_points(
        "empty",
        np.array([0.2]),
        np.array([4.3]),
        synthetic_pick_state(ctrl.state, "empty"),
    )
    assert widget.current_tab == "search"
    assert _search_inputs_enabled(widget) == (False, False)


@pytest.mark.parametrize("leave_fit", [True, False], ids=["spectra", "search"])
def test_show_defers_redraw_until_visible(
    window, tmp_path, search_database_hdf5, leave_fit
):
    view, ctrl = window
    driver = ComponentDriver(view)
    driver.resize_window(1100, 800)
    evidence = Path(os.environ.get("FLUXDEP_REVIEW_EVIDENCE", str(tmp_path)))
    tag = "spectra" if leave_fit else "search"
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    _record_fit(ctrl, search_database_hdf5)
    driver.select_tab("Fit")
    driver.click(object_name="fluxdep.fit.stage.show")
    figure = show_canvas(view).figure
    (before,) = figure.axes
    driver.screenshot(evidence / f"show-{tag}-01-before.png")

    def leave() -> None:
        if leave_fit:
            driver.select_tab("Spectra")
        else:
            driver.click(object_name="fluxdep.fit.stage.search")

    def return_to_show() -> None:
        if leave_fit:
            driver.select_tab("Fit")
        else:
            driver.click(object_name="fluxdep.fit.stage.show")

    leave()
    driver.screenshot(evidence / f"show-{tag}-02-away.png")
    ctrl.set_points(
        "b", np.array([0.8]), np.array([4.8]), synthetic_pick_state(ctrl.state, "b")
    )
    assert figure.axes == [before], (
        "a source change must not rebuild the hidden overlay"
    )
    _record_fit(ctrl, search_database_hdf5)
    assert figure.axes == [before], "a new fit must not rebuild the hidden overlay"

    return_to_show()
    (updated,) = figure.axes
    assert updated is not before
    driver.screenshot(evidence / f"show-{tag}-03-return.png")
    leave()
    return_to_show()
    assert figure.axes == [updated], "returning without a change keeps the drawing"
    driver.screenshot(evidence / f"show-{tag}-04-unchanged.png")


def test_show_stays_shown_with_display_disabled_while_locked(
    panel, search_database_hdf5
):
    widget, ctrl = panel
    widget.show_tab("show")
    assert fit_stage_status(widget, "show") == "locked"
    assert _show_inputs_enabled(widget) == (False, False)
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    _record_fit(ctrl, search_database_hdf5)
    assert _show_inputs_enabled(widget) == (True, True)
    ctrl.set_points(
        "empty",
        np.array([0.2]),
        np.array([4.3]),
        synthetic_pick_state(ctrl.state, "empty"),
    )
    assert widget.current_tab == "show"
    assert _show_inputs_enabled(widget) == (False, False)
    # The toolbar only moves this viewer's view of the drawing.
    assert named(widget, QToolBar, "fluxdep.show.toolbar").isEnabled()
    ctrl.interactive.begin_cross_selection()
    assert _show_inputs_enabled(widget) == (True, True)
