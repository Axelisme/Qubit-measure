"""Fit page stages: Filter -> Search -> Show locks and the resident Filter stage."""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from qtpy.QtCore import QEvent
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QLineEdit,
    QPushButton,
    QToolBar,
)
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.search import ParamBounds
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.selector import SelectorWidget
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._regions import full_regions
from tests.gui.app.fluxdep._search_result import (
    perfect_fit_result,
    synthetic_search_input,
)
from tests.gui.app.fluxdep._window import (
    click_fit_stage,
    filter_button,
    fit_panel,
    fit_stage_button,
    fit_stage_status,
    named,
    picker_button,
    show_page,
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


def _selectors(panel: AnalyzePanelWidget) -> list[SelectorWidget]:
    """Selector views under panel once deferred Qt deletions have run."""
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return panel.findChildren(SelectorWidget)


def _scatter_offsets(figure: Figure) -> list[list[list[float]]]:
    return [
        np.asarray(artist.get_offsets()).tolist()
        for axes in figure.axes
        for artist in axes.collections
        if isinstance(artist, PathCollection)
    ]


def _published_view(panel: AnalyzePanelWidget) -> FigureCanvasQTAgg:
    return named(panel, FigureCanvasQTAgg, "fluxdep.filter.published")


def _shows_published_masks(panel: AnalyzePanelWidget, ctrl: Controller) -> bool:
    """Whether the Filter stage shows what Controller.render_selection draws."""
    view = _published_view(panel)
    expected = Figure()
    ctrl.render_selection(expected)
    return view.isVisibleTo(panel) and _scatter_offsets(
        view.figure
    ) == _scatter_offsets(expected)


@pytest.fixture
def panel(qapp, cross_controller):
    widget = AnalyzePanelWidget(cross_controller)
    widget.show()
    widget.show_tab("filter")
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
    view.close()
    view.deleteLater()
    qapp.processEvents()


def test_search_locks_until_every_sampled_spectrum_has_a_published_mask(
    panel, search_database_hdf5
):
    widget, ctrl = panel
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
    # Search and Show lock, though the old result is still recorded.
    ctrl.set_points("empty", np.array([0.2]), np.array([4.3]))
    assert ctrl.state.fit.has_result
    assert _statuses(widget) == ("open", "locked", "locked")
    assert not fit_stage_button(widget, "search").isEnabled()
    assert not fit_stage_button(widget, "show").isEnabled()
    # Show stays shown: Display is off, the local view toolbar stays on.
    assert widget.current_tab == "show"
    assert _show_inputs_enabled(widget) == (False, False)
    assert named(widget, QToolBar, "fluxdep.show.toolbar").isEnabled()


def test_unaligned_points_lock_filter_search_and_show(
    window, search_database_hdf5, tmp_path
):
    view, ctrl = window
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    _record_fit(ctrl, search_database_hdf5)
    ctrl.set_active_spectrum("b")
    ctrl.reset_alignment("empty")
    ctrl.reset_alignment("b")
    driver = ComponentDriver(view)

    driver.select_tab("Fit")
    driver.screenshot(tmp_path / "01-fit-locked.png")
    for stage in ("filter", "search", "show"):
        assert not driver.observe(object_name=f"fluxdep.fit.stage.{stage}").enabled
    assert not driver.observe(object_name="fluxdep.filter.edit").enabled
    assert driver.observe("Align all spectra with points to use Filter.").visible

    driver.select_tab("Spectra")
    driver.click(object_name="fluxdep.stage.align")
    driver.screenshot(tmp_path / "02-align-b.png")
    driver.click("Finish")
    driver.select_tab("Fit")
    driver.screenshot(tmp_path / "03-fit-unlocked.png")
    for stage in ("filter", "search", "show"):
        assert driver.observe(object_name=f"fluxdep.fit.stage.{stage}").enabled


def test_live_filter_draft_locks_search_and_show_until_discard_or_finish(
    panel, search_database_hdf5
):
    widget, ctrl = panel
    ctrl.set_selection(full_regions(ctrl.state), 0.0)
    _record_fit(ctrl, search_database_hdf5)
    assert _statuses(widget) == ("done", "done", "open")
    filter_button(widget, "edit").click()
    assert _statuses(widget) == ("draft", "locked", "locked")
    filter_button(widget, "discard").click()
    assert ctrl.interactive.current_cross_selection() is None
    assert _statuses(widget) == ("done", "done", "open")
    filter_button(widget, "edit").click()
    assert _statuses(widget) == ("draft", "locked", "locked")
    (selector,) = _selectors(widget)
    picker_button(selector, "finish").click()
    assert ctrl.interactive.current_cross_selection() is None
    assert _statuses(widget) == ("done", "done", "open")


def test_filter_edit_remains_available_after_leaving_fit(window, tmp_path):
    view, ctrl = window
    ctrl.set_selection(
        full_regions(ctrl.state, erased={"a": [(2, 1)], "b": [(2, 1)]}), 0.0
    )
    driver = ComponentDriver(view)

    def preview_ready() -> bool:
        return any(
            widget.text.startswith("Selected ") for widget in driver.visible().widgets
        )

    driver.select_tab("Fit")
    driver.screenshot(tmp_path / "01-published.png")
    assert driver.observe(object_name="fluxdep.filter.published").visible
    assert driver.observe(object_name="fluxdep.filter.edit").enabled
    assert not driver.observe(object_name="fluxdep.filter.discard").enabled

    driver.click(object_name="fluxdep.filter.edit")
    qt_until(preview_ready, label="Filter preview")
    driver.screenshot(tmp_path / "02-edit.png")
    assert driver.observe(object_name="fluxdep.picker.finish").enabled
    assert driver.observe(object_name="fluxdep.filter.discard").enabled
    assert not driver.observe(object_name="fluxdep.filter.published").visible

    driver.select_tab("Spectra")
    driver.screenshot(tmp_path / "03-spectra.png")
    assert driver.tabs("Spectra").current == "Spectra"
    driver.select_tab("Fit")
    qt_until(preview_ready, label="Filter preview after reattaching the draft")
    driver.screenshot(tmp_path / "04-return-to-draft.png")
    assert driver.observe(object_name="fluxdep.picker.finish").enabled

    driver.click(object_name="fluxdep.picker.finish")
    driver.screenshot(tmp_path / "05-finished.png")
    assert driver.observe(object_name="fluxdep.filter.published").visible
    assert driver.observe(object_name="fluxdep.filter.edit").enabled
    assert not driver.observe(object_name="fluxdep.filter.discard").enabled


def test_published_view_follows_a_new_publication(panel):
    widget, ctrl = panel
    assert _shows_published_masks(widget, ctrl)
    ctrl.set_selection(
        full_regions(ctrl.state, erased={"a": [(0, 0)], "b": [(2, 1)]}), 0.0
    )
    assert _shows_published_masks(widget, ctrl)


def test_edit_opens_a_session_and_leaving_filter_keeps_its_draft(window):
    view, ctrl = window
    show_page(view, "fit")
    panel = fit_panel(view)
    assert panel is not None
    filter_button(panel, "edit").click()
    context = ctrl.interactive.current_cross_selection()
    assert context is not None
    (selector,) = _selectors(panel)
    assert not _published_view(panel).isVisibleTo(panel)
    assert not filter_button(panel, "edit").isEnabled()
    assert filter_button(panel, "discard").isEnabled()
    context.plugin.stroke.execute(
        context.session, BrushStroke((BrushPoint(0.0, 4.0),), 0.0, "erase")
    )
    draft = context.session.snapshot().regions["a"].copy()

    # A programmatic stage switch also leaves Filter.
    panel.show_tab("search")
    assert _selectors(panel) == []
    assert ctrl.interactive.current_cross_selection() is context
    panel.show_tab("filter")
    (selector,) = _selectors(panel)
    assert selector.get_result().point_mask.tolist() == [False, True, True, True]
    assert ctrl.interactive.current_cross_selection() is context
    np.testing.assert_array_equal(context.session.snapshot().regions["a"], draft)
    assert context.session.can_undo()

    # Leaving the Fit page keeps the same draft as well.
    show_page(view, "spectra")
    assert _selectors(panel) == []
    show_page(view, "fit")
    assert panel.current_tab == "filter"
    assert len(_selectors(panel)) == 1
    assert ctrl.interactive.current_cross_selection() is context
    np.testing.assert_array_equal(context.session.snapshot().regions["a"], draft)


def test_edit_starts_from_the_published_mask_and_discard_keeps_it(panel):
    widget, ctrl = panel
    ctrl.set_selection(
        full_regions(ctrl.state, erased={"a": [(2, 1)], "b": [(2, 1)]}), 0.025
    )
    filter_button(widget, "edit").click()
    context = ctrl.interactive.current_cross_selection()
    assert context is not None
    (selector,) = _selectors(widget)
    assert selector.get_result().point_mask.tolist() == [True, False, True, False]
    assert context.session.snapshot().min_distance == 0.025
    context.plugin.clear.execute(context.session, None)
    filter_button(widget, "discard").click()
    assert ctrl.interactive.current_cross_selection() is None
    np.testing.assert_array_equal(ctrl.selected_pointcloud()[0], [0.0, 1.0])
    assert _selectors(widget) == []
    assert _shows_published_masks(widget, ctrl)


def test_finish_publishes_the_draft_and_returns_to_the_published_view(panel):
    widget, ctrl = panel
    filter_button(widget, "edit").click()
    context = ctrl.interactive.current_cross_selection()
    assert context is not None
    context.plugin.stroke.execute(
        context.session, BrushStroke((BrushPoint(1.0, 5.0),), 0.0, "erase")
    )
    (selector,) = _selectors(widget)
    picker_button(selector, "finish").click()
    assert ctrl.interactive.current_cross_selection() is None
    np.testing.assert_array_equal(ctrl.selected_pointcloud()[0], [0.0, 0.5, 0.5])
    assert _selectors(widget) == []
    assert _shows_published_masks(widget, ctrl)


def test_edit_without_points_stays_disabled(qapp):
    from zcu_tools.gui.app.fluxdep.state import FluxDepState

    ctrl = Controller(FluxDepState())
    widget = AnalyzePanelWidget(ctrl)
    try:
        widget.show_tab("filter")
        edit = filter_button(widget, "edit")
        assert not edit.isEnabled()
        edit.click()
        assert ctrl.interactive.current_cross_selection() is None
        assert _statuses(widget) == ("open", "locked", "locked")
    finally:
        widget.quiesce()
        widget.dispose()
        widget.deleteLater()
        ctrl.interactive.dispose()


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
    # A Filter draft locks Search; the user keeps seeing Search.
    ctrl.interactive.begin_cross_selection()
    assert widget.current_tab == "search"
    assert _search_inputs_enabled(widget) == (False, False)
    ctrl.interactive.cancel_selection()
    assert _search_inputs_enabled(widget) == (True, True)
    # Republishing points for a previously filtered spectrum preserves completion.
    ctrl.set_points("b", np.array([0.8]), np.array([4.8]))
    assert widget.current_tab == "search"
    assert _search_inputs_enabled(widget) == (True, True)
    # The first points for a spectrum without a region lock Search again.
    ctrl.set_points("empty", np.array([0.2]), np.array([4.3]))
    assert widget.current_tab == "search"
    assert _search_inputs_enabled(widget) == (False, False)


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
    ctrl.interactive.begin_cross_selection()
    assert widget.current_tab == "show"
    assert _show_inputs_enabled(widget) == (False, False)
    # The toolbar only moves this viewer's view of the drawing.
    assert named(widget, QToolBar, "fluxdep.show.toolbar").isEnabled()
    ctrl.interactive.cancel_selection()
    assert _show_inputs_enabled(widget) == (True, True)
