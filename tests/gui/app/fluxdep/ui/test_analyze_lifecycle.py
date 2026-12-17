"""Explicit singleton activation and Filter/Search context lifecycle."""

import copy

import numpy as np
from qtpy import QtWidgets
from qtpy.QtCore import QEvent
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.selector import SelectorWidget
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui.app.fluxdep._points import synthetic_pick_state
from tests.gui.app.fluxdep._window import (
    close_discarding_changes,
    fit_panel,
    show_page,
)


def _selectors(panel):
    """Selector views under panel once deferred Qt deletions have run."""
    QtWidgets.QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return panel.findChildren(SelectorWidget)


def test_fit_page_reentry_reactivates_singleton_after_external_change(
    qapp, cross_controller
):
    ctrl = cross_controller
    window = MainWindow(ctrl)
    try:
        show_page(window, "fit")
        panel = fit_panel(window)
        assert panel is not None
        context = ctrl.interactive.current_cross_selection()
        assert context is not None
        context.plugin.erase_all.execute(context.session, ("a", "b"))
        show_page(window, "spectra")
        ctrl.set_points(
            "b", np.array([0.8]), np.array([4.8]), synthetic_pick_state(ctrl.state, "b")
        )
        show_page(window, "fit")
        assert fit_panel(window) is panel
        assert ctrl.interactive.current_cross_selection() is context
        (selector,) = _selectors(panel)
        result = selector.get_result()
        np.testing.assert_array_equal(result.fluxs, [0.0, 0.5, 1.0, 0.8])
        assert not result.point_mask.any()
        assert context.session.can_undo()
    finally:
        close_discarding_changes(window)
        qapp.processEvents()


def add_spectrum_named_selection(ctrl):
    entry = copy.deepcopy(ctrl.state.spectrums["a"])
    entry.name = "selection"
    ctrl.state.put_spectrum(entry)


def test_filter_view_attaches_global_filter_beside_spectrum_named_selection(
    qapp, cross_controller
):
    ctrl = cross_controller
    add_spectrum_named_selection(ctrl)
    draft = ctrl.interactive.begin_line_pick("selection")
    panel = AnalyzePanelWidget(ctrl)
    try:
        panel.activate()
        selector = panel.findChild(SelectorWidget)
        assert selector is not None
        filter_active = ctrl.interactive.inspect_selection()
        assert filter_active is not None and filter_active.kind == "selection"
        panel.show_tab("filter")
        assert panel.findChild(SelectorWidget) is selector
        assert ctrl.interactive.inspect_selection() == filter_active
        named = ctrl.interactive.inspect("selection")
        assert named is not None and named.context is draft
    finally:
        panel.quiesce()
        panel.detach()
        panel.deleteLater()
        qapp.processEvents()


def test_leaving_filter_keeps_global_filter_and_spectrum_named_selection(
    qapp, cross_controller
):
    ctrl = cross_controller
    add_spectrum_named_selection(ctrl)
    draft = ctrl.interactive.begin_line_pick("selection")
    panel = AnalyzePanelWidget(ctrl)
    try:
        joint = ctrl.interactive.begin_cross_selection()
        panel.show_tab("search")
        assert panel.current_tab == "search"
        filter_active = ctrl.interactive.inspect_selection()
        assert filter_active is not None and filter_active.context is joint
        named = ctrl.interactive.inspect("selection")
        assert named is not None and named.context is draft
    finally:
        panel.quiesce()
        panel.detach()
        panel.deleteLater()
        qapp.processEvents()
