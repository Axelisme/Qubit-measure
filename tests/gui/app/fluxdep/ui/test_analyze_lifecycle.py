"""Explicit singleton activation and Filter/Search context lifecycle."""

import copy

import numpy as np
from qtpy import QtWidgets
from qtpy.QtCore import QEvent
from zcu_tools.gui.app.fluxdep.ui.analyze_panel import AnalyzePanelWidget
from zcu_tools.gui.app.fluxdep.ui.interactive.selector import SelectorWidget
from zcu_tools.gui.app.fluxdep.ui.main_window import MainWindow

from tests.gui.app.fluxdep._window import (
    filter_button,
    fit_panel,
    show_page,
)


def _selectors(panel):
    """Selector views under panel once deferred Qt deletions have run."""
    QtWidgets.QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return panel.findChildren(SelectorWidget)


def apply_button(widget):
    return next(
        button
        for button in widget.findChildren(QtWidgets.QPushButton)
        if button.text() == "Apply"
    )


def test_activate_detaches_old_view_reuses_context_and_discard_edit_resets(
    qapp, cross_controller
):
    ctrl = cross_controller
    panel = AnalyzePanelWidget(ctrl)
    try:
        panel.activate()
        # Activation shows the published masks; only Edit opens input.
        assert ctrl.interactive.current_cross_selection() is None
        assert _selectors(panel) == []
        filter_button(panel, "edit").click()
        selector = panel.findChild(SelectorWidget)
        assert selector is not None
        context = ctrl.interactive.current_cross_selection()
        assert context is not None
        context.plugin.clear.execute(context.session, None)
        stale_apply = apply_button(selector)
        panel.activate()
        assert ctrl.interactive.current_cross_selection() is context
        assert selector.preview_view() is None
        stale_apply.click()
        assert ctrl.state.selection_mask() is None
        filter_button(panel, "discard").click()
        assert ctrl.interactive.current_cross_selection() is None
        filter_button(panel, "edit").click()
        fresh = ctrl.interactive.current_cross_selection()
        assert fresh is not None and fresh is not context
        assert fresh.session.snapshot().selected.all()
    finally:
        panel.quiesce()
        panel.detach()
        panel.deleteLater()
        qapp.processEvents()


def test_fit_page_reentry_reactivates_singleton_after_external_change(
    qapp, cross_controller
):
    ctrl = cross_controller
    window = MainWindow(ctrl)
    try:
        show_page(window, "fit")
        panel = fit_panel(window)
        assert panel is not None
        filter_button(panel, "edit").click()
        context = ctrl.interactive.current_cross_selection()
        assert context is not None
        ctrl.set_points("b", np.array([0.8]), np.array([4.8]))
        assert ctrl.interactive.current_cross_selection() is None
        show_page(window, "spectra")
        show_page(window, "fit")
        assert fit_panel(window) is panel
        # Re-entry shows the published masks; Edit captures the new cloud.
        assert ctrl.interactive.current_cross_selection() is None
        filter_button(panel, "edit").click()
        fresh = ctrl.interactive.current_cross_selection()
        assert fresh is not None and fresh is not context
        np.testing.assert_array_equal(fresh.plugin.inputs.fluxs, [0.0, 0.5, 1.0, 0.8])
    finally:
        window.close()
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
        filter_button(panel, "edit").click()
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
