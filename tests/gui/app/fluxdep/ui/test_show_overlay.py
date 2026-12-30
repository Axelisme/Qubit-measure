import numpy as np
import pytest
from matplotlib.collections import PathCollection, QuadMesh
from qtpy.QtWidgets import QApplication

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import show_canvas
from tests.gui.app.fluxdep.ui._fit_window import (
    SEARCH_STAGE,
    SHOW_STAGE,
    FitWindow,
)

_CANVAS = "fluxdep.show.canvas"
_TRANSITIONS = "fluxdep.show.transitions.transitions"
_REFERENCE = "r_f / sample_f reference lines"
_APPLY = "fluxdep.show.apply"


def _show_first_fit(host: FitWindow) -> None:
    host.start_search()
    host.finish_search()
    host.stage(SHOW_STAGE)
    assert host.driver.plots().axes[0].title == "EJ/EC/EL = (5.00, 1.00, 0.50)"


def _swap_lines(driver: ComponentDriver) -> None:
    driver.select_tab("Spectra")
    assert driver.tabs("Spectra").current == "Spectra"
    half = float(driver.text_input(object_name="fluxdep.picker.half").text)
    integer = float(driver.text_input(object_name="fluxdep.picker.integer").text)
    driver.click("Swap Lines")
    assert float(driver.text_input(object_name="fluxdep.picker.half").text) == integer
    assert float(driver.text_input(object_name="fluxdep.picker.integer").text) == half


def _realign(driver: ComponentDriver) -> None:
    _swap_lines(driver)
    driver.select_tab("Fit")
    assert driver.tabs("Fit").current == "Fit"


def _overlay_data(host: FitWindow) -> tuple[list[list[float]], list[tuple[float, ...]]]:
    # Show's visible marker coordinates and background extents are not in driver snapshots.
    axes = show_canvas(host.view).figure.axes[0]
    pts = [
        xy
        for collection in axes.collections
        if isinstance(collection, PathCollection) and collection.get_visible()
        for xy in np.asarray(collection.get_offsets()).tolist()
    ]
    grids = [
        mesh.get_coordinates()
        for mesh in axes.collections
        if isinstance(mesh, QuadMesh) and mesh.get_visible()
    ]
    return pts, [tuple(np.asarray(grid).ravel()) for grid in grids]


def test_outdated_show_keeps_coordinates_and_background_from_search(
    fit_window: FitWindow,
) -> None:
    host = fit_window
    driver = host.driver
    _show_first_fit(host)
    before = driver.plots().axes[0]
    points, background = _overlay_data(host)
    assert np.array(points) == pytest.approx(
        np.array([[0, 4], [0.5, 4.5], [1, 5], [0.5, 4.5]])
    )
    assert background
    _realign(driver)
    after = driver.plots().axes[0]
    assert after.title == "EJ/EC/EL = (5.00, 1.00, 0.50)\nOutdated: a re-aligned"
    assert (after.xlim, after.ylim) == (before.xlim, before.ylim)
    assert _overlay_data(host) == (points, background)
    host.stage(SEARCH_STAGE)
    assert (
        driver.observe(object_name="fluxdep.fit.freshness").text
        == "Outdated: a re-aligned"
    )


def _set_upper_frequency(driver: ComponentDriver) -> None:
    # Show's unnamed spinboxes are located by their rendered row geometry.
    controls = [
        item for item in driver.visible().widgets if item.kind == "QDoubleSpinBox"
    ]
    assert len(controls) == 4
    bounds = controls[-1].bounds
    assert bounds is not None
    x, y, width, _ = bounds
    driver.click_at(x + width - 8, y + 4)
    assert (
        sum(
            w.text == "5.100" for w in driver.visible().widgets if w.kind == "QLineEdit"
        )
        == 1
    )


def test_show_edits_survive_and_transitions_reset_only_after_changed_search_inputs(
    fit_window: FitWindow,
) -> None:
    host = fit_window
    driver = host.driver
    _show_first_fit(host)
    initial = driver.plots().axes[0]
    assert initial.xlim == pytest.approx((0.0, 1.0))
    assert initial.ylim == pytest.approx((4.0, 5.0))
    _set_upper_frequency(driver)
    assert driver.plots().axes[0].ylim == initial.ylim
    driver.click(_REFERENCE)
    assert not driver.observe(_REFERENCE).checked
    assert driver.plots().axes[0].visible_curves == initial.visible_curves
    driver.enter_text(value="(0,2)", object_name=_TRANSITIONS, commit=False)
    assert driver.text_input(object_name=_TRANSITIONS).text == "(0,2)"
    _realign(driver)
    assert not driver.observe(_REFERENCE).checked
    assert driver.text_input(object_name=_TRANSITIONS).text == "(0,2)"
    assert any(w.text == "5.100" for w in driver.visible().widgets)

    host.stage(SEARCH_STAGE)
    host.start_search()
    host.finish_search()
    host.stage(SHOW_STAGE)
    assert driver.text_input(object_name=_TRANSITIONS).text == "(0,2)"
    assert not driver.observe(_REFERENCE).checked

    # A search with changed inputs brings Show back to the searched transitions.
    host.stage(SEARCH_STAGE)
    driver.choose_option(value="integer", object_name="fluxdep.fit.bounds_preset")
    host.start_search()
    host.finish_search()
    host.stage(SHOW_STAGE)
    assert driver.text_input(object_name=_TRANSITIONS).text == "(0,1)"
    assert not driver.observe(_REFERENCE).checked


def test_apply_draws_limits_and_reference_lines_then_navigation_returns_home(
    fit_window: FitWindow,
) -> None:
    host = fit_window
    driver = host.driver
    _show_first_fit(host)
    initial = driver.plots().axes[0]
    _set_upper_frequency(driver)
    driver.click(_REFERENCE)
    assert not driver.observe(_REFERENCE).checked
    driver.click(object_name=_APPLY)
    applied = driver.plots().axes[0]
    assert applied.ylim == pytest.approx((4.0, 5.1))
    assert applied.visible_curves == initial.visible_curves - 1
    driver.click(object_name="fluxdep.show.auto_limits")
    assert (
        driver.plots().axes[0].ylim == applied.ylim
    )  # Auto limits fills; Apply draws.
    driver.click(object_name=_APPLY)
    base = driver.plots().axes[0]
    assert base.ylim == initial.ylim

    zoom = next(
        w.tooltip
        for w in driver.visible().widgets
        if w.tooltip.startswith("Zoom to rectangle")
    )
    driver.click_tooltip(zoom)
    assert any(w.checked for w in driver.visible().widgets if w.tooltip == zoom)
    start = driver.plot_point(0.25, 4.25, object_name=_CANVAS)
    end = driver.plot_point(0.75, 4.75, object_name=_CANVAS)
    driver.drag_at(start, end)
    zoomed = driver.plots().axes[0]
    assert zoomed.xlim == pytest.approx((0.25, 0.75), abs=0.01)
    assert zoomed.ylim == pytest.approx((4.25, 4.75), abs=0.01)
    driver.click_tooltip("Reset original view")
    home = driver.plots().axes[0]
    assert home.xlim == base.xlim and home.ylim == base.ylim


def test_show_redraws_only_after_hidden_inputs_change(
    qapp: QApplication, fit_window: FitWindow
) -> None:
    host = fit_window
    driver = host.driver
    _show_first_fit(host)
    canvas = show_canvas(host.view)
    events: list[object] = []
    # Public draw events expose actual hidden repaint requests, which the driver cannot see.
    listener = canvas.mpl_connect("draw_event", events.append)
    try:
        qapp.processEvents()  # Flush the initial visible rendering before measuring.
        events.clear()
        original = driver.plots().axes[0]
        host.stage(SEARCH_STAGE)
        assert not driver.observe(object_name=_CANVAS).visible
        host.stage(SHOW_STAGE)
        qapp.processEvents()
        assert events == []
        assert driver.plots().axes[0] == original

        host.stage(SEARCH_STAGE)
        assert not driver.observe(object_name=_CANVAS).visible
        host.start_search()
        host.finish_search(ej=6.0)
        qapp.processEvents()  # draw_idle only queues the repaint it would leak here.
        assert events == []
        host.stage(SHOW_STAGE)
        qt_until(
            lambda: bool(events), label="changed fit drawn when Show becomes visible"
        )
        assert driver.plots().axes[0].title == "EJ/EC/EL = (6.00, 1.00, 0.50)"

        qapp.processEvents()
        events.clear()
        _swap_lines(driver)  # Spectra hides Fit while Show stays its current stage.
        qapp.processEvents()
        assert events == []
        driver.select_tab("Fit")
        qt_until(lambda: bool(events), label="outdated fit drawn when Fit reappears")
        assert "Outdated" in driver.plots().axes[0].title
    finally:
        canvas.mpl_disconnect(listener)


def _assert_labels_fit(host: FitWindow) -> None:
    # Public artist geometry covers title and secondary labels not in driver bounds.
    canvas = show_canvas(host.view)
    canvas.draw()
    renderer = canvas.get_renderer()
    (primary,) = canvas.figure.axes
    assert primary.get_title() and primary.get_xlabel() and primary.get_ylabel()
    assert primary.child_axes and primary.child_axes[0].get_xlabel()
    for owner in (primary, *primary.child_axes):
        for label in (owner.title, owner.xaxis.label, owner.yaxis.label):
            if label.get_visible() and label.get_text():
                box = label.get_window_extent(renderer)
                assert canvas.figure.bbox.contains(box.x0, box.y0), label.get_text()
                assert canvas.figure.bbox.contains(box.x1, box.y1), label.get_text()


def test_show_title_and_all_axis_labels_fit_after_resize(fit_window: FitWindow) -> None:
    host = fit_window
    driver = host.driver
    driver.resize_window(1600, 1000)
    assert driver.window_size().width() == 1600
    _show_first_fit(host)
    _realign(driver)
    assert "Outdated: a re-aligned" in driver.plots().axes[0].title
    _assert_labels_fit(host)
    driver.resize_window(1200, 800)
    assert driver.window_size().width() == 1200
    _assert_labels_fit(host)
