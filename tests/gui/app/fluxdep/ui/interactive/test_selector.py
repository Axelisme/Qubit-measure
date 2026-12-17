"""Selector controls/canvas and injected preview delivery through public seams."""

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from qtpy import QtCore, QtGui
from qtpy.QtCore import Qt
from zcu_tools.gui.app.fluxdep.ui.interactive._filter_background import (
    FilterBackgroundFrame,
)
from zcu_tools.gui.app.fluxdep.ui.interactive.selector import SelectorWidget

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep.ui.interactive._zoom_box import check_zoom_box


@dataclass
class PreviewJob:
    compute: Callable[[], FilterBackgroundFrame]
    on_done: Callable[[FilterBackgroundFrame], None]
    on_error: Callable[[Exception], None]


def _preview_job(jobs: list[PreviewJob], number: int = 1) -> PreviewJob:
    qt_until(lambda: len(jobs) >= number, label="Selector preview submitted")
    return jobs[number - 1]


@pytest.fixture
def selector(qapp, cross_controller):
    context = cross_controller.interactive.begin_cross_selection()
    jobs: list[PreviewJob] = []

    def submit(compute, on_done, on_error):
        jobs.append(PreviewJob(compute, on_done, on_error))

    widget = SelectorWidget(
        context,
        submit_preview=submit,
    )
    yield widget, context, jobs
    widget.teardown()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_preview_releases_once_even_outside_axes(selector):
    widget, context, _ = selector
    widget.canvas.draw()
    axes = widget.figure.axes[0]
    start = axes.transData.transform((0.4, 4.3))
    notifications = []
    context.session.subscribe(lambda: notifications.append(context.session.snapshot()))
    press = MouseEvent(
        "button_press_event", widget.canvas, *start, button=MouseButton.LEFT
    )
    widget.canvas.callbacks.process("button_press_event", press)
    assert widget.get_result().point_mask.all()
    outside = MouseEvent(
        "button_release_event", widget.canvas, -10, -10, button=MouseButton.LEFT
    )
    widget.canvas.callbacks.process("button_release_event", outside)
    assert len(notifications) == 1
    np.testing.assert_array_equal(
        widget.get_result().point_mask, [True, False, True, False]
    )


@pytest.fixture
def shown_selector(qapp, cross_controller):
    context = cross_controller.interactive.begin_cross_selection()
    widget = SelectorWidget(context)
    widget.resize(1100, 700)
    widget.show()
    widget.activateWindow()
    qapp.processEvents()
    yield ComponentDriver(widget)
    widget.teardown()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_brush_and_bulk_edit_only_checked_spectra(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    hidden = "fluxdep.picker.spectrum_row.b"
    visible = "fluxdep.picker.spectrum_row.a"
    driver.click(object_name=hidden)
    driver.click("Erased")
    assert driver.plot_marker_count(object_name=_PICKER + "spectrum") == 3
    driver.screenshot(tmp_path / "01-hidden.png")

    # Both spectra have a point here; the unchecked one must survive the brush.
    pointer = driver.plot_point(0.4, 4.3, object_name=_PICKER + "spectrum")
    driver.click_at(*pointer)
    assert "2 of 3 points kept" in driver.observe(object_name=visible).text
    assert "1 of 1 points kept" in driver.observe(object_name=hidden).text
    driver.screenshot(tmp_path / "02-brushed.png")

    driver.click("Erase all")
    assert "0 of 3 points kept" in driver.observe(object_name=visible).text
    assert "1 of 1 points kept" in driver.observe(object_name=hidden).text
    driver.screenshot(tmp_path / "03-erased.png")
    driver.click("Undo (Ctrl+Z)")
    assert "2 of 3 points kept" in driver.observe(object_name=visible).text
    driver.screenshot(tmp_path / "04-undo.png")

    # Deliberately erase B, then verify that restoring A does not bring B back.
    driver.click(object_name=hidden)
    driver.click("Erase all")
    driver.click(object_name=hidden)
    driver.click("Restore all")
    assert "3 of 3 points kept" in driver.observe(object_name=visible).text
    assert "0 of 1 points kept" in driver.observe(object_name=hidden).text
    driver.screenshot(tmp_path / "05-restored.png")


def test_toolbar_erase_restore_and_undo_are_independent_of_brush_mode(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    status = "fluxdep.picker.status"

    def selected(count: int) -> None:
        qt_until(
            lambda: driver.observe(object_name=status).text.startswith(
                f"Points: {count}/4"
            ),
            label=f"Filter shows {count}/4 selected points",
        )

    selected(4)
    assert driver.observe(object_name="fluxdep.picker.tools").visible
    assert driver.observe("Erase (E)").checked is True
    driver.screenshot(tmp_path / "01-default-erase.png")

    driver.click("Select (S)")
    driver.click("Erase all")
    selected(0)
    driver.screenshot(tmp_path / "02-erased-all-in-select-mode.png")

    driver.click("Undo (Ctrl+Z)")
    selected(4)
    driver.screenshot(tmp_path / "03-restored-by-undo.png")

    driver.click("Erase all")
    selected(0)
    driver.click("Erase (E)")
    driver.click("Restore all")
    selected(4)
    driver.screenshot(tmp_path / "04-restored-all-in-erase-mode.png")
    driver.press_key(
        QtCore.Qt.Key.Key_Z,
        modifiers=QtCore.Qt.KeyboardModifier.ControlModifier,
        object_name="fluxdep.picker.spectrum",
    )
    selected(0)
    driver.screenshot(tmp_path / "05-keyboard-undo.png")


_SPECTRUM = "fluxdep.picker.spectrum"
_PICKER = "fluxdep.picker."


def test_filter_drag_previews_points_without_a_full_frame(selector, qapp, tmp_path):
    widget, _, jobs = selector
    widget.resize(1100, 700)
    widget.show()
    qapp.processEvents()
    job = _preview_job(jobs)
    job.on_done(job.compute())
    qapp.processEvents()
    driver = ComponentDriver(widget)
    start = driver.plot_point(0.2, 4.3, object_name=_SPECTRUM)
    end = driver.plot_point(0.4, 4.3, object_name=_SPECTRUM)
    draws = []
    connection = widget.canvas.mpl_connect("draw_event", draws.append)
    try:
        driver.plot_pointer_at(start, object_name=_SPECTRUM)
        driver.screenshot(tmp_path / "hover.png")
        with driver.hold_at(*start) as move:
            move(end)
            assert driver.plot_marker_count(object_name=_SPECTRUM) == 4
            assert (
                driver.observe(object_name=_PICKER + "status").text
                == "Points: 2/4 kept (checked spectra)"
            )
            assert not driver.observe(object_name=_PICKER + "undo").enabled
            driver.screenshot(tmp_path / "held.png")
            assert not draws
        assert driver.observe(object_name=_PICKER + "undo").enabled
        driver.press_key(Qt.Key.Key_BracketRight, object_name=_SPECTRUM)
        assert driver.observe(object_name=_PICKER + "brush_radius").text == "16 px"
        driver.screenshot(tmp_path / "resized.png")
        assert not draws
    finally:
        widget.canvas.mpl_disconnect(connection)


def test_filter_zoom_box_moves_without_a_full_frame(selector, qapp, tmp_path: Path):
    widget, _, jobs = selector
    widget.resize(1100, 700)
    widget.show()
    job = _preview_job(jobs)
    job.on_done(job.compute())
    qapp.processEvents()
    driver = ComponentDriver(widget)
    draws: list[bool] = []
    connection = widget.canvas.mpl_connect("draw_event", lambda _: draws.append(True))
    try:
        check_zoom_box(driver, draws, "filter", tmp_path)
    finally:
        widget.canvas.mpl_disconnect(connection)


def test_hovering_the_spectrum_list_redraws_only_the_overlays(selector, qapp, tmp_path):
    widget, context, jobs = selector
    widget.resize(1100, 700)
    widget.show()
    qapp.processEvents()
    job = _preview_job(jobs)
    job.on_done(job.compute())
    driver = ComponentDriver(widget)
    hidden = driver.observe(object_name=_PICKER + "spectrum_row.b")
    edits = []
    context.session.subscribe(lambda: edits.append(context.session.snapshot()))
    driver.click(object_name=_PICKER + "spectrum_row.b")
    # Only a real cursor move makes Qt send Leave to the row.
    on_canvas = widget.canvas.mapToGlobal(widget.canvas.rect().center())
    QtGui.QCursor.setPos(on_canvas)
    qapp.processEvents()
    assert driver.plot_marker_count(object_name=_SPECTRUM) == 3
    draws = []
    connection = widget.canvas.mpl_connect("draw_event", draws.append)
    try:
        # The unchecked spectrum's point shows only while the pointer is on its row.
        assert driver.hover(hidden.text) == "b"
        qapp.processEvents()
        assert driver.plot_marker_count(object_name=_SPECTRUM) == 4
        driver.screenshot(tmp_path / "hover-unchecked.png")
        QtGui.QCursor.setPos(on_canvas)
        qapp.processEvents()
        assert driver.plot_marker_count(object_name=_SPECTRUM) == 3
        driver.screenshot(tmp_path / "left.png")
        assert not draws
    finally:
        widget.canvas.mpl_disconnect(connection)
    assert not edits


def test_onetone_background_stays_visible_while_twotone_mode_is_pending(
    selector, cross_controller, qapp, tmp_path: Path
) -> None:
    widget, _, jobs = selector
    entry = cross_controller.state.get_spectrum("a")
    raw = entry.raw.copy()
    raw["signals"] = np.tile([1.0, 0.2, 1.0], (5, 1)).astype(np.complex128)
    # Separate the frequency bands so neither image obscures the other.
    raw["freqs"] = raw["freqs"] + 2.0
    assert entry.points is not None
    points = entry.points.copy()
    points["freqs"] = points["freqs"] + 2.0
    cross_controller.state.remove_spectrum("a")
    cross_controller.state.put_spectrum(
        replace(entry, spec_type="OneTone", raw=raw, points=points, region_mask=None)
    )
    two_tone = cross_controller.state.get_spectrum("b")
    raw = two_tone.raw.copy()
    raw["signals"] = np.array(
        [[1, 3, 1], [1, 2, 1], [3, 1, 1], [1, 2, 1], [1, 1, 3]],
        dtype=np.complex128,
    )
    cross_controller.state.remove_spectrum("b")
    cross_controller.state.put_spectrum(replace(two_tone, raw=raw, region_mask=None))
    widget.refresh_sources()
    widget.resize(1100, 700)
    widget.show()
    qapp.processEvents()
    driver = ComponentDriver(widget)
    evidence = Path(os.environ.get("FLUXDEP_REVIEW_EVIDENCE", str(tmp_path)))

    def gray_limits():
        return driver.plots().axes[0].image_limits

    assert gray_limits() == ()
    driver.screenshot(evidence / "background-01-first-pending.png")
    current = _preview_job(jobs, 2)
    current.on_done(current.compute())
    driver.click(object_name=_PICKER + "spectrum_row.b")
    one_tone = gray_limits()
    assert len(one_tone) == 1
    driver.screenshot(evidence / "background-02-onetone-only.png")
    driver.click(object_name=_PICKER + "spectrum_row.b")
    assert len(gray_limits()) == 2
    driver.screenshot(evidence / "background-03-first-loaded.png")

    driver.click("Mag")
    pending = _preview_job(jobs, 3)
    assert gray_limits() == one_tone
    driver.screenshot(evidence / "background-04-mag-pending.png")
    pending.on_done(pending.compute())
    assert len(gray_limits()) == 2 and one_tone[0] in gray_limits()
    driver.screenshot(evidence / "background-05-mag-loaded.png")

    cross_controller.remove_spectrum("a")
    widget.refresh_sources()
    assert gray_limits() == ()
    driver.screenshot(evidence / "background-06-source-removed.png")


def test_background_delivery_after_leaving_the_mode_does_not_replace_it(selector, qapp):
    widget, _, jobs = selector
    widget.resize(1100, 700)
    widget.show()
    qapp.processEvents()
    driver = ComponentDriver(widget)
    old = _preview_job(jobs)
    driver.click("Mag")
    current = _preview_job(jobs, 2)
    current.on_done(current.compute())
    old.on_error(ValueError("late |z| failure"))
    assert driver.observe("Mag").checked
    assert (
        driver.observe(object_name=_PICKER + "status").text
        == "Points: 4/4 kept (checked spectra)"
    )


def test_filter_history_replays_selected_points(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    evidence = Path(os.environ.get("FLUXDEP_HISTORY_EVIDENCE", str(tmp_path)))
    status = _PICKER + "status"

    def check(step: int, count: int, *, undo: bool, redo: bool) -> None:
        expected = f"Points: {count}/4"
        qt_until(
            lambda: driver.observe(object_name=status).text.startswith(expected),
            label=expected,
        )
        assert driver.observe(object_name=_PICKER + "undo").enabled == undo
        assert driver.observe(object_name=_PICKER + "redo").enabled == redo
        driver.screenshot(evidence / f"filter-{step:02}.png")

    check(1, 4, undo=False, redo=False)
    driver.click("Erase all")
    check(2, 0, undo=True, redo=False)
    driver.click("Restore all")
    check(3, 4, undo=True, redo=False)

    control = QtCore.Qt.KeyboardModifier.ControlModifier
    driver.press_key(QtCore.Qt.Key.Key_Z, modifiers=control, object_name=_SPECTRUM)
    check(4, 0, undo=True, redo=True)
    driver.click(object_name=_PICKER + "undo")
    check(5, 4, undo=False, redo=True)
    driver.press_key(
        QtCore.Qt.Key.Key_Z,
        modifiers=control | QtCore.Qt.KeyboardModifier.ShiftModifier,
        object_name=_SPECTRUM,
    )
    check(6, 0, undo=True, redo=True)
    driver.click(object_name=_PICKER + "redo")
    check(7, 4, undo=True, redo=False)
    driver.press_key(QtCore.Qt.Key.Key_F1, object_name=_SPECTRUM)
    hints = driver.observe(object_name=_PICKER + "key_hints")
    assert hints.visible and "Ctrl+Z" in hints.text and "Ctrl+Shift+Z" in hints.text
    driver.screenshot(evidence / "filter-08-keys.png")


def test_brush_shortcuts_apply_in_flux_and_ghz(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    status = _PICKER + "status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Points: 4/4"))
    point = driver.plot_point(0.4, 4.3, object_name=_SPECTRUM)
    driver.press_key(Qt.Key.Key_E, object_name=_SPECTRUM)
    assert driver.observe("Erase (E)").checked
    with driver.hold_at(*point):
        assert driver.observe(object_name=status).text.startswith("Points: 2/4")
        driver.screenshot(tmp_path / "01-stroke-preview.png")
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Points: 2/4"))
    driver.screenshot(tmp_path / "02-stroke-erased.png")

    driver.press_key(Qt.Key.Key_S, object_name=_SPECTRUM)
    assert driver.observe("Select (S)").checked
    driver.click_at(*driver.plot_point(0.4, 4.3, object_name=_SPECTRUM))
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Points: 4/4"))
    driver.screenshot(tmp_path / "03-stroke-restored.png")


def test_tool_width_drag_previews_and_shortcuts_commit_without_editing_selection(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    slider = _PICKER + "brush_width"
    status = _PICKER + "status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Points: 4/4"))

    def width() -> int:
        return int(driver.observe(object_name=_PICKER + "brush_radius").text.split()[0])

    driver.press_key(Qt.Key.Key_Home, object_name=slider)
    assert width() == 2
    bounds = driver.observe(object_name=slider).bounds
    assert bounds is not None
    x, y, span, height = bounds
    mid_y = y + height // 2
    with driver.hold_at(x + 7, mid_y) as drag:
        drag((x + span // 2, mid_y))
        assert width() > 2
        preview = width()
        driver.screenshot(tmp_path / "01-width-held.png")
    assert width() == preview
    driver.screenshot(tmp_path / "02-width-committed.png")

    driver.press_key(Qt.Key.Key_BracketLeft, object_name=_SPECTRUM)
    assert width() < preview
    driver.press_key(Qt.Key.Key_BracketRight, object_name=_SPECTRUM)
    assert width() == preview
    view = driver.plots().axes[0].xlim
    driver.wheel_at(
        driver.plot_point(0.5, 4.5, object_name=_SPECTRUM),
        steps=2,
        modifiers=Qt.KeyboardModifier.ControlModifier,
    )
    assert width() > preview
    assert driver.plots().axes[0].xlim == view
    assert driver.observe(object_name=status).text.startswith("Points: 4/4")
    assert not driver.observe("Undo (Ctrl+Z)").enabled
    driver.screenshot(tmp_path / "03-width-shortcuts.png")


def test_toolbar_navigation_buttons_and_keys_do_not_edit_selection(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    status = _PICKER + "status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Points: 4/4"))

    def limits() -> tuple[tuple[float, float], tuple[float, float]]:
        axes = driver.plots().axes[0]
        return axes.xlim, axes.ylim

    def drag_cloud(
        *,
        margin: float = 0.32,
        button: Qt.MouseButton = Qt.MouseButton.LeftButton,
        modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    ) -> None:
        start = driver.plot_point(margin, 4 + margin, object_name=_SPECTRUM)
        end = driver.plot_point(1 - margin, 5 - margin, object_name=_SPECTRUM)
        driver.drag_at(start, end, button=button, modifiers=modifiers)

    whole = limits()
    driver.click("Zoom (Z)")
    assert driver.observe("Zoom (Z)").checked
    drag_cloud()
    zoom = limits()
    assert zoom[0] == pytest.approx((0.32, 0.68), abs=0.02)
    assert zoom[1] == pytest.approx((4.32, 4.68), abs=0.02)
    driver.screenshot(tmp_path / "01-zoom.png")

    driver.click("Pan (P)")
    assert driver.observe("Pan (P)").checked
    drag_cloud(margin=0.4)
    panned = limits()
    assert panned[0][0] < zoom[0][0]
    assert panned[0][1] - panned[0][0] == pytest.approx(zoom[0][1] - zoom[0][0])
    driver.screenshot(tmp_path / "02-pan.png")

    driver.click("Reset view (Home)")
    assert limits() == whole
    driver.press_key(Qt.Key.Key_Z, object_name=_SPECTRUM)
    assert driver.observe("Zoom (Z)").checked
    driver.press_key(Qt.Key.Key_P, object_name=_SPECTRUM)
    assert driver.observe("Pan (P)").checked

    drag_cloud(
        button=Qt.MouseButton.MiddleButton,
        modifiers=Qt.KeyboardModifier.ControlModifier,
    )
    assert limits()[0] == pytest.approx(zoom[0], abs=0.01)
    drag_cloud(margin=0.4, button=Qt.MouseButton.MiddleButton)
    assert limits()[0] == pytest.approx(panned[0], abs=0.01)
    driver.press_key(Qt.Key.Key_Home, object_name=_SPECTRUM)
    assert limits() == whole
    driver.wheel_at(driver.plot_point(0.5, 4.5, object_name=_SPECTRUM), steps=1)
    assert limits() != whole
    driver.press_key(Qt.Key.Key_Home, object_name=_SPECTRUM)
    assert limits() == whole

    driver.click("Keys (F1)")
    hints = driver.observe(object_name=_PICKER + "key_hints")
    assert hints.visible and "Undo a selection or parameter edit" in hints.text
    driver.screenshot(tmp_path / "03-keys.png")
    driver.press_key(Qt.Key.Key_F1, object_name=_SPECTRUM)
    assert not driver.observe(object_name=_PICKER + "key_hints").visible
    assert not driver.observe("Undo (Ctrl+Z)").enabled
    assert driver.observe(object_name=status).text.startswith("Points: 4/4")
    driver.screenshot(tmp_path / "04-reset.png")


def test_dragged_toolbar_stays_usable_and_retires_with_the_editor(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    tools = _PICKER + "tools"
    status = _PICKER + "status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Points: 4/4"))
    top = driver.observe(object_name=tools).bounds
    canvas = driver.observe(object_name=_SPECTRUM).bounds
    assert top is not None and canvas is not None
    x, y, _, height = top
    _, canvas_top, _, canvas_height = canvas
    driver.screenshot(tmp_path / "01-toolbar-top.png")
    with driver.hold_at(x + 7, y + height // 2) as move:
        move((x + 33, y + height // 2))
        move((x + 33, canvas_top + canvas_height - 2))
    bottom = driver.observe(object_name=tools).bounds
    assert bottom is not None
    assert bottom[1] > canvas_top + canvas_height // 2
    driver.click("Select (S)")
    assert driver.observe("Select (S)").checked
    driver.screenshot(tmp_path / "02-toolbar-after-drag.png")
