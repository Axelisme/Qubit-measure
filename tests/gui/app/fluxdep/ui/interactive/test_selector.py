"""Selector controls/canvas and injected preview delivery through public seams."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from qtpy import QtCore, QtWidgets
from zcu_tools.analysis.fluxdep.cross_selection import CrossSelectionView
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke, BrushTool
from zcu_tools.gui.app.fluxdep.state import SELECTION_VERSION_KEY
from zcu_tools.gui.app.fluxdep.ui.interactive.selector import SelectorWidget
from zcu_tools.gui.expected_error import FailedPreconditionError

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver


@dataclass
class PreviewJob:
    compute: Callable[[], CrossSelectionView]
    on_done: Callable[[CrossSelectionView], None]
    on_error: Callable[[Exception], None]


def wait_for_debounce():
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(100, loop.quit)
    loop.exec()


def control[Control: QtWidgets.QWidget](
    widget: QtWidgets.QWidget, kind: type[Control], name: str
) -> Control:
    return next(
        item for item in widget.findChildren(kind) if item.accessibleName() == name
    )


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


def test_controls_share_state_tool_undo_and_publish(selector, cross_controller):
    widget, context, _ = selector
    width = control(widget, QtWidgets.QSlider, "Brush width")
    distance = control(widget, QtWidgets.QSlider, "Min distance")
    mode = control(widget, QtWidgets.QComboBox, "Operation")
    width.setValue(20)
    distance.setValue(60)
    mode.setCurrentText("Erase")
    assert (
        context.session.snapshot().width,
        context.session.snapshot().min_distance,
    ) == (0.02, 0.06)
    control(widget, QtWidgets.QPushButton, "Perform on all").click()
    assert not widget.get_result().point_mask.any()
    assert cross_controller.selected_pointcloud()[0].size == 0
    assert cross_controller.interactive.current_cross_selection() is context
    control(widget, QtWidgets.QPushButton, "Undo").click()
    assert widget.get_result().point_mask.all()
    mode.setCurrentText("Select")
    control(widget, QtWidgets.QPushButton, "Clear").click()
    assert not widget.get_result().point_mask.any()


def test_pointer_only_preview_release_once_and_outside_axes(selector):
    widget, context, _ = selector
    context.plugin.set_tool.execute(context.session, BrushTool(0.02, "erase"))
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
    widget.resize(1000, 700)
    widget.show()
    yield ComponentDriver(widget)
    widget.teardown()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_distance_and_width_controls_can_exceed_the_old_limit(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    status = "fluxdep.picker.status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
    driver.press_key(QtCore.Qt.Key.Key_End, object_name="fluxdep.picker.min_distance")
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected "))
    assert driver.observe(object_name=status).text.startswith(
        ("Selected 1/4", "Selected 2/4")
    )
    driver.screenshot(tmp_path / "01-j6-large-distance.png")

    driver.press_key(QtCore.Qt.Key.Key_Home, object_name="fluxdep.picker.min_distance")
    driver.select_combo("Erase", object_name="fluxdep.picker.operation")
    driver.press_key(QtCore.Qt.Key.Key_End, object_name="fluxdep.picker.brush_width")
    driver.click_at(*driver.plot_point(0.5, 4.5, object_name="fluxdep.picker.spectrum"))
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 0/4"))
    driver.screenshot(tmp_path / "02-j6-wide-brush.png")


def test_distance_drag_previews_until_release_and_undo_restores_start(
    shown_selector: ComponentDriver, cross_controller, tmp_path: Path
) -> None:
    driver = shown_selector
    slider = "fluxdep.picker.min_distance"
    status = "fluxdep.picker.status"
    state = cross_controller.state
    context = cross_controller.interactive.current_cross_selection()
    assert context is not None
    state.set_fit_result((5.0, 1.0, 0.5))
    version = state.version.get(SELECTION_VERSION_KEY)
    before = state.selection.min_distance
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
    driver.screenshot(tmp_path / "01-distance-before-drag.png")

    bounds = driver.observe(object_name=slider).bounds
    assert bounds is not None
    x, y, width, height = bounds
    start = (x + 7, y + height // 2)
    end = (x + width - 8, start[1])
    with driver.hold_at(*start) as move:
        move((x + width // 2, start[1]))
        move(end)
        assert state.version.get(SELECTION_VERSION_KEY) == version
        assert not state.fit_stale_reasons
        assert context.session.snapshot().min_distance == before
        qt_until(
            lambda: driver.observe(object_name=status).text.startswith("Selected 1/4")
        )
        driver.screenshot(tmp_path / "02-distance-held-preview.png")

    assert state.version.get(SELECTION_VERSION_KEY) == version + 1
    assert state.fit_stale_reasons
    assert state.selection.min_distance > before
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 1/4"))
    driver.screenshot(tmp_path / "03-distance-released.png")
    driver.click("Undo")
    assert state.selection.min_distance == before
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
    driver.screenshot(tmp_path / "04-distance-undone.png")

    version = state.version.get(SELECTION_VERSION_KEY)
    with driver.hold_at(*start) as move:
        move(end)
        move(start)
    assert state.version.get(SELECTION_VERSION_KEY) == version
    assert not context.session.can_undo()


def test_default_erase_perform_all_undo_and_clear_are_region_actions(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    status = "fluxdep.picker.status"

    def selected(count: int) -> None:
        qt_until(
            lambda: driver.observe(object_name=status).text.startswith(
                f"Selected {count}/4"
            ),
            label=f"Filter shows {count}/4 selected points",
        )

    selected(4)
    assert driver.observe(object_name="fluxdep.picker.operation").text == "Erase"
    driver.screenshot(tmp_path / "01-default-erase.png")

    driver.click("Perform on all")
    selected(0)
    driver.screenshot(tmp_path / "02-erased-all.png")

    driver.click("Undo")
    selected(4)
    driver.screenshot(tmp_path / "03-restored-by-undo.png")

    driver.select_combo("Select", object_name="fluxdep.picker.operation")
    driver.click("Clear")
    selected(0)
    driver.screenshot(tmp_path / "04-clear-in-select-mode.png")

    driver.screenshot(tmp_path / "05-applied.png")


def test_tool_only_commit_updates_controls_without_resubmitting_downsample(selector):
    widget, context, jobs = selector
    wait_for_debounce()
    count = len(jobs)
    context.plugin.set_tool.execute(context.session, BrushTool(0.03, "erase"))
    wait_for_debounce()
    assert len(jobs) == count
    assert control(widget, QtWidgets.QSlider, "Brush width").value() == 30
    assert control(widget, QtWidgets.QComboBox, "Operation").currentText() == "Erase"


def test_preview_presents_current_stroke_and_undo_inverse_geometry(selector):
    widget, context, jobs = selector
    vertices = (BrushPoint(0.4, 4.3),)
    context.plugin.stroke.execute(context.session, BrushStroke(vertices, 0.02, "erase"))
    wait_for_debounce()
    jobs[-1].on_done(jobs[-1].compute())
    view = widget.preview_view()
    assert view is not None
    assert view.stroke_vertices == vertices and view.stroke_width == 0.02
    np.testing.assert_array_equal(view.removed_points, [[0.5, 4.5], [0.5, 4.5]])
    control(widget, QtWidgets.QPushButton, "Undo").click()
    wait_for_debounce()
    jobs[-1].on_done(jobs[-1].compute())
    inverse = widget.preview_view()
    assert inverse is not None
    assert inverse.stroke_vertices == vertices and inverse.stroke_width == 0.02
    np.testing.assert_array_equal(inverse.added_points, [[0.5, 4.5], [0.5, 4.5]])


def test_undo_after_opposite_strokes_uses_reverted_gesture(selector):
    widget, context, jobs = selector
    context.plugin.stroke.execute(
        context.session, BrushStroke((BrushPoint(0.4, 4.3),), 0.02, "erase")
    )
    reverted = (BrushPoint(0.41, 4.3),)
    context.plugin.stroke.execute(
        context.session, BrushStroke(reverted, 0.04, "select")
    )
    assert widget.get_result().point_mask.all()
    control(widget, QtWidgets.QPushButton, "Undo").click()
    wait_for_debounce()
    jobs[-1].on_done(jobs[-1].compute())
    inverse = widget.preview_view()
    assert inverse is not None
    assert inverse.stroke_vertices == reverted
    assert inverse.stroke_width == 0.04
    np.testing.assert_array_equal(inverse.removed_points, [[0.5, 4.5], [0.5, 4.5]])
    assert inverse.added_points.shape == (0, 2)


def test_latest_success_discards_old_error_and_old_success(selector):
    widget, context, jobs = selector
    wait_for_debounce()
    old = jobs[-1]
    context.plugin.clear.execute(context.session, None)
    wait_for_debounce()
    latest = jobs[-1]
    latest.on_done(latest.compute())
    assert widget.preview_view() is not None
    old.on_error(RuntimeError("obsolete error"))
    old.on_done(old.compute())
    view = widget.preview_view()
    assert view is not None and not view.result.point_mask.any()
    status = control(widget, QtWidgets.QLabel, "Status")
    assert "obsolete error" not in status.text()


def test_latest_error_is_visible_and_cannot_block_committed_publication(
    selector, cross_controller
):
    widget, context, jobs = selector
    wait_for_debounce()
    context.plugin.clear.execute(context.session, None)
    wait_for_debounce()
    jobs[-1].on_error(RuntimeError("latest failure"))
    assert widget.preview_view() is None
    assert "latest failure" in control(widget, QtWidgets.QLabel, "Status").text()
    assert cross_controller.selected_pointcloud()[0].size == 0
    assert context.session.can_undo()


def test_teardown_rejects_stale_controls_and_late_preview_without_cancelling_owner(
    selector, cross_controller
):
    widget, context, jobs = selector
    wait_for_debounce()
    job = jobs[-1]
    clear = control(widget, QtWidgets.QPushButton, "Clear")
    widget.resize(1000, 700)
    widget.show()
    driver = ComponentDriver(widget)
    bounds = driver.observe(object_name="fluxdep.picker.min_distance").bounds
    assert bounds is not None
    x, y, width, height = bounds
    version = cross_controller.state.version.get(SELECTION_VERSION_KEY)
    with driver.hold_at(x + 7, y + height // 2) as move:
        move((x + width // 2, y + height // 2))
        widget.teardown()
    assert cross_controller.state.version.get(SELECTION_VERSION_KEY) == version
    job.on_done(job.compute())
    job.on_error(RuntimeError("late failure"))
    assert widget.preview_view() is None
    clear.click()
    assert cross_controller.selected_pointcloud()[0].size == 4
    assert cross_controller.interactive.current_cross_selection() is context
    with pytest.raises(FailedPreconditionError):
        widget.get_result()
