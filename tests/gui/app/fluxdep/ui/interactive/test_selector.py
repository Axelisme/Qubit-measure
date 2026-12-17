"""Selector controls/canvas and injected preview delivery through public seams."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from qtpy import QtCore, QtWidgets
from qtpy.QtCore import Qt
from zcu_tools.analysis.fluxdep.cross_selection import CrossSelectionView
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke, BrushTool
from zcu_tools.gui.app.fluxdep.state import SELECTION_VERSION_KEY
from zcu_tools.gui.app.fluxdep.ui.interactive.selector import SelectorWidget
from zcu_tools.gui.expected_error import FailedPreconditionError

from tests.gui._qt_waits import qt_until
from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import picker_button


@dataclass
class PreviewJob:
    compute: Callable[[], CrossSelectionView]
    on_done: Callable[[CrossSelectionView], None]
    on_error: Callable[[Exception], None]


def _preview_job(jobs: list[PreviewJob], number: int = 1) -> PreviewJob:
    qt_until(lambda: len(jobs) >= number, label="Selector preview submitted")
    return jobs[number - 1]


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
    widget.resize(1100, 700)
    widget.show()
    widget.activateWindow()
    qapp.processEvents()
    yield ComponentDriver(widget)
    widget.teardown()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_distance_text_accepts_unbounded_percent_and_rejects_invalid_edits(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    field = "fluxdep.picker.min_distance_percent"
    slider = "fluxdep.picker.min_distance"
    undo = "Undo (Ctrl+Z)"
    assert driver.text_input(object_name=field).text == "0"
    normal_tooltip = driver.observe(object_name=field).tooltip

    for bad_input in ("no", "nan", "-1"):
        driver.enter_text(value=bad_input, object_name=field)
        assert driver.text_input(object_name=field).text == bad_input
        assert "finite nonnegative" in driver.observe(object_name=field).tooltip
        assert not driver.observe(undo).enabled
    driver.screenshot(tmp_path / "01-distance-rejected.png")

    driver.enter_text(value="25", object_name=field, commit=False)
    assert not driver.observe(undo).enabled
    driver.press_key(Qt.Key.Key_Return, object_name=field)
    assert driver.observe(undo).enabled
    assert driver.text_input(object_name=field).text == "25"
    assert driver.observe(object_name=field).tooltip == normal_tooltip
    driver.screenshot(tmp_path / "02-distance-25-percent.png")

    # End does nothing when the handle is already at its right endpoint.
    driver.press_key(Qt.Key.Key_End, object_name=slider)
    assert driver.text_input(object_name=field).text == "25"

    for _ in range(24):
        if driver.text_input(object_name=field).focused:
            break
        driver.press_key(Qt.Key.Key_Tab)
    assert driver.text_input(object_name=field).focused
    driver.enter_text(value="4.12567", object_name=field, commit=False)
    driver.press_key(Qt.Key.Key_Tab)
    assert not driver.text_input(object_name=field).focused
    assert driver.text_input(object_name=field).text == "4.12567"
    assert driver.observe(object_name=field).tooltip == normal_tooltip
    driver.screenshot(tmp_path / "03-distance-committed-on-blur.png")

    driver.click(undo)
    assert driver.text_input(object_name=field).text == "25"
    driver.press_key(Qt.Key.Key_End, object_name=slider)
    assert driver.text_input(object_name=field).text == "25"
    driver.screenshot(tmp_path / "04-distance-undo-restores-endpoint.png")
    driver.click(undo)
    assert driver.text_input(object_name=field).text == "0"
    assert not driver.observe(undo).enabled


def test_filter_title_matches_the_committed_distance_field(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    evidence = Path(os.environ.get("FLUXDEP_REVIEW_EVIDENCE", str(tmp_path)))
    field = "fluxdep.picker.min_distance_percent"
    for percent in ("25", "7"):
        driver.enter_text(value=percent, object_name=field)
        assert driver.text_input(object_name=field).text == percent
        qt_until(
            lambda caption=f"; Min distance {percent} %;": (
                caption in driver.plots().axes[0].title
            ),
            label=f"Filter preview with Min distance {percent} %",
        )
        driver.screenshot(evidence / f"filter-title-{percent}-percent.png")


def test_brush_width_can_exceed_the_old_limit(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    status = "fluxdep.picker.status"
    driver.press_key(Qt.Key.Key_End, object_name="fluxdep.picker.brush_width")
    driver.click_at(*driver.plot_point(0.5, 4.5, object_name="fluxdep.picker.spectrum"))
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 0/4"))
    driver.screenshot(tmp_path / "01-j6-wide-brush.png")


def test_distance_drag_previews_until_release_and_undo_restores_start(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    slider = "fluxdep.picker.min_distance"
    field = "fluxdep.picker.min_distance_percent"
    status = "fluxdep.picker.status"
    undo = "Undo (Ctrl+Z)"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
    assert driver.text_input(object_name=field).text == "0"
    driver.screenshot(tmp_path / "01-distance-before-drag.png")

    bounds = driver.observe(object_name=slider).bounds
    assert bounds is not None
    x, y, width, height = bounds
    start = (x + 7, y + height // 2)
    end = (x + width - 8, start[1])
    with driver.hold_at(*start) as move:
        move((x + width // 2, start[1]))
        assert 0 < float(driver.text_input(object_name=field).text) < 10
        move(end)
        assert driver.text_input(object_name=field).text == "10"
        assert not driver.observe(undo).enabled
        qt_until(
            lambda: driver.observe(object_name=status).text.startswith("Selected 4/4")
        )
        driver.screenshot(tmp_path / "02-distance-held-preview.png")

    assert driver.text_input(object_name=field).text == "10"
    assert driver.observe(undo).enabled
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
    driver.screenshot(tmp_path / "03-distance-released.png")
    driver.click(undo)
    assert driver.text_input(object_name=field).text == "0"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
    driver.screenshot(tmp_path / "04-distance-undone.png")


@pytest.mark.parametrize(
    ("committed", "tick"), [("25", "10"), ("0.00001", "0")], ids=["clamped", "rounded"]
)
def test_distance_drag_back_to_start_commits_only_if_handle_moved(
    shown_selector: ComponentDriver, tmp_path: Path, committed: str, tick: str
) -> None:
    driver = shown_selector
    field = "fluxdep.picker.min_distance_percent"
    bounds = driver.observe(object_name="fluxdep.picker.min_distance").bounds
    assert bounds is not None
    x, y, width, height = bounds
    evidence = Path(os.environ.get("FLUXDEP_REVIEW_EVIDENCE", str(tmp_path)))
    handle = (x + (width - 8 if tick == "10" else 7), y + height // 2)

    driver.enter_text(value=committed, object_name=field)
    driver.click_at(*handle)
    assert driver.text_input(object_name=field).text == committed
    driver.screenshot(evidence / f"distance-{tick}-01-no-move.png")

    with driver.hold_at(*handle) as move:
        move((x + width // 2, handle[1]))
        assert 0 < float(driver.text_input(object_name=field).text) < 10
        move(handle)
        assert driver.text_input(object_name=field).text == tick
        driver.screenshot(evidence / f"distance-{tick}-02-drag-return.png")
    assert driver.text_input(object_name=field).text == tick
    driver.screenshot(evidence / f"distance-{tick}-03-committed.png")

    driver.click("Undo (Ctrl+Z)")
    assert driver.text_input(object_name=field).text == committed


def test_toolbar_erase_restore_and_undo_are_independent_of_brush_mode(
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


def test_filter_history_replays_selected_points(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    evidence = Path(os.environ.get("FLUXDEP_HISTORY_EVIDENCE", str(tmp_path)))
    status = _PICKER + "status"

    def check(step: int, count: int, *, undo: bool, redo: bool) -> None:
        expected = f"Selected {count}/4"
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
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
    point = driver.plot_point(0.4, 4.3, object_name=_SPECTRUM)
    driver.press_key(Qt.Key.Key_E, object_name=_SPECTRUM)
    assert driver.observe("Erase (E)").checked
    with driver.hold_at(*point):
        assert driver.observe(object_name=status).text.startswith("Selected 4/4")
        driver.screenshot(tmp_path / "01-stroke-preview.png")
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 2/4"))
    driver.screenshot(tmp_path / "02-stroke-erased.png")

    driver.press_key(Qt.Key.Key_S, object_name=_SPECTRUM)
    assert driver.observe("Select (S)").checked
    driver.click_at(*driver.plot_point(0.4, 4.3, object_name=_SPECTRUM))
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
    driver.screenshot(tmp_path / "03-stroke-restored.png")


def test_tool_width_drag_previews_and_shortcuts_commit_without_editing_selection(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    slider = _PICKER + "brush_width"
    status = _PICKER + "status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))

    def width() -> float:
        return float(driver.observe(object_name=_PICKER + "brush_radius").text)

    driver.press_key(Qt.Key.Key_Home, object_name=slider)
    assert width() == 0
    bounds = driver.observe(object_name=slider).bounds
    assert bounds is not None
    x, y, span, height = bounds
    mid_y = y + height // 2
    with driver.hold_at(x + 7, mid_y) as drag:
        drag((x + span // 2, mid_y))
        assert width() > 0
        assert "width (radius) 0\n" in driver.plots().axes[0].title
        preview = width()
        driver.screenshot(tmp_path / "01-width-held.png")
    assert width() == preview
    assert "width (radius) 0\n" not in driver.plots().axes[0].title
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
    assert driver.observe(object_name=status).text.startswith("Selected 4/4")
    assert not driver.observe("Undo (Ctrl+Z)").enabled
    driver.screenshot(tmp_path / "03-width-shortcuts.png")


def test_toolbar_navigation_buttons_and_keys_do_not_edit_selection(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    status = _PICKER + "status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))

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
    assert driver.observe(object_name=status).text.startswith("Selected 4/4")
    driver.screenshot(tmp_path / "04-reset.png")


def test_dragged_toolbar_stays_usable_and_retires_with_the_editor(
    shown_selector: ComponentDriver, tmp_path: Path
) -> None:
    driver = shown_selector
    tools = _PICKER + "tools"
    status = _PICKER + "status"
    qt_until(lambda: driver.observe(object_name=status).text.startswith("Selected 4/4"))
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


def test_tool_only_commit_updates_controls_without_resubmitting_downsample(selector):
    widget, context, jobs = selector
    first = _preview_job(jobs)
    first.on_done(first.compute())
    context.plugin.set_tool.execute(context.session, BrushTool(0.03, "erase"))
    view = widget.preview_view()
    assert view is not None and view.state.width == 0.03
    assert control(widget, QtWidgets.QSlider, "Brush width").value() == 30


def test_preview_presents_current_stroke_and_undo_inverse_geometry(selector):
    widget, context, jobs = selector
    vertices = (BrushPoint(0.4, 4.3),)
    context.plugin.stroke.execute(context.session, BrushStroke(vertices, 0.02, "erase"))
    forward = _preview_job(jobs)
    forward.on_done(forward.compute())
    view = widget.preview_view()
    assert view is not None
    assert view.stroke_vertices == vertices and view.stroke_width == 0.02
    np.testing.assert_array_equal(view.removed_points, [[0.5, 4.5], [0.5, 4.5]])
    picker_button(widget, "undo").click()
    backward = _preview_job(jobs, 2)
    backward.on_done(backward.compute())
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
    picker_button(widget, "undo").click()
    backward = _preview_job(jobs)
    backward.on_done(backward.compute())
    inverse = widget.preview_view()
    assert inverse is not None
    assert inverse.stroke_vertices == reverted
    assert inverse.stroke_width == 0.04
    np.testing.assert_array_equal(inverse.removed_points, [[0.5, 4.5], [0.5, 4.5]])
    assert inverse.added_points.shape == (0, 2)


def test_latest_success_discards_old_error_and_old_success(selector):
    widget, context, jobs = selector
    old = _preview_job(jobs)
    context.plugin.erase_all.execute(context.session, None)
    latest = _preview_job(jobs, 2)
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
    context.plugin.erase_all.execute(context.session, None)
    _preview_job(jobs).on_error(RuntimeError("latest failure"))
    assert widget.preview_view() is None
    assert "latest failure" in control(widget, QtWidgets.QLabel, "Status").text()
    assert cross_controller.selected_pointcloud()[0].size == 0
    assert context.session.can_undo()


def test_teardown_rejects_stale_controls_and_late_preview_without_cancelling_owner(
    selector, cross_controller
):
    widget, context, jobs = selector
    job = _preview_job(jobs)
    erase_all = widget.findChild(QtWidgets.QPushButton, "fluxdep.picker.erase_all")
    assert erase_all is not None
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
    erase_all.click()
    assert cross_controller.selected_pointcloud()[0].size == 4
    assert cross_controller.interactive.current_cross_selection() is context
    with pytest.raises(FailedPreconditionError):
        widget.get_result()
