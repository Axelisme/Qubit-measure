"""Production flux frontend through real Qt widgets and Matplotlib mouse events."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from matplotlib import rc_context
from matplotlib.backend_bases import MouseButton, MouseEvent, TimerBase
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtCore import QPoint, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QCheckBox,
    QLabel,
    QPushButton,
    QStackedWidget,
    QWidget,
)
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.gui.app.measure.flux_pick_frontend import FluxPickFrontend
from zcu_tools.gui.app.measure.flux_pick_plugin import (
    make_flux_pick_plugin,
    render_flux_pick,
)
from zcu_tools.gui.app.measure.ui.figure_tile import FigureTileCanvas
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler
from zcu_tools.plotting.plots import NonPresentingHost, Plots

from tests.gui._user_input import ComponentDriver
from tests.gui._user_input.observing import colour_bounds


class _ManualRedrawTimer(TimerBase):
    _pending = False

    def start(self) -> None:
        self._pending = True

    def stop(self) -> None:
        self._pending = False

    def expire(self) -> None:
        if self._pending:
            assert self.single_shot
            self.stop()
            for callback, args, kwargs in self.callbacks:
                callback(*args, **kwargs)


class _DeferredEnv:
    def __init__(self, *, submission_error: Exception | None = None) -> None:
        self.submission_error = submission_error
        self.pending: list[
            tuple[
                Callable[[], object],
                Callable[[object], None],
                Callable[[Exception], None],
            ]
        ] = []

    def run_background(self, compute, on_done, on_error) -> None:
        if self.submission_error is not None:
            raise self.submission_error
        self.pending.append((compute, on_done, on_error))


def _frontend(
    qapp,
    *,
    env: _DeferredEnv | None = None,
    positions: tuple[float | None, float | None] = (None, None),
):
    devs = np.linspace(-5.0, 5.0, 60)
    freqs = np.linspace(4.0, 5.0, 30)
    signals = np.exp(-(devs[:, None] ** 2)) * np.ones((1, 30))
    inputs = FluxPickInputs(np.asarray(signals, dtype=np.complex128), devs, freqs)
    plots = Plots(NonPresentingHost())
    plugin = make_flux_pick_plugin(
        inputs,
        flux_half=positions[0],
        flux_int=positions[1],
        force_magnitude=True,
        plots=plots,
        result_builder=render_flux_pick,
    )
    session = plugin.open(ManualOwnerScheduler())
    if env is None:
        env = _DeferredEnv()
    plugin.bind_background(env.run_background)
    completed = []
    cancelled = []

    def on_finish():
        completed.append(plugin.finish(session))
        plots.finish()
        session.dispose()
        return True

    def on_cancel():
        cancelled.append(True)
        session.dispose()
        return True

    # Make the rendered colour fiducials survive downsampling to a narrow tile.
    with rc_context({"lines.linewidth": 5}):
        widget = FluxPickFrontend(plugin, session, env, on_finish, on_cancel)
    # Keep pointer coordinates precise when the control panel takes its size hint.
    widget.resize(1100, 700)
    widget.show()
    qapp.processEvents()
    canvas = widget.findChild(FigureCanvasQTAgg)
    assert canvas is not None
    canvas.draw()
    return widget, plugin, session, env, completed, cancelled, canvas


def _button(widget, label):
    return next(b for b in widget.findChildren(QPushButton) if b.text() == label)


def _pointer(
    canvas, name: str, x: float, y: float = 4.5, *, exact=False, button=MouseButton.LEFT
):
    px, py = canvas.figure.axes[0].transData.transform((x, y))
    event = MouseEvent(
        name,
        canvas,
        int(px),
        int(py),
        button=None if name == "motion_notify_event" else button,
    )
    if exact:
        event.xdata = x
    canvas.callbacks.process(name, event)


def _qt_click_near_half_line(canvas: FigureCanvasQTAgg, offset: int = 0) -> None:
    left, _, width, _ = colour_bounds(canvas, "#ff0000")
    # The blue integer line appears only in the spectrum (upper plot).
    _, top, _, height = colour_bounds(canvas, "#0000ff")
    point = canvas.mapToGlobal(
        QPoint(round(left + width / 2) + offset, round(top + height / 2))
    )
    ComponentDriver(canvas.window()).click_at(point.x(), point.y())


def test_click_follow_and_click_place_use_latest_committed_state(qapp):
    widget, plugin, session, _env, _done, _cancel, canvas = _frontend(qapp)
    start = session.snapshot()
    notifications = []
    unsubscribe = session.subscribe(lambda: notifications.append(session.snapshot()))
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "button_release_event", start.flux_half + 0.2)
    assert notifications == []
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.5)
    assert widget.preview_active is True
    assert session.snapshot() == start
    # An external command wins during the unpressed preview and deselects it.
    plugin.execute_command(
        session, "move_line", {"role": "half", "position": start.flux_half + 0.8}
    )
    remote = session.snapshot()
    assert len(notifications) == 1
    assert widget.preview_active is False
    assert np.asarray(canvas.figure.axes[0].lines[0].get_xdata())[0] == pytest.approx(
        remote.flux_half
    )
    # A new selection commits the second click, never a release coordinate.
    _pointer(canvas, "button_press_event", remote.flux_half)
    _pointer(canvas, "button_release_event", remote.flux_half + 0.1)
    _pointer(canvas, "motion_notify_event", remote.flux_half + 0.2)
    assert session.snapshot() == remote
    _pointer(canvas, "button_press_event", remote.flux_half + 0.3)
    assert session.snapshot().flux_half == pytest.approx(
        remote.flux_half + 0.3, abs=0.03
    )
    assert len(notifications) == 2
    _pointer(canvas, "button_release_event", remote.flux_half + 0.5)
    assert len(notifications) == 2
    assert widget.preview_active is False
    unsubscribe()
    widget.teardown()
    widget.close()
    widget.deleteLater()


def test_placement_does_not_repaint_after_a_commit_subscriber_retires_view(qapp):
    widget, _plugin, session, _env, _done, _cancel, canvas = _frontend(qapp)
    x = session.snapshot().flux_half
    loss_axes = widget.figure.axes[1]
    retired_limits: list[tuple[float, float]] = []

    def retire_view() -> None:
        widget.teardown()
        retired_limits.append(loss_axes.get_ylim())

    unsubscribe = session.subscribe(retire_view)
    try:
        _pointer(canvas, "button_press_event", x)
        _pointer(canvas, "button_press_event", x + 0.7, y=4.2)
        assert session.snapshot().flux_half == pytest.approx(x + 0.7, abs=0.03)
        assert [loss_axes.get_ylim()] == retired_limits
    finally:
        unsubscribe()
        session.dispose()
        widget.teardown()
        widget.close()
        widget.deleteLater()


def test_measure_preview_coalesces_loss_and_second_click_uses_final_coordinate(
    qapp, monkeypatch: pytest.MonkeyPatch
):
    redraw_timer = _ManualRedrawTimer()
    # The plot exposes the redraw result, but cannot expire the canvas timer.
    monkeypatch.setattr(
        FigureTileCanvas, "new_timer", lambda _canvas, **_kwargs: redraw_timer
    )
    widget, _plugin, session, _env, _done, _cancel, canvas = _frontend(qapp)
    start = session.snapshot()
    loss_axes = canvas.figure.axes[1]
    original_image = np.asarray(loss_axes.images[0].get_array()).copy()
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "button_release_event", start.flux_half + 0.1)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.2)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.5)
    assert session.snapshot() == start
    assert np.array_equal(np.asarray(loss_axes.images[0].get_array()), original_image)

    redraw_timer.expire()
    assert session.snapshot() == start
    assert widget.preview_active
    assert np.asarray(loss_axes.lines[0].get_xdata(), dtype=float).item(
        0
    ) == pytest.approx(start.flux_half + 0.5, abs=0.03)
    assert not np.array_equal(
        np.asarray(loss_axes.images[0].get_array()), original_image
    )
    assert loss_axes.get_title().startswith("mirror loss: ")
    assert loss_axes.get_title() != "mirror loss: -"
    preview_image = np.asarray(loss_axes.images[0].get_array()).copy()

    _pointer(canvas, "button_press_event", start.flux_half + 0.7)
    final = session.snapshot()
    assert final.flux_half == pytest.approx(start.flux_half + 0.7, abs=0.03)
    _pointer(canvas, "button_release_event", start.flux_half + 0.9)
    assert session.snapshot() == final
    assert np.asarray(loss_axes.lines[0].get_xdata(), dtype=float).item(
        0
    ) == pytest.approx(final.flux_half, abs=0.03)
    assert not np.array_equal(
        np.asarray(loss_axes.images[0].get_array()), preview_image
    )
    widget.teardown()
    widget.close()
    widget.deleteLater()


def test_equal_line_second_click_discards_preview_without_a_commit(qapp):
    widget, _plugin, session, _env, _done, _cancel, canvas = _frontend(qapp)
    start = session.snapshot()
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "button_release_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.3)
    _pointer(canvas, "button_press_event", start.flux_int, exact=True)
    assert session.snapshot() == start
    assert widget.preview_active is False
    assert "separat" in next(
        label.text()
        for label in widget.findChildren(QLabel)
        if "separat" in label.text()
    )
    widget.teardown()
    widget.close()
    widget.deleteLater()


def test_preview_cancels_on_escape_hide_and_finish_uses_committed_values(qapp):
    widget, _plugin, session, _env, completed, _cancel, canvas = _frontend(qapp)
    start = session.snapshot()
    updates: list[object] = []
    session.subscribe(lambda: updates.append(session.snapshot()))
    _qt_click_near_half_line(canvas)
    assert qapp.focusWidget() is canvas
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.5)
    assert widget.preview_active
    # tolerated: PyQt6 stubs add self to the class-level QTest.keyClick API.
    QTest.keyClick(canvas, Qt.Key.Key_Escape)  # pyright: ignore[reportCallIssue]
    qapp.processEvents()
    assert widget.preview_active is False
    assert session.snapshot() == start
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.7)
    assert widget.preview_active is False
    _qt_click_near_half_line(canvas, offset=30)
    assert session.snapshot() == start
    assert updates == []
    _qt_click_near_half_line(canvas)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.4)
    assert widget.preview_active
    widget.hide()
    assert widget.preview_active is False
    assert session.snapshot() == start
    _button(widget, "Done").click()
    assert len(completed) == 1
    assert completed[0].flx_half == start.flux_half
    assert completed[0].flx_int == start.flux_int
    _button(widget, "Done").click()
    assert len(completed) == 1
    widget.close()
    widget.deleteLater()


def test_invalid_second_click_and_tab_hide_discard_preview_without_committing(qapp):
    widget, _plugin, session, _env, _done, _cancel, canvas = _frontend(qapp)
    start = session.snapshot()
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "button_release_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.5)
    _pointer(canvas, "button_press_event", 100.0)
    assert widget.preview_active is False
    assert session.snapshot() == start
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "button_release_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.5)
    widget.hide()
    assert session.snapshot() == start
    widget.teardown()
    widget.close()
    widget.deleteLater()


def test_tab_switch_and_focus_loss_cancel_preview_without_canceling_analysis(qapp):
    widget, _plugin, session, _env, _done, cancelled, canvas = _frontend(qapp)
    stack = QStackedWidget()
    other = QWidget()
    stack.addWidget(widget)
    stack.addWidget(other)
    stack.setCurrentWidget(widget)
    stack.resize(1100, 700)
    stack.show()
    qapp.processEvents()
    canvas.draw()
    start = session.snapshot()

    updates: list[object] = []
    session.subscribe(lambda: updates.append(session.snapshot()))
    _qt_click_near_half_line(canvas)
    assert qapp.focusWidget() is canvas
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.4)
    assert widget.preview_active
    control = _button(widget, "Swap Lines")
    control.setFocus()
    qapp.processEvents()
    assert qapp.focusWidget() is control
    assert not widget.preview_active
    assert session.snapshot() == start
    _qt_click_near_half_line(canvas, offset=30)
    assert session.snapshot() == start
    assert updates == []

    _qt_click_near_half_line(canvas)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.4)
    assert widget.preview_active
    stack.setCurrentWidget(other)
    qapp.processEvents()
    assert not widget.preview_active
    assert session.snapshot() == start
    assert cancelled == []
    assert updates == []
    widget.teardown()
    stack.close()
    stack.deleteLater()


def test_conjugate_swap_and_auto_align_single_flight_with_late_delivery(qapp):
    widget, plugin, session, env, completed, _cancel, canvas = _frontend(qapp)
    start = session.snapshot()
    checkbox = next(
        c for c in widget.findChildren(QCheckBox) if c.text() == "Conjugate Line"
    )
    assert checkbox.isChecked() is False
    checkbox.setChecked(True)
    assert session.snapshot().conjugate is True
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.4)
    assert session.snapshot().flux_int == start.flux_int
    _pointer(canvas, "button_press_event", start.flux_half + 0.4)
    _pointer(canvas, "button_release_event", start.flux_half + 0.6)
    moved = session.snapshot()
    assert moved.flux_int - start.flux_int == pytest.approx(0.4, abs=0.03)
    _button(widget, "Swap Lines").click()
    assert session.snapshot().flux_half == moved.flux_int

    _button(widget, "Auto Align").click()
    _button(widget, "Auto Align").click()
    assert len(env.pending) == 1
    # While calculation is pending, Done still completes with the current state.
    committed = session.snapshot()
    _button(widget, "Done").click()
    assert completed[0].flx_half == committed.flux_half
    compute, on_done, _on_error = env.pending[0]
    on_done(compute())
    assert len(completed) == 1
    assert plugin.plugin_id == "flux_pick"
    widget.close()
    widget.deleteLater()


def test_auto_align_failure_keeps_session_editable_and_cancel_ignores_late_result(qapp):
    widget, plugin, session, env, _done, cancelled, _canvas = _frontend(qapp)
    start = session.snapshot()
    _button(widget, "Auto Align").click()
    compute, on_done, on_error = env.pending[0]
    on_error(RuntimeError("alignment failed"))
    assert session.snapshot() == start
    _button(widget, "Swap Lines").click()
    assert session.snapshot().flux_half == start.flux_int
    _button(widget, "Auto Align").click()
    assert len(env.pending) == 2
    _button(widget, "Cancel").click()
    assert cancelled == [True]
    on_done(compute())
    assert plugin.plugin_id == "flux_pick"
    widget.close()
    widget.deleteLater()


def test_auto_align_replaces_visible_line_values_and_clears_rejection(qapp) -> None:
    widget, _, session, env, _, _, _ = _frontend(qapp, positions=(-0.25, 1.75))
    ui = ComponentDriver(widget)
    half = "measure.flux_pick.half"
    integer = "measure.flux_pick.integer"
    try:
        ui.enter_text(object_name=half, value="bad")
        assert "Enter a number" in ui.observe(object_name=half).tooltip
        ui.click("Auto Align")
        assert not ui.observe("Auto Align").enabled
        compute, on_done, _ = env.pending[0]
        on_done(compute())
        # The synthetic map is symmetric about zero; Auto Align finds the half line there.
        assert float(ui.text_input(object_name=half).text) == pytest.approx(0, abs=0.05)
        # Nothing is mirrored near the integer line, so it stays.
        assert ui.text_input(object_name=integer).text == "1.75"
        assert "Press Enter" in ui.observe(object_name=half).tooltip
        assert ui.observe("Auto Align").enabled
    finally:
        widget.teardown()
        session.dispose()
        widget.close()
        widget.deleteLater()


@pytest.mark.parametrize("error_type", [RuntimeError, LookupError])
def test_auto_align_submission_failure_keeps_editing_and_logs_traceback(
    qapp, caplog, error_type
):
    failure = error_type("pool admission refused")
    widget, _plugin, session, _env, _done, _cancelled, _canvas = _frontend(
        qapp, env=_DeferredEnv(submission_error=failure)
    )
    try:
        start = session.snapshot()
        _button(widget, "Auto Align").click()
        assert any(
            label.text() == str(failure) for label in widget.findChildren(QLabel)
        )
        assert _button(widget, "Auto Align").isEnabled()
        conjugate = widget.findChild(QCheckBox)
        assert conjugate is not None
        conjugate.click()
        assert session.snapshot().conjugate is not start.conjugate
        assert any(
            record.exc_info is not None and record.exc_info[1] is failure
            for record in caplog.records
        )
    finally:
        widget.teardown()
        session.dispose()
        widget.close()
        widget.deleteLater()
        qapp.processEvents()


def test_terminal_buttons_remain_at_bottom_of_side_panel(qapp, tmp_path: Path):
    widget, _plugin, _session, _env, _done, _cancel, _canvas = _frontend(qapp)
    ui = ComponentDriver(widget)
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))
    for width, height in ((1100, 700), (1600, 950)):
        ui.resize_window(width, height)
        ui.screenshot(evidence / f"flux-pick-{width}x{height}.png")
        assert ui.observe("Done").visible
        assert ui.observe("Cancel").visible
    ui.resize_window(1100, 700)
    done = _button(widget, "Done")
    cancel = _button(widget, "Cancel")
    info = next(
        label for label in widget.findChildren(QLabel) if "half flux" in label.text()
    )
    controls = done.parentWidget()
    assert controls is not None
    assert controls is cancel.parentWidget()
    assert done.y() > info.geometry().bottom() + 50
    assert done.y() < cancel.y()
    assert controls.height() - cancel.geometry().bottom() <= 30
    widget.teardown()
    widget.close()
    widget.deleteLater()


def test_right_click_does_not_select_or_place_a_line(qapp):
    widget, _plugin, session, _env, _done, _cancel, canvas = _frontend(qapp)
    start = session.snapshot()
    _pointer(canvas, "button_press_event", start.flux_half, button=MouseButton.RIGHT)
    _pointer(canvas, "button_release_event", start.flux_half, button=MouseButton.RIGHT)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.4)
    assert widget.preview_active is False
    assert session.snapshot() == start
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "button_release_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.3)
    assert widget.preview_active
    _pointer(
        canvas, "button_press_event", start.flux_half + 0.3, button=MouseButton.RIGHT
    )
    assert session.snapshot() == start
    assert widget.preview_active
    _pointer(canvas, "button_press_event", start.flux_half + 0.3)
    assert session.snapshot().flux_half == pytest.approx(
        start.flux_half + 0.3, abs=0.03
    )
    widget.teardown()
    widget.close()
    widget.deleteLater()


@pytest.mark.parametrize("integer", [0.0625, 0.0], ids=["close", "coincident"])
def test_done_checks_distinct_lines_on_visible_frontend(
    qapp, tmp_path: Path, integer: float
) -> None:
    widget, _, _, _, completed, _, _ = _frontend(qapp, positions=(0.0, integer))
    ui = ComponentDriver(widget)
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))
    try:
        ui.screenshot(evidence / f"measure-{integer}-initial.png")
        if integer:
            ui.click("Swap Lines")
            assert ui.observe(
                "half flux: 0.06\ninteger flux: 0.00\nflux period: 0.12"
            ).visible
            ui.screenshot(evidence / "measure-close-swapped.png")
        ui.click("Done")
        ui.screenshot(evidence / f"measure-{integer}-done.png")
        if integer:
            assert not ui.observe("Done").enabled
            assert [(r.flx_half, r.flx_int, r.flx_period) for r in completed] == [
                (0.0625, 0.0, 0.125)
            ]
        else:
            assert ui.observe("Done").enabled
            assert ui.observe("flux lines must remain separated").visible
            assert not completed
    finally:
        widget.teardown()
        widget.close()
        widget.deleteLater()


def test_numeric_move_rejects_bad_input_and_leaves_result_to_done(
    qapp, tmp_path: Path
) -> None:
    widget, _, session, _, completed, cancelled, _ = _frontend(
        qapp, positions=(0.0, 2.0)
    )
    ui = ComponentDriver(widget)
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))
    half = "measure.flux_pick.half"
    integer = "measure.flux_pick.integer"
    status = "measure.flux_pick.status"
    try:
        assert ui.observe("Half:").visible
        assert ui.observe("Integer:").visible
        assert ui.text_input(object_name=half).text == "0"
        assert ui.text_input(object_name=integer).text == "2"
        ui.screenshot(evidence / "measure-values-initial.png")

        for text, reason in [
            ("bad", "Enter a number"),
            ("nan", "must be finite"),
            ("2", "must remain separated"),
        ]:
            ui.enter_text(object_name=half, value=text)
            assert ui.text_input(object_name=half).text == text
            assert ui.text_input(object_name=integer).text == "2"
            assert reason in ui.observe(object_name=half).tooltip
            assert (
                ui.observe(object_name=status).text
                == ui.observe(object_name=half).tooltip
            )
            assert not completed
        ui.screenshot(evidence / "measure-values-rejected.png")

        ui.enter_text(object_name=half, value="1.999")
        assert ui.text_input(object_name=half).text == "1.999"
        assert ui.text_input(object_name=integer).text == "2"
        assert "Press Enter" in ui.observe(object_name=half).tooltip
        assert ui.observe("Done").enabled and ui.observe("Cancel").enabled
        assert not completed
        ui.screenshot(evidence / "measure-values-final.png")

        ui.click("Done")
        assert [(r.flx_half, r.flx_int) for r in completed] == [(1.999, 2.0)]
        assert not cancelled
    finally:
        widget.teardown()
        session.dispose()
        widget.close()
        widget.deleteLater()


def test_pointer_placement_pushes_close_lines_apart(qapp, tmp_path: Path) -> None:
    widget, _, _, _, _, _, canvas = _frontend(qapp, positions=(0.0, 2.0))
    ui = ComponentDriver(widget)
    evidence = Path(os.environ.get("FLUX_PICK_EVIDENCE", str(tmp_path)))

    try:
        ui.screenshot(evidence / "measure-drag-initial.png")
        red_left, _, red_width, _ = colour_bounds(canvas, "#ff0000")
        blue_left, top, blue_width, height = colour_bounds(canvas, "#0000ff")
        red_x = red_left + red_width / 2
        blue_x = blue_left + blue_width / 2
        y = round(top + height / 2)
        start = canvas.mapToGlobal(QPoint(round(red_x), y))
        # Land 0.05 device units left of the blue line (the two start 2 units apart).
        end = canvas.mapToGlobal(QPoint(round(blue_x - (blue_x - red_x) / 40), y))
        ui.click_at(start.x(), start.y())
        ui.screenshot(evidence / "measure-drag-selected.png")
        ui.click_at(end.x(), end.y())
        ui.screenshot(evidence / "measure-drag-pushed.png")
        assert ui.observe(
            "half flux: 1.90\ninteger flux: 2.00\nflux period: 0.20"
        ).visible
    finally:
        widget.teardown()
        widget.close()
        widget.deleteLater()


def test_done_and_cancel_drop_unplaced_preview(qapp):
    widget, _plugin, session, _env, completed, _cancel, canvas = _frontend(qapp)
    start = session.snapshot()
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "button_release_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.4)
    assert widget.preview_active
    _button(widget, "Done").click()
    assert completed[0].flx_half == start.flux_half
    assert widget.preview_active is False
    widget.close()
    widget.deleteLater()

    widget, _plugin, session, _env, _done, cancelled, canvas = _frontend(qapp)
    start = session.snapshot()
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "button_release_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.4)
    assert widget.preview_active
    assert session.snapshot() == start
    updates: list[object] = []
    session.subscribe(lambda: updates.append(session.snapshot()))
    _button(widget, "Cancel").click()
    assert cancelled == [True]
    assert widget.preview_active is False
    assert updates == []
    widget.close()
    widget.deleteLater()


def test_readonly_frontend_keeps_plot_viewing_but_blocks_buttons_and_line_edits(qapp):
    widget, plugin, session, env, done, cancelled, canvas = _frontend(qapp)
    start = session.snapshot()
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.5)
    assert widget.preview_active
    assert hasattr(widget, "set_read_only"), (
        "interactive controls need a readonly presentation gate"
    )
    widget.set_read_only(read_only=True)
    assert not widget.preview_active
    assert canvas.isEnabled()
    assert all(not b.isEnabled() for b in widget.findChildren(QPushButton))
    ui = ComponentDriver(widget)
    half = "measure.flux_pick.half"
    assert not ui.observe(object_name=half).enabled
    ui.enter_text(object_name=half, value="0.25")
    _pointer(canvas, "button_press_event", start.flux_half)
    _pointer(canvas, "motion_notify_event", start.flux_half + 0.5)
    _pointer(canvas, "button_press_event", start.flux_half + 0.5)
    assert session.snapshot() == start
    assert not widget.preview_active
    assert not env.pending and not done and not cancelled
    # External publication does not restore write controls remotely.
    plugin.execute_command(session, "swap_lines", {})
    assert all(not b.isEnabled() for b in widget.findChildren(QPushButton))
    widget.set_read_only(read_only=False)
    assert ui.observe(object_name=half).enabled
    assert _button(widget, "Swap Lines").isEnabled()
    _button(widget, "Swap Lines").click()
    assert session.snapshot().flux_half == pytest.approx(start.flux_half)
    widget.teardown()
    session.dispose()
    widget.close()
    widget.deleteLater()
