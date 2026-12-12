"""Qt TwoTone controls, drag commits and externally ordered preview delivery."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from qtpy.QtWidgets import QCheckBox, QComboBox, QLabel, QLineEdit
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke, BrushTool
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickView,
    analyze_twotone_pick,
)
from zcu_tools.analysis.fluxdep.twotone_detect import PeakSourceParams, TwoToneInputs
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import SpectrumChangedPayload
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.app.fluxdep.state import spectrum_version_key
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._qt_waits import qt_until
from tests.gui.app.fluxdep._window import (
    column_tops,
    picker_button,
    picker_control,
    unlabelled_inputs,
)


@dataclass
class PreviewRequest:
    """Captured projection and its owner-loop delivery callbacks."""

    compute: Callable[[], TwoTonePickView]
    on_done: Callable[[TwoTonePickView], None]
    on_error: Callable[[Exception], None]


class PreviewQueue:
    """Hold submitted preview work to control public completion order."""

    def __init__(self) -> None:
        self.requests: list[PreviewRequest] = []

    def submit(
        self,
        compute: Callable[[], TwoTonePickView],
        on_done: Callable[[TwoTonePickView], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        self.requests.append(PreviewRequest(compute, on_done, on_error))


def wait_for_requests(queue: PreviewQueue, count: int) -> None:
    # The mounted widget's pending debounce submits to this injected preview queue.
    qt_until(lambda: len(queue.requests) >= count, label="preview submission")


def combo(widget: FindPointsWidget, label: str) -> QComboBox:
    return next(
        item
        for item in widget.findChildren(QComboBox)
        if item.accessibleName() == label
    )


@pytest.fixture
def presented(
    twotone_controller: Controller, qapp
) -> Iterator[tuple[FindPointsWidget, PreviewQueue, Controller]]:
    context = twotone_controller.interactive.begin_twotone_pick("two")
    queue = PreviewQueue()
    widget = FindPointsWidget(context, submit_preview=queue.submit)
    yield widget, queue, twotone_controller
    widget.teardown()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_parameter_action_stays_pending_until_the_worker_delivers(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    before = context.session.snapshot()
    status = widget.findChild(QLabel, "fluxdep.picker.status")
    assert status is not None
    finish = picker_button(widget, "finish")
    assert not finish.isEnabled()
    wait_for_requests(queue, 1)
    original = queue.requests[0]
    original.on_done(original.compute())
    assert finish.isEnabled()

    params = replace(before.params, source1=PeakSourceParams(nfa=2))
    context.plugin.set_settings.execute(context.session, params)

    assert context.session.snapshot().params == params
    assert status.text() == "Calculating…"
    assert not finish.isEnabled()
    wait_for_requests(queue, 2)
    pending = queue.requests[1]
    pending.on_done(pending.compute())
    assert "Points:" in status.text()
    assert "Source 1" in status.text()
    assert "Source 2" in status.text()
    assert finish.isEnabled()


def test_nfa_edit_updates_threshold_and_undo_restores_both(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    nfa = picker_control(widget, "source1_nfa", QLineEdit)
    threshold = picker_control(widget, "source1_threshold", QLineEdit)
    assert not nfa.isEnabled()
    assert not threshold.isEnabled()
    wait_for_requests(queue, 1)
    original = queue.requests[0]
    original.on_done(original.compute())
    assert nfa.isEnabled() and threshold.isEnabled()
    initial_threshold = threshold.text()

    nfa.setText("-1")
    nfa.setModified(True)
    nfa.editingFinished.emit()
    wait_for_requests(queue, 2)
    pending = queue.requests[1]
    assert context.session.snapshot().params.source1.nfa == 1.0
    assert widget.preview_view() is None
    assert not picker_button(widget, "finish").isEnabled()
    pending.on_done(pending.compute())

    # 10 expected false alarms on the fixture's 24 × (401 − 2 × 5) tested cells.
    assert context.session.snapshot().params.source1.nfa == 10.0
    assert float(threshold.text()) == pytest.approx(2.61613767, abs=1e-6)
    picker_button(widget, "undo").click()
    wait_for_requests(queue, 3)
    restored = queue.requests[2]
    restored.on_done(restored.compute())
    assert float(nfa.text()) == 0.0
    assert threshold.text() == initial_threshold


def test_rejected_parameter_keeps_the_previous_undo(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    original = queue.requests[0]
    original.on_done(original.compute())
    picker_button(widget, "clear").click()
    nfa = picker_control(widget, "source1_nfa", QLineEdit)
    status = picker_control(widget, "status", QLabel)
    nfa.setText("-5")
    nfa.setModified(True)
    nfa.editingFinished.emit()
    wait_for_requests(queue, 2)
    pending = queue.requests[1]
    with pytest.raises(ValueError, match="test count") as error:
        pending.compute()
    pending.on_error(error.value)
    wait_for_requests(queue, 3)
    restored = queue.requests[2]
    restored.on_done(restored.compute())

    assert "test count (9384)" in status.text()
    assert float(nfa.text()) == 0.0
    assert not context.session.snapshot().mask.any()
    assert context.session.snapshot().params.source1.nfa == 1.0
    picker_button(widget, "undo").click()
    assert context.session.snapshot().mask.all()


def test_source2_cell_mean_removes_coherent_points(qapp) -> None:
    bins = np.arange(241, dtype=np.float64)
    rng = np.random.default_rng(42)
    signals = rng.normal(size=(32, 241)) + 1j * rng.normal(size=(32, 241))
    signals += 2.1 * (0.8 + 0.6j) * np.exp(-0.5 * ((bins - 120) / 2.0) ** 2)
    plugin = TwoTonePickPlugin(
        TwoToneInputs(
            FluxPickInputs(signals, np.arange(32, dtype=float), 4 + bins / 1000)
        )
    )
    session = plugin.open(ManualOwnerScheduler())
    queue = PreviewQueue()
    widget = FindPointsWidget(
        TwoTonePickContext("coherent", plugin, session, 0.5, 0.0),
        submit_preview=queue.submit,
    )
    try:
        wait_for_requests(queue, 1)
        original = queue.requests[0]
        initial = original.compute()
        original.on_done(initial)
        assert initial.detection.source2.points.trace.size > 0

        field = picker_control(widget, "min_cell_amplitude", QLineEdit)
        field.setText("100")
        field.setModified(True)
        field.editingFinished.emit()
        wait_for_requests(queue, 2)
        pending = queue.requests[1]
        pending.on_done(pending.compute())

        view = widget.preview_view()
        assert view is not None
        assert view.detection.source2.points.trace.size == 0
        assert view.result.dev_values.size < initial.result.dev_values.size
        np.testing.assert_array_equal(
            view.result.freqs, initial.detection.source1.points.freqs
        )
    finally:
        widget.teardown()
        widget.deleteLater()
        session.dispose()
        qapp.processEvents()


def test_recover_from_invalid_session_params_without_projecting_bad_before_image(
    presented,
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    original = queue.requests[0]
    original.on_done(original.compute())
    defaults = context.session.snapshot().params
    invalid = replace(defaults, source1=PeakSourceParams(nfa=1e12))
    context.plugin.set_settings.execute(context.session, invalid)
    wait_for_requests(queue, 2)
    failed = queue.requests[1]
    with pytest.raises(ValueError, match="test count") as error:
        failed.compute()
    failed.on_error(error.value)
    assert not picker_button(widget, "finish").isEnabled()

    context.session.undo()
    wait_for_requests(queue, 3)
    restored = queue.requests[2]
    restored.on_done(restored.compute())
    assert picker_button(widget, "finish").isEnabled()
    assert widget.preview_view() is not None


def test_show_options_do_not_change_state_or_create_history(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    initial = queue.requests[0].compute()
    queue.requests[0].on_done(initial)
    before = context.session.snapshot()

    picker_control(widget, "display_signal", QComboBox).setCurrentText("S")
    axes = widget.figure.axes[0]
    rendered = axes.get_images()[0].get_array()
    assert rendered is not None
    np.testing.assert_allclose(
        np.ma.filled(rendered, np.nan), initial.detection.source2_signal[::-1].T
    )
    assert picker_control(widget, "show_source2", QCheckBox).isChecked()
    for control in widget.findChildren(QCheckBox):
        control.setChecked(not control.isChecked())
    assert not context.session.can_undo()
    actual = context.session.snapshot()
    np.testing.assert_array_equal(actual.mask, before.mask)
    assert actual.params == before.params
    assert actual.width == before.width
    assert actual.mode == before.mode


def test_gray_limits_follow_each_sources_threshold_and_prominence(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    initial = queue.requests[0].compute()
    queue.requests[0].on_done(initial)

    signal = picker_control(widget, "display_signal", QComboBox)
    lower = picker_control(widget, "gray_lower", QLineEdit)
    upper = picker_control(widget, "gray_upper", QLineEdit)
    background = widget.figure.axes[0].get_images()[0]

    def edit(field: QLineEdit, text: str) -> None:
        field.setText(text)
        field.setModified(True)
        field.editingFinished.emit()

    def limits() -> tuple[float, float]:
        return float(lower.text()), float(upper.text())

    z, s = initial.detection.source1, initial.detection.source2
    assert limits() == pytest.approx((z.threshold - z.prominence / 2, z.threshold))
    edit(lower, "0.25")
    edit(upper, "6.5")
    edit(lower, "8")  # Reject inverted bounds.
    assert limits() == (0.25, 6.5)
    assert background.get_clim() == (0.25, 6.5)
    assert not context.session.can_undo()

    signal.setCurrentText("S")
    assert limits() == pytest.approx((s.threshold - s.prominence / 2, s.threshold))
    edit(lower, "0.75")
    signal.setCurrentText("|z|")
    assert limits() == (0.25, 6.5)
    signal.setCurrentText("S")
    assert float(lower.text()) == 0.75
    signal.setCurrentText("|z|")

    def update(params: PeakSourceParams, request_count: int) -> None:
        settings = replace(context.session.snapshot().params, source1=params)
        context.plugin.set_settings.execute(context.session, settings)
        wait_for_requests(queue, request_count)
        request = queue.requests[request_count - 1]
        request.on_done(request.compute())

    update(PeakSourceParams(max_fwhm_mhz=18), 2)
    assert limits() == (0.25, 6.5)
    update(PeakSourceParams(prominence=2.0), 3)
    assert limits() == pytest.approx((z.threshold - 1.0, z.threshold))
    update(PeakSourceParams(nfa=z.tests), 4)
    assert limits() == (0.0, 0.0)
    # Changing the source 1 scan mask changes the source 2 noise estimate
    # and thus its auto prominence, even without a source 2 parameter edit.
    view = widget.preview_view()
    assert view is not None
    new_s = view.detection.source2
    assert new_s.prominence != s.prominence
    signal.setCurrentText("S")
    assert limits() == pytest.approx(
        (new_s.threshold - new_s.prominence / 2, new_s.threshold)
    )


def test_perform_all_mode_and_clear_use_same_actions(presented) -> None:
    widget, _queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    combo(widget, "Operation").setCurrentText("Erase")
    picker_button(widget, "perform_on_all").click()
    assert not context.session.snapshot().mask.any()
    assert widget.get_result()[0].size == 0
    combo(widget, "Operation").setCurrentText("Select")
    picker_button(widget, "perform_on_all").click()
    assert context.session.snapshot().mask.all()
    assert widget.get_result()[0].size > 0
    picker_button(widget, "clear").click()
    assert not context.session.snapshot().mask.any()
    picker_button(widget, "undo").click()
    assert context.session.snapshot().mask.all()


def mouse(widget: FindPointsWidget, name: str, x: float, y: float) -> MouseEvent:
    axis = widget.figure.axes[0]
    px, py = axis.transData.transform((x, y))
    return MouseEvent(
        name, widget.canvas, round(float(px)), round(float(py)), button=MouseButton.LEFT
    )


def test_drag_collects_preview_then_one_release_matches_stroke_action(
    presented,
) -> None:
    widget, _queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    context.plugin.set_tool.execute(context.session, BrushTool(0.03, "erase"))
    widget.canvas.draw()
    before = context.session.snapshot()
    observed: list[bool] = []
    context.session.subscribe(lambda: observed.append(True))
    events = [
        mouse(widget, "button_press_event", -0.8, 4.56),
        mouse(widget, "motion_notify_event", 0.0, 4.8),
        mouse(widget, "button_release_event", 0.8, 5.04),
    ]
    for event in events[:2]:
        widget.canvas.callbacks.process(event.name, event)
    np.testing.assert_array_equal(context.session.snapshot().mask, before.mask)
    assert observed == []
    widget.canvas.callbacks.process(events[2].name, events[2])
    assert observed == [True]
    peer = TwoTonePickPlugin(context.plugin.inputs)
    peer_session = peer.open(ManualOwnerScheduler())
    vertices: list[BrushPoint] = []
    for event in events:
        assert event.xdata is not None and event.ydata is not None
        vertices.append(BrushPoint(event.xdata, event.ydata))
    peer.stroke.execute(peer_session, BrushStroke(tuple(vertices), 0.03, "erase"))
    np.testing.assert_array_equal(
        context.session.snapshot().mask, peer_session.snapshot().mask
    )
    assert not context.session.snapshot().mask.all()
    expected = analyze_twotone_pick(peer.inputs, peer_session.snapshot())
    actual_dev, actual_freq = widget.get_result()
    np.testing.assert_array_equal(actual_dev, expected.dev_values)
    np.testing.assert_array_equal(actual_freq, expected.freqs)
    assert observed == [True]


def test_outside_release_finishes_once_and_tool_is_captured_on_press(presented) -> None:
    widget, _queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    context.plugin.set_tool.execute(context.session, BrushTool(0.02, "erase"))
    widget.canvas.draw()
    # Center on a device row so the captured radius reaches actual mask cells.
    press_x = float(context.plugin.inputs.spectrum.dev_values[12])
    press = mouse(widget, "button_press_event", press_x, 4.8)
    widget.canvas.callbacks.process(press.name, press)
    context.plugin.set_tool.execute(
        context.session, BrushTool(width=0.004, mode="select")
    )
    release = MouseEvent(
        "button_release_event", widget.canvas, -10, -10, button=MouseButton.LEFT
    )
    widget.canvas.callbacks.process(release.name, release)
    state = context.session.snapshot()
    assert state.width == 0.02
    assert state.mode == "erase"
    assert not state.mask.all()
    assert state.last_change is not None
    assert len(state.last_change.vertices) == 1
    context.session.undo()
    assert context.session.snapshot().width == 0.004
    assert context.session.snapshot().mode == "select"


def test_latest_preview_settlement_ignores_stale_success_and_error(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    old = queue.requests[0]
    context.plugin.clear.execute(context.session, None)
    assert widget.preview_view() is None
    wait_for_requests(queue, 2)
    latest = queue.requests[1]
    latest.on_done(latest.compute())
    settled = widget.preview_view()
    assert settled is not None
    assert settled.result.dev_values.size == 0
    old.on_done(old.compute())
    old.on_error(ValueError("obsolete preview failed"))
    after = widget.preview_view()
    assert after is not None
    assert after.result.dev_values.size == 0
    assert not after.state.mask.any()
    detached = widget.preview_view()
    assert detached is not None
    detached.state.mask[:] = True
    assert not context.session.snapshot().mask.any()
    final = widget.preview_view()
    assert final is not None
    assert not final.state.mask.any()


def test_latest_failure_is_not_an_empty_success_and_finish_recomputes(
    presented,
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    request = queue.requests[0]
    request.on_error(ValueError("latest preview failed"))
    assert widget.preview_view() is None
    assert widget.get_result()[0].size > 0
    expected = analyze_twotone_pick(context.plugin.inputs, context.session.snapshot())
    receipt = ctrl.interactive.finish_twotone_pick()
    np.testing.assert_array_equal(receipt.result.dev_values, expected.dev_values)
    request.on_done(request.compute())
    assert widget.preview_view() is None


def test_undo_invalidates_pending_preview_and_closed_widget_cannot_finish(
    presented,
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    context.plugin.clear.execute(context.session, None)
    wait_for_requests(queue, 2)
    stale = queue.requests[1]
    context.session.undo()
    wait_for_requests(queue, 3)
    restored = queue.requests[2]
    restored.on_done(restored.compute())
    stale.on_done(stale.compute())
    view = widget.preview_view()
    assert view is not None
    assert view.state.mask.all()
    assert view.result.dev_values.size > 0
    assert view.mask_added == view.state.mask.size
    assert view.mask_removed == 0
    assert view.added_points.shape[0] == view.result.dev_values.size
    emitted: list[bool] = []
    widget.finished.connect(lambda: emitted.append(True))
    ctrl.interactive.cancel()
    picker_button(widget, "finish").click()
    assert emitted == []
    assert widget.preview_view() is None


def test_teardown_and_remount_preserve_domain_and_discard_late_delivery(
    presented, qapp
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    pending = queue.requests[0]
    context.plugin.clear.execute(context.session, None)
    widget.quiesce()
    widget.teardown()
    pending.on_done(pending.compute())
    pending.on_error(ValueError("late detached error"))
    assert widget.preview_view() is None
    replacement = FindPointsWidget(context, submit_preview=queue.submit)
    try:
        assert replacement.get_result()[0].size == 0
        assert ctrl.interactive.begin_twotone_pick("two") is context
        assert context.session.can_undo()
        picker_button(replacement, "undo").click()
        assert replacement.get_result()[0].size > 0
    finally:
        replacement.teardown()
        replacement.deleteLater()
        qapp.processEvents()


def test_finish_waits_for_latest_preview_and_publishes_committed_selection(
    presented,
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    pending = queue.requests[0]
    stale_preview = pending.compute()
    assert stale_preview.result.dev_values.size > 0
    context.plugin.clear.execute(context.session, None)
    assert widget.preview_view() is None
    version_key = spectrum_version_key("two")
    version_before = ctrl.state.version.get(version_key)
    changes: list[str] = []
    subscription = ctrl.bus.subscribe(
        SpectrumChangedPayload, lambda event: changes.append(event.name)
    )
    try:
        widget.finished.connect(ctrl.interactive.finish_twotone_pick)
        finish = picker_button(widget, "finish")
        assert not finish.isEnabled()
        finish.click()
        assert not ctrl.state.spectrums["two"].points_completed
        wait_for_requests(queue, 2)
        latest = queue.requests[1]
        latest.on_done(latest.compute())
        assert finish.isEnabled()
        finish.click()
        entry = ctrl.state.spectrums["two"]
        assert entry.points_completed
        assert entry.point_count == 0
        assert entry.points["dev_values"].size == 0
        assert entry.points["freqs"].size == 0
        assert entry.points["fluxs"].size == 0
        assert ctrl.state.version.get(version_key) == version_before + 1
        assert changes == ["two"]
        assert ctrl.interactive.current_twotone_pick() is None
        pending.on_done(stale_preview)
        assert widget.preview_view() is None
        assert ctrl.state.version.get(version_key) == version_before + 1
        assert changes == ["two"]
        assert ctrl.state.spectrums["two"].points["dev_values"].size == 0
        with pytest.raises(FailedPreconditionError):
            context.plugin.clear.execute(context.session, None)
    finally:
        subscription.unsubscribe()


def test_control_column_runs_settings_edits_status_then_finish(presented) -> None:
    widget, _queue, _ctrl = presented
    widget.resize(1100, 900)
    widget.show()
    tops = column_tops(
        widget,
        [
            "parameters",
            "brush_width",
            "operation",
            "undo",
            "clear",
            "perform_on_all",
            "status",
            "finish",
        ],
    )
    assert tops == sorted(tops) and len(set(tops)) == len(tops)
    finish = picker_button(widget, "finish")
    bottom = finish.mapTo(widget, finish.rect().bottomLeft()).y()
    assert bottom > 0.9 * widget.height()
    assert widget.canvas.x() < finish.mapTo(widget, finish.rect().topLeft()).x()
    assert unlabelled_inputs(widget) == []
