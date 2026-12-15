"""Qt TwoTone controls, drag commits and externally ordered preview delivery."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QCheckBox, QLabel, QLineEdit, QTabWidget
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke, BrushTool
from zcu_tools.analysis.fluxdep.twotone import analyze_twotone_pick
from zcu_tools.analysis.fluxdep.twotone_detect import (
    PeakSourceParams,
    TwoToneDetectorParams,
    TwoToneInputs,
)
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import SpectrumChangedPayload
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.app.fluxdep.state import spectrum_version_key
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.app.fluxdep.ui.interactive._twotone_preview import (
    TwoTonePreviewResults,
)
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._user_input import ComponentDriver
from tests.gui.app.fluxdep._window import picker_button, picker_control
from tests.gui.app.fluxdep.ui.interactive._preview_queue import (
    PreviewQueue,
    wait_for_requests,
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


def select_detection_tab(widget: FindPointsWidget, tab: str) -> None:
    tabs = widget.findChild(QTabWidget, "fluxdep.picker.detection_tabs")
    assert tabs is not None
    tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == tab))


@pytest.mark.parametrize(
    ("tab", "background", "stages"),
    [
        ("Signal", "mag", set()),
        ("Signal", "z", {"signal"}),
        ("Signal", "s", {"signal", "scan"}),
        ("Source 1", None, {"signal", "source1"}),
        ("Source 2", None, {"signal", "scan", "source2"}),
        ("Display", "mag", {"merged"}),
        ("Display", "z", {"merged"}),
        ("Display", "s", {"merged"}),
    ],
)
def test_preview_requests_only_the_stages_needed_by_the_page(
    presented, tab: str, background: str | None, stages: set[str]
) -> None:
    widget, queue, _ = presented
    select_detection_tab(widget, tab)
    if background is not None:
        picker_button(widget, f"{tab.lower()}_background_{background}").click()
    if not stages:
        assert picker_button(widget, "finish").isEnabled()
        assert not queue.requests
        return
    wait_for_requests(queue, 1)
    assert queue.requests[0].compute.stages == stages


@pytest.fixture
def preview_clock(monkeypatch: pytest.MonkeyPatch) -> set[QTimer]:
    pending: set[QTimer] = set()
    start, stop = QTimer.start, QTimer.stop

    def arm(timer: QTimer, milliseconds: int | None = None) -> None:
        if isinstance(timer.parent(), FindPointsWidget):
            assert (timer.interval() if milliseconds is None else milliseconds) == 80
            pending.add(timer)
        elif milliseconds is None:
            start(timer)
        else:
            start(timer, milliseconds)

    def cancel(timer: QTimer) -> None:
        pending.discard(timer)
        stop(timer)

    # The preview submit seam observes jobs, not the timer before dispatch.
    monkeypatch.setattr(QTimer, "start", arm)
    monkeypatch.setattr(QTimer, "stop", cancel)
    return pending


def test_switching_pages_fills_only_missing_stages(
    preview_clock: set[QTimer], presented
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None

    def deliver(stages: set[str]) -> TwoTonePreviewResults:
        assert len(preview_clock) == 1
        count = len(queue.requests)
        preview_clock.pop().timeout.emit()
        assert len(queue.requests) == count + 1
        request = queue.requests[-1]
        assert request.compute.stages == stages
        assert request.compute.params == context.session.snapshot().params
        result = request.compute()
        request.on_done(result)
        return result

    deliver({"merged"})
    select_detection_tab(widget, "Signal")
    picker_button(widget, "signal_background_mag").click()
    params = context.session.snapshot().params
    changed = replace(params, signal=replace(params.signal, sg_window_mhz=35))
    context.plugin.set_settings.execute(context.session, changed)
    assert context.session.snapshot().params == changed
    assert not preview_clock

    picker_button(widget, "signal_background_z").click()
    signal = deliver({"signal"}).signal
    picker_button(widget, "signal_background_s").click()
    scan = deliver({"scan"}).scan
    select_detection_tab(widget, "Source 2")
    source2 = deliver({"source2"}).source2
    assert signal is not None and scan is not None and source2 is not None
    select_detection_tab(widget, "Source 1")
    deliver({"source1"})
    select_detection_tab(widget, "Source 2")
    context.plugin.erase_all.execute(context.session, None)
    context.session.undo()
    assert not preview_clock
    assert picker_button(widget, "finish").isEnabled()
    select_detection_tab(widget, "Display")
    deliver({"merged"})
    assert not preview_clock

    # A merge edit needs fresh page delivery, not new source-2 work.
    context.plugin.set_settings.execute(
        context.session, replace(changed, merge=replace(changed.merge, extent_traces=3))
    )
    select_detection_tab(widget, "Source 2")
    refreshed = deliver({"signal", "scan", "source2"})
    assert refreshed.signal is signal and refreshed.scan is scan
    assert refreshed.source2 is source2
    assert picker_button(widget, "finish").isEnabled()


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
    assert "S1: threshold" in status.text()
    assert "S2: threshold" in status.text()
    assert finish.isEnabled()


def test_window_and_slope_display_rounding_does_not_change_committed_values(
    presented, tmp_path: Path
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    before = context.session.snapshot().params
    params = replace(
        before,
        signal=replace(
            before.signal, sg_window_mhz=24.9999775, median_window_mhz=149.99987
        ),
        source2=replace(before.source2, max_slope_mhz_per_trace=659.99941),
    )
    context.plugin.set_settings.execute(context.session, params)
    widget.resize(1100, 700)
    widget.show()
    wait_for_requests(queue, 1)
    first = queue.requests[0]
    first.on_done(first.compute())
    picker = ComponentDriver(widget)

    picker.select_tab("Signal")
    picker.screenshot(tmp_path / "01-signal-rounded.png")
    for name, text in (("sg_window_mhz", "25"), ("median_window_mhz", "150")):
        field = f"fluxdep.picker.{name}"
        assert picker.text_input(object_name=field).text == text
        picker.press_key(Qt.Key.Key_Return, object_name=field)
    picker.select_tab("Source 2")
    picker.screenshot(tmp_path / "02-slope-rounded.png")
    slope = "fluxdep.picker.max_slope_mhz_per_trace"
    assert picker.text_input(object_name=slope).text == "659.999"
    picker.press_key(Qt.Key.Key_Return, object_name=slope)
    picker.screenshot(tmp_path / "03-untouched-after-enter.png")
    assert context.session.snapshot().params == params
    assert picker.observe("Finish").enabled


@pytest.mark.parametrize("interruption", ["undo", "gray-edit"])
def test_pending_source_reset_does_not_override_newer_intent(
    presented, interruption: str, tmp_path: Path
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    # Start with non-default settings so Reset cannot use the initial merge.
    params = context.session.snapshot().params
    context.plugin.set_settings.execute(
        context.session, replace(params, source1=PeakSourceParams(nfa=2))
    )
    widget.resize(1100, 700)
    widget.show()
    picker = ComponentDriver(widget)
    upper = "fluxdep.picker.gray_upper"

    _settle(queue, 1)
    picker.screenshot(tmp_path / "01-initial.png")
    picker.enter_text(value="9", object_name=upper)
    picker.screenshot(tmp_path / "02-custom-gray.png")
    picker.select_tab("Source 1")
    picker.screenshot(tmp_path / "03-source-before-threshold.png")
    picker.enter_text(value="6", object_name="fluxdep.picker.source1_threshold")
    _settle(queue, 2)
    picker.screenshot(tmp_path / "04-changed-threshold.png")
    picker.click("Reset source 1")
    wait_for_requests(queue, 3)
    picker.screenshot(tmp_path / "05-reset-pending.png")
    assert not picker.observe("Finish").enabled

    expected = "9"
    if interruption == "undo":
        picker.click("Undo (Ctrl+Z)")
        picker.screenshot(tmp_path / "06-undone-before-delivery.png")
        _settle(queue, 3)  # A superseded Reset must not replace the restored stage.
        assert (
            picker.text_input(object_name="fluxdep.picker.source1_threshold").text
            == "6"
        )
    picker.select_tab("Display")
    picker.screenshot(tmp_path / "07-display.png")
    if interruption == "gray-edit":
        expected = "10"
        picker.enter_text(value=expected, object_name=upper)
        picker.screenshot(tmp_path / "08-new-gray-before-delivery.png")
        _settle(queue, 3)  # The source-only delivery was superseded by Display.
    _settle(queue, 4)
    picker.screenshot(tmp_path / "09-settled.png")
    assert picker.observe("Finish").enabled
    assert picker.text_input(object_name=upper).text == expected


def test_nfa_edit_updates_threshold_and_undo_restores_both(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    select_detection_tab(widget, "Source 1")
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
    assert context.session.snapshot().params.source1.nfa == 10.0
    assert pending.compute.stages == {"signal", "source1"}
    assert not picker_button(widget, "finish").isEnabled()
    pending.on_done(pending.compute())

    # 10 expected false alarms on the fixture's 24 × (401 − 2 × 5) tested cells.
    assert float(threshold.text()) == pytest.approx(2.61613767, abs=1e-6)
    picker_button(widget, "undo").click()
    _settle(queue, 3)
    assert queue.requests[2].compute.stages == {"signal", "source1"}
    assert float(nfa.text()) == 0.0
    assert threshold.text() == initial_threshold


def test_rejected_parameter_keeps_the_previous_undo(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    original = queue.requests[0]
    original.on_done(original.compute())
    select_detection_tab(widget, "Source 1")
    picker_button(widget, "erase_all").click()
    nfa = picker_control(widget, "source1_nfa", QLineEdit)
    status = picker_control(widget, "status", QLabel)
    nfa.setText("-5")
    nfa.setModified(True)
    nfa.editingFinished.emit()
    assert "Enter x in [-3.97" in status.text()
    assert picker_button(widget, "finish").isEnabled()
    assert nfa.text() == "-5"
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
        TwoTonePickContext("coherent", plugin, session),
        submit_preview=queue.submit,
    )
    try:
        wait_for_requests(queue, 1)
        original = queue.requests[0]
        initial = original.compute()
        original.on_done(initial)
        assert initial.merged is not None
        assert initial.merged.source2.points.trace.size > 0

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
        assert view.result.dev_values.size < initial.merged.points[0].size
        np.testing.assert_array_equal(
            view.result.freqs, initial.merged.source1.points.freqs
        )
    finally:
        widget.teardown()
        widget.deleteLater()
        session.dispose()
        qapp.processEvents()


def test_rejected_session_params_leave_the_current_preview_usable(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    original = queue.requests[0]
    original.on_done(original.compute())
    defaults = context.session.snapshot().params
    invalid = replace(defaults, source1=PeakSourceParams(nfa=1e12))
    with pytest.raises(InvalidInputError, match="test count"):
        context.plugin.set_settings.execute(context.session, invalid)

    assert picker_button(widget, "finish").isEnabled()
    view = widget.preview_view()
    assert view is not None
    assert view.detection.params == defaults


def test_show_options_do_not_change_state_or_create_history(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    initial = queue.requests[0].compute()
    queue.requests[0].on_done(initial)
    before = context.session.snapshot()

    picker_button(widget, "display_background_s").click()
    axes = picker_control(widget, "spectrum", FigureCanvasQTAgg).figure.axes[0]
    rendered = axes.get_images()[0].get_array()
    assert rendered is not None
    assert initial.merged is not None
    np.testing.assert_allclose(
        np.ma.filled(rendered, np.nan), initial.merged.scan.score[::-1].T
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


def test_gray_limits_survive_each_sources_threshold_and_prominence(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    initial = queue.requests[0].compute()
    queue.requests[0].on_done(initial)

    z_button = picker_button(widget, "display_background_z")
    s_button = picker_button(widget, "display_background_s")
    lower = picker_control(widget, "gray_lower", QLineEdit)
    upper = picker_control(widget, "gray_upper", QLineEdit)
    background = (
        picker_control(widget, "spectrum", FigureCanvasQTAgg)
        .figure.axes[0]
        .get_images()[0]
    )

    def edit(field: QLineEdit, text: str) -> None:
        field.setText(text)
        field.setModified(True)
        field.editingFinished.emit()

    def limits() -> tuple[float, float]:
        return float(lower.text()), float(upper.text())

    assert initial.merged is not None
    z, s = initial.merged.source1, initial.merged.source2
    assert limits() == pytest.approx((z.threshold - z.prominence / 2, z.threshold))
    edit(lower, "0.25")
    edit(upper, "6.5")
    edit(lower, "8")  # Reject inverted bounds.
    assert limits() == (0.25, 6.5)
    assert background.get_clim() == (0.25, 6.5)
    assert not context.session.can_undo()

    s_button.click()
    assert limits() == pytest.approx((s.threshold - s.prominence / 2, s.threshold))
    edit(lower, "0.75")
    z_button.click()
    assert limits() == (0.25, 6.5)
    s_button.click()
    assert float(lower.text()) == 0.75
    z_button.click()

    def update(settings: TwoToneDetectorParams, request_count: int) -> None:
        context.plugin.set_settings.execute(context.session, settings)
        wait_for_requests(queue, request_count)
        request = queue.requests[request_count - 1]
        request.on_done(request.compute())

    settings = context.session.snapshot().params
    update(replace(settings, source1=PeakSourceParams(max_fwhm_mhz=18)), 2)
    assert limits() == (0.25, 6.5)
    update(replace(settings, source1=PeakSourceParams(prominence=2.0)), 3)
    assert limits() == (0.25, 6.5)
    update(replace(settings, source1=PeakSourceParams(nfa=z.tests)), 4)
    assert limits() == (0.25, 6.5)

    s_button.click()
    assert limits() == pytest.approx((0.75, s.threshold))
    settings = context.session.snapshot().params
    for request_count, peaks in enumerate(
        (PeakSourceParams(prominence=0.5), PeakSourceParams(nfa=s.tests)), start=5
    ):
        update(
            replace(settings, source2=replace(settings.source2, peaks=peaks)),
            request_count,
        )
        assert limits() == pytest.approx((0.75, s.threshold))


def mouse(canvas: FigureCanvasQTAgg, name: str, x: float, y: float) -> MouseEvent:
    axis = canvas.figure.axes[0]
    px, py = axis.transData.transform((x, y))
    return MouseEvent(
        name, canvas, round(float(px)), round(float(py)), button=MouseButton.LEFT
    )


_PICKER = "fluxdep.picker."
_SPECTRUM = _PICKER + "spectrum"


@pytest.fixture
def shown_brush(presented) -> tuple[ComponentDriver, PreviewQueue]:
    widget, queue, _ = presented
    widget.resize(1100, 700)
    widget.show()
    driver = ComponentDriver(widget)
    _settle(queue, 1)
    return driver, queue


def _settle(queue: PreviewQueue, count: int) -> None:
    wait_for_requests(queue, count)
    request = queue.requests[count - 1]
    request.on_done(request.compute())


def _markers(picker: ComponentDriver) -> int:
    return picker.plot_marker_count(object_name=_SPECTRUM)


def test_display_undo_restores_histogram_before_pending_merge_returns(
    shown_brush: tuple[ComponentDriver, PreviewQueue], tmp_path: Path
) -> None:
    picker, queue = shown_brush

    def histogram_height() -> float:
        return next(ax.ylim[1] for ax in picker.plots().axes if ax.ylabel == "Cells")

    original_height = histogram_height()
    original_markers = _markers(picker)
    assert original_height > 10 and original_markers > 0
    picker.screenshot(tmp_path / "01-display-original.png")
    picker.select_tab("Signal")
    picker.screenshot(tmp_path / "02-signal-original.png")
    picker.enter_text(value="35", object_name=_PICKER + "sg_window_mhz")
    _settle(queue, 2)
    picker.screenshot(tmp_path / "03-signal-edited.png")
    picker.select_tab("Display")
    wait_for_requests(queue, 3)
    picker.screenshot(tmp_path / "04-merge-outstanding.png")
    assert not picker.observe("Finish").enabled
    assert _markers(picker) == 0

    picker.click("Undo (Ctrl+Z)")
    picker.screenshot(tmp_path / "05-display-after-undo.png")
    assert picker.observe("Finish").enabled
    assert histogram_height() == original_height
    assert _markers(picker) == original_markers


def test_source2_threshold_and_nfa_wait_for_the_new_slope_result(
    shown_brush: tuple[ComponentDriver, PreviewQueue], tmp_path: Path
) -> None:
    picker, queue = shown_brush
    nfa = _PICKER + "source2_nfa"
    threshold = _PICKER + "source2_threshold"
    picker.select_tab("Source 2")
    picker.screenshot(tmp_path / "01-source2-original.png")
    assert picker.observe(object_name=nfa).enabled
    assert picker.observe(object_name=threshold).enabled
    original_nfa = picker.text_input(object_name=nfa).text
    original_threshold = float(picker.text_input(object_name=threshold).text)

    picker.enter_text(value="10", object_name=_PICKER + "max_slope_mhz_per_trace")
    wait_for_requests(queue, 2)
    picker.screenshot(tmp_path / "02-slope-changed-worker-pending.png")
    assert not picker.observe(object_name=nfa).enabled
    assert not picker.observe(object_name=threshold).enabled
    assert not picker.observe("Finish").enabled

    _settle(queue, 2)
    picker.screenshot(tmp_path / "03-source2-with-new-tests.png")
    assert picker.observe(object_name=nfa).enabled
    assert picker.observe(object_name=threshold).enabled
    assert picker.text_input(object_name=nfa).text == original_nfa
    assert float(picker.text_input(object_name=threshold).text) < original_threshold
    assert picker.observe("Finish").enabled


def test_brush_refilters_current_points_without_a_preview_request(
    shown_brush: tuple[ComponentDriver, PreviewQueue], tmp_path: Path
) -> None:
    picker, queue = shown_brush
    start, middle, end = (
        picker.plot_point(x, 4.8 + 0.3 * x, object_name=_SPECTRUM)
        for x in (-0.7, 0.0, 0.7)
    )
    before = _markers(picker)
    status = picker.observe(object_name=_PICKER + "status").text
    picker.screenshot(tmp_path / "01-before.png")
    with picker.hold_at(*start) as move:
        pressed = _markers(picker)
        picker.screenshot(tmp_path / "02-pressed.png")
        move(middle)
        halfway = _markers(picker)
        picker.screenshot(tmp_path / "03-halfway.png")
        move(end)
        brushed = _markers(picker)
        picker.screenshot(tmp_path / "04-brushed.png")
        assert before > pressed > halfway > brushed
        assert picker.observe(object_name=_PICKER + "status").text == status
        assert not picker.observe("Undo (Ctrl+Z)").enabled
        assert picker.observe("Finish").enabled

    picker.screenshot(tmp_path / "05-committed.png")
    assert picker.observe("Finish").enabled
    assert _markers(picker) == brushed
    assert picker.observe(object_name=_PICKER + "status").text != status

    with picker.hold_at(*end, button=Qt.MouseButton.RightButton):
        picker.screenshot(tmp_path / "07-right-held.png")
        assert _markers(picker) == 0
    picker.screenshot(tmp_path / "08-right-released.png")
    assert _markers(picker) == brushed

    picker.press_key(Qt.Key.Key_Z, modifiers=Qt.KeyboardModifier.ControlModifier)
    picker.screenshot(tmp_path / "09-undone.png")
    assert len(queue.requests) == 1
    assert _markers(picker) == before
    assert not picker.observe("Undo (Ctrl+Z)").enabled


def test_stationary_brush_cursor_follows_tool_and_width(
    shown_brush: tuple[ComponentDriver, PreviewQueue], tmp_path: Path
) -> None:
    picker, _ = shown_brush
    point = picker.plot_point(0.0, 5.2, object_name=_SPECTRUM)
    picker.plot_pointer_at(point, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "01-erase.png")

    picker.press_key(Qt.Key.Key_S, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "02-select.png")
    assert picker.observe("Select (S)").checked
    ring = picker.colour_bounds("#1565c0", object_name=_SPECTRUM)
    original_radius = _radius(picker)

    picker.wheel_at(point, steps=2, modifiers=Qt.KeyboardModifier.ControlModifier)
    picker.screenshot(tmp_path / "03-ctrl-wheel.png")
    larger = picker.colour_bounds("#1565c0", object_name=_SPECTRUM)
    assert larger[2] > ring[2]
    assert _radius(picker) > original_radius
    assert larger[0] + larger[2] / 2 == pytest.approx(ring[0] + ring[2] / 2, abs=1)
    assert larger[1] + larger[3] / 2 == pytest.approx(ring[1] + ring[3] / 2, abs=1)

    picker.press_key(Qt.Key.Key_BracketLeft, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "04-left-bracket.png")
    assert picker.colour_bounds("#1565c0", object_name=_SPECTRUM)[2] < larger[2]
    picker.press_key(Qt.Key.Key_BracketRight, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "05-right-bracket.png")
    assert picker.colour_bounds("#1565c0", object_name=_SPECTRUM) == larger

    (slider_x, slider_y, width, height) = _width_bounds(picker)
    picker.click_at(slider_x + width - 8, slider_y + height // 2)
    picker.screenshot(tmp_path / "06-slider.png")
    assert picker.colour_bounds("#1565c0", object_name=_SPECTRUM)[2] > larger[2]

    _expect_no_ring(picker, tmp_path, Qt.Key.Key_Z, "07-zoom.png")
    _expect_no_ring(picker, tmp_path, Qt.Key.Key_P, "08-pan.png")
    picker.press_key(Qt.Key.Key_E, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "09-erase-again.png")
    assert picker.observe("Erase (E)").checked

    picker.press_key(Qt.Key.Key_F1, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "10-keys.png")


def test_signal_cancels_active_stroke_and_rejects_brushing(
    shown_brush: tuple[ComponentDriver, PreviewQueue], tmp_path: Path
) -> None:
    picker, _ = shown_brush
    start = picker.plot_point(-0.7, 4.59, object_name=_SPECTRUM)
    end = picker.plot_point(0.0, 4.8, object_name=_SPECTRUM)
    before = _markers(picker)
    radius = _radius(picker)
    status = picker.observe(object_name=_PICKER + "status").text
    picker.screenshot(tmp_path / "01-before.png")

    with picker.hold_at(*start) as move:
        move(end)
        assert _markers(picker) < before
        picker.screenshot(tmp_path / "02-tentative.png")
        picker.press_key(Qt.Key.Key_1, object_name=_SPECTRUM)
        picker.screenshot(tmp_path / "03-signal-switch.png")
        assert _markers(picker) == 0
        assert not picker.observe("Erase (E)").enabled
        assert not picker.observe("Select (S)").enabled
        assert not picker.observe(object_name=_PICKER + "brush_width").enabled

    picker.drag_at(start, end)
    picker.wheel_at(end, steps=5, modifiers=Qt.KeyboardModifier.ControlModifier)
    picker.press_key(Qt.Key.Key_BracketRight, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "04-signal-drag.png")
    assert _radius(picker) == radius
    assert "Erased cells: 0" in picker.observe(object_name=_PICKER + "status").text
    assert not picker.observe("Undo (Ctrl+Z)").enabled

    picker.press_key(Qt.Key.Key_4, object_name=_SPECTRUM)
    picker.screenshot(tmp_path / "05-display-restored.png")
    assert picker.observe(object_name=_PICKER + "status").text == status
    assert picker.observe("Erase (E)").enabled
    assert picker.observe("Select (S)").enabled
    assert picker.observe(object_name=_PICKER + "brush_width").enabled
    assert _markers(picker) == before


def _radius(picker: ComponentDriver) -> float:
    return float(
        picker.observe(object_name=_PICKER + "brush_radius").text.removesuffix(" MHz")
    )


def _width_bounds(picker: ComponentDriver) -> tuple[int, int, int, int]:
    bounds = picker.observe(object_name=_PICKER + "brush_width").bounds
    assert bounds is not None
    return bounds


def _expect_no_ring(
    picker: ComponentDriver, folder: Path, key: Qt.Key, filename: str
) -> None:
    picker.press_key(key, object_name=_SPECTRUM)
    picker.screenshot(folder / filename)
    with pytest.raises(LookupError, match="No pixels"):
        picker.colour_bounds("#1565c0", object_name=_SPECTRUM)


def test_drag_collects_preview_then_one_release_matches_stroke_action(
    presented,
) -> None:
    widget, _queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    context.plugin.set_tool.execute(context.session, BrushTool(0.03, "erase"))
    canvas = picker_control(widget, "spectrum", FigureCanvasQTAgg)
    canvas.draw()
    before = context.session.snapshot()
    observed: list[bool] = []
    context.session.subscribe(lambda: observed.append(True))
    events = [
        mouse(canvas, "button_press_event", -0.8, 4.56),
        mouse(canvas, "motion_notify_event", 0.0, 4.8),
        mouse(canvas, "button_release_event", 0.8, 5.04),
    ]
    for event in events[:2]:
        canvas.callbacks.process(event.name, event)
    np.testing.assert_array_equal(context.session.snapshot().mask, before.mask)
    assert observed == []
    canvas.callbacks.process(events[2].name, events[2])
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
    canvas = picker_control(widget, "spectrum", FigureCanvasQTAgg)
    canvas.draw()
    # Center on a device row so the captured radius reaches actual mask cells.
    press_x = float(context.plugin.inputs.spectrum.dev_values[12])
    press = mouse(canvas, "button_press_event", press_x, 4.8)
    canvas.callbacks.process(press.name, press)
    context.plugin.set_tool.execute(
        context.session, BrushTool(width=0.004, mode="select")
    )
    release = MouseEvent(
        "button_release_event", canvas, -10, -10, button=MouseButton.LEFT
    )
    canvas.callbacks.process(release.name, release)
    state = context.session.snapshot()
    assert state.width == 0.02
    assert state.mode == "erase"
    assert not state.mask.all()
    context.session.undo()
    assert context.session.snapshot().width == 0.004
    assert context.session.snapshot().mode == "select"


def test_tool_change_does_not_invalidate_inflight_detection(presented) -> None:
    widget, queue, ctrl = presented
    wait_for_requests(queue, 1)
    request = queue.requests[0]
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    context.plugin.set_tool.execute(
        context.session, BrushTool(width=0.04, mode="select")
    )
    request.on_done(request.compute())
    view = widget.preview_view()
    assert view is not None
    assert view.state.width == 0.04
    assert view.state.mode == "select"


def test_latest_preview_settlement_ignores_stale_success_and_error(presented) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    old = queue.requests[0]
    params = replace(
        context.session.snapshot().params, source1=PeakSourceParams(nfa=10)
    )
    context.plugin.set_settings.execute(context.session, params)
    context.plugin.erase_all.execute(context.session, None)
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
    params = replace(
        context.session.snapshot().params, source1=PeakSourceParams(nfa=10)
    )
    context.plugin.set_settings.execute(context.session, params)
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
    emitted: list[bool] = []
    widget.finished.connect(lambda: emitted.append(True))
    ctrl.interactive.begin_line_pick(context.spectrum_name)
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
    context.plugin.erase_all.execute(context.session, None)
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


def test_finish_from_mag_publishes_latest_committed_detection(
    presented,
) -> None:
    widget, queue, ctrl = presented
    context = ctrl.interactive.current_twotone_pick()
    assert context is not None
    wait_for_requests(queue, 1)
    pending = queue.requests[0]
    stale_preview = pending.compute()
    assert stale_preview.merged is not None
    assert stale_preview.merged.points[0].size > 0
    params = replace(
        context.session.snapshot().params, source1=PeakSourceParams(nfa=1e-200)
    )
    context.plugin.set_settings.execute(context.session, params)
    context.plugin.stroke.execute(
        context.session, BrushStroke((BrushPoint(0.0, 4.8),), 0.08, "erase")
    )
    expected = analyze_twotone_pick(
        TwoToneInputs(context.plugin.inputs.spectrum), context.session.snapshot()
    )
    assert not np.array_equal(expected.freqs, stale_preview.merged.points[1])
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
        select_detection_tab(widget, "Signal")
        picker_button(widget, "signal_background_mag").click()
        assert finish.isEnabled()
        assert widget.preview_view() is None
        finish.click()
        entry = ctrl.state.spectrums["two"]
        assert entry.points_completed
        np.testing.assert_array_equal(entry.points["dev_values"], expected.dev_values)
        np.testing.assert_array_equal(entry.points["freqs"], expected.freqs)
        assert ctrl.state.version.get(version_key) == version_before + 1
        assert changes == ["two"]
        assert ctrl.interactive.current_twotone_pick() is None
        pending.on_done(stale_preview)
        assert widget.preview_view() is None
        assert ctrl.state.version.get(version_key) == version_before + 1
        assert changes == ["two"]
        np.testing.assert_array_equal(entry.points["freqs"], expected.freqs)
        with pytest.raises(FailedPreconditionError):
            context.plugin.erase_all.execute(context.session, None)
    finally:
        subscription.unsubscribe()
