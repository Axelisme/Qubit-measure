from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtWidgets import QLabel, QLineEdit, QPushButton, QTabWidget
from zcu_tools.analysis.fluxdep.twotone.detect import TwoToneInputs
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.app.fluxdep.ui.interactive._twotone_preview import (
    TwoTonePreviewCache,
    TwoTonePreviewRequest,
)
from zcu_tools.gui.app.fluxdep.ui.interactive.find_points import FindPointsWidget
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler

from tests.gui._qt_waits import qt_until
from tests.gui.app.fluxdep._window import picker_button, picker_control
from tests.gui.app.fluxdep.ui.interactive._preview_queue import (
    PreviewQueue,
    PreviewRequest,
)


@contextmanager
def _preview(
    qapp, twotone_inputs: TwoToneInputs
) -> Generator[tuple[FindPointsWidget, TwoTonePickContext, PreviewQueue]]:
    plugin = TwoTonePickPlugin(twotone_inputs)
    ctx = TwoTonePickContext("synthetic", plugin, plugin.open(ManualOwnerScheduler()))
    queue = PreviewQueue()
    widget = FindPointsWidget(ctx, submit_preview=queue.submit)
    try:
        yield widget, ctx, queue
    finally:
        widget.teardown()
        widget.close()
        widget.deleteLater()
        ctx.session.dispose()
        qapp.processEvents()


@pytest.fixture
def preview(qapp, twotone_inputs: TwoToneInputs):
    with _preview(qapp, twotone_inputs) as setup:
        yield setup


def _request(queue: PreviewQueue) -> PreviewRequest:
    qt_until(lambda: bool(queue.requests), label="debounced preview submitted")
    return queue.requests.pop(0)


def _complete(job: PreviewRequest) -> None:
    job.on_done(job.compute())


def _status(widget: FindPointsWidget) -> str:
    return picker_control(widget, "status", QLabel).text()


def _tab(widget: FindPointsWidget, index: int) -> None:
    picker_control(widget, "detection_tabs", QTabWidget).setCurrentIndex(index)


@pytest.mark.parametrize(
    ("tab", "background", "stages"),
    [
        (0, "mag", set()),
        (0, "z", {"signal"}),
        (0, "s", {"signal", "scan"}),
        (1, None, {"signal", "source1"}),
        (2, None, {"signal", "scan", "source2"}),
        (3, None, {"merged"}),
    ],
)
def test_preview_requests_only_the_stages_needed_by_the_page(
    qapp,
    twotone_inputs: TwoToneInputs,
    tab: int,
    background: str | None,
    stages: set[str],
):
    # Choose the page before pytest-qt can drain the editor's startup debounce.
    with _preview(qapp, twotone_inputs) as (widget, _, queue):
        _tab(widget, tab)
        if background is not None:
            picker_button(widget, f"signal_background_{background}").click()
        if stages:
            job = _request(queue)
            assert job.compute.stages == stages
            _complete(job)
        else:
            assert not queue.requests
            assert widget.preview_view() is None
        assert _status(widget).startswith("Points:")


def test_pages_fill_only_missing_stages_in_the_existing_preview(
    qapp, twotone_inputs: TwoToneInputs
):
    with _preview(qapp, twotone_inputs) as (widget, _, queue):
        for tab, missing in (
            (0, {"signal"}),
            (2, {"scan", "source2"}),
            (1, {"source1"}),
            (3, {"merged"}),
        ):
            _tab(widget, tab)
            job = _request(queue)
            assert job.compute.stages == missing
            _complete(job)
        _tab(widget, 2)
        assert _status(widget).startswith("Points:")
        assert not queue.requests
        assert widget.preview_view() is not None


@pytest.mark.parametrize("stale_delivery", ["success", "failure"])
def test_superseded_preview_is_ignored_while_the_new_one_is_pending(
    preview, stale_delivery: Literal["success", "failure"]
):
    widget, ctx, queue = preview
    stale = _request(queue)
    params = stale.compute.params
    ctx.plugin.set_settings.execute(
        ctx.session, replace(params, merge=replace(params.merge, min_spacing_mhz=34))
    )
    latest = _request(queue)
    waiting = _status(widget)
    if stale_delivery == "success":
        _complete(stale)
    else:
        stale.on_error(RuntimeError("obsolete error"))
    assert widget.preview_view() is None
    assert _status(widget) == waiting
    _complete(latest)
    view = widget.preview_view()
    assert view is not None and view.state.params == latest.compute.params


@pytest.mark.parametrize("stale_delivery", ["success", "failure"])
def test_superseded_preview_cannot_replace_new_success(
    preview, stale_delivery: Literal["success", "failure"]
):
    widget, ctx, queue = preview
    stale = _request(queue)
    old_params = stale.compute.params
    ctx.plugin.set_settings.execute(
        ctx.session,
        replace(old_params, merge=replace(old_params.merge, min_spacing_mhz=34)),
    )
    latest = _request(queue)
    _complete(latest)
    view = widget.preview_view()
    assert view is not None
    expected_status = _status(widget)
    assert expected_status.startswith("Points:")
    if stale_delivery == "success":
        _complete(stale)
    else:
        stale.on_error(RuntimeError("obsolete error"))
    now = widget.preview_view()
    assert now is not None
    assert now.state.params == latest.compute.params
    np.testing.assert_array_equal(now.result.freqs, view.result.freqs)
    assert _status(widget) == expected_status


def test_failed_preview_reports_error_not_an_empty_success(preview):
    widget, _, queue = preview
    _request(queue).on_error(ValueError("cannot whiten this trace"))
    assert _status(widget) == "cannot whiten this trace"
    assert widget.preview_view() is None


@pytest.mark.parametrize("group", ["signal", "source1", "source2", "merge"])
def test_reset_restores_only_its_group_in_one_undo_step(
    preview, group: Literal["signal", "source1", "source2", "merge"]
):
    widget, ctx, _ = preview
    default = ctx.session.snapshot().params
    changed = replace(
        default,
        signal=replace(default.signal, sg_window_mhz=35),
        source1=replace(default.source1, max_fwhm_mhz=31),
        source2=replace(default.source2, clip=2),
        merge=replace(default.merge, min_spacing_mhz=25),
    )
    ctx.plugin.set_settings.execute(ctx.session, changed)
    tabs = {"signal": 0, "source1": 1, "source2": 2, "merge": 3}
    captions = {
        "signal": "Reset signal processing",
        "source1": "Reset source 1",
        "source2": "Reset source 2",
        "merge": "Reset merge",
    }
    _tab(widget, tabs[group])
    (button,) = [
        b for b in widget.findChildren(QPushButton) if b.text() == captions[group]
    ]
    button.click()
    assert ctx.session.snapshot().params == replace(
        changed, **{group: getattr(default, group)}
    )
    ctx.session.undo()
    assert ctx.session.snapshot().params == changed
    ctx.session.undo()
    assert ctx.session.snapshot().params == default
    assert not ctx.session.can_undo()


def test_newer_detector_edit_cancels_inflight_source_gray_reset(preview):
    widget, ctx, queue = preview
    _complete(_request(queue))
    default = ctx.session.snapshot().params
    changed = replace(default, source1=replace(default.source1, nfa=2))
    ctx.plugin.set_settings.execute(ctx.session, changed)
    _complete(_request(queue))
    upper = picker_control(widget, "gray_upper", QLineEdit)
    upper.setText("12")
    upper.setModified(True)
    upper.editingFinished.emit()
    old_range = widget.view_settings().display.ranges["z"]
    assert old_range[1] == 12
    _tab(widget, 1)
    (reset,) = [
        button
        for button in widget.findChildren(QPushButton)
        if button.text() == "Reset source 1"
    ]
    reset.click()
    deferred = _request(queue)
    assert deferred.compute.params == default
    newer = replace(changed, source1=replace(changed.source1, nfa=3))
    ctx.plugin.set_settings.execute(ctx.session, newer)
    _complete(_request(queue))
    _complete(deferred)
    assert widget.view_settings().display.ranges["z"] == old_range
    assert ctx.session.snapshot().params == newer


def test_preview_request_and_cache_reuse_only_matching_results(
    twotone_inputs: TwoToneInputs,
):
    from zcu_tools.analysis.fluxdep.twotone.detect import TwoToneDetectorParams

    params = TwoToneDetectorParams()
    signal = TwoTonePreviewRequest(twotone_inputs, params, frozenset({"signal"}))()
    source = TwoTonePreviewRequest(twotone_inputs, params, frozenset({"source1"}))()
    assert signal.signal is not None and signal.merged is None and signal.scan is None
    assert (
        source.source1 is not None and source.signal is None and source.source2 is None
    )
    cache = TwoTonePreviewCache()
    cache.accept(params, signal)
    cache.accept(params, source)
    assert cache.current(params).signal is signal.signal
    assert cache.current(params).source1 is source.source1

    changed = replace(params, merge=replace(params.merge, min_spacing_mhz=35))
    assert cache.current(changed).signal is None
    assert cache.current(changed).source1 is None
    assert cache.previous_background() == (signal.signal, None)
    merged = TwoTonePreviewRequest(twotone_inputs, params, frozenset({"merged"}))()
    assert merged.merged is not None
    cache.accept(params, merged)
    cache.accept(changed, signal)
    restored = cache.current(params)
    assert restored.merged is merged.merged
    assert restored.signal is merged.merged.signal
    assert restored.scan is merged.merged.scan
    assert restored.source1 is merged.merged.source1
    assert restored.source2 is merged.merged.source2


def test_brush_release_outside_commits_once_at_the_last_valid_point(preview):
    widget, ctx, queue = preview
    _complete(_request(queue))
    canvas = picker_control(widget, "spectrum", FigureCanvasQTAgg)
    axes = canvas.figure.axes[0]
    canvas.draw()
    before = ctx.session.snapshot().mask.copy()

    def emit(event: str, x: float, ghz: float) -> None:
        px, py = axes.transData.transform((x, ghz))
        canvas.callbacks.process(
            event, MouseEvent(event, canvas, px, py, button=MouseButton.LEFT)
        )

    emit("button_press_event", -0.6, 4.62)
    emit("motion_notify_event", 0.1, 4.83)
    np.testing.assert_array_equal(ctx.session.snapshot().mask, before)
    emit("button_release_event", 8, 8)
    mask = ctx.session.snapshot().mask
    assert not mask[18, 124]
    assert not mask[10, 166]
    assert mask[0, 0] and mask[-1, -1]
    ctx.session.undo()
    np.testing.assert_array_equal(ctx.session.snapshot().mask, before)
    assert not ctx.session.can_undo()
