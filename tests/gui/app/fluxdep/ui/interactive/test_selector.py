from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtWidgets import QLabel
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.interactive import CrossSelectionContext
from zcu_tools.gui.app.fluxdep.ui.filter_stage import FilterStage
from zcu_tools.gui.app.fluxdep.ui.interactive._filter_background import (
    FilterBackgroundFrame,
)
from zcu_tools.gui.app.fluxdep.ui.interactive.selector import SelectorWidget

from tests.gui.app.fluxdep._window import picker_button, picker_control


@dataclass
class PreviewJob:
    compute: Callable[[], FilterBackgroundFrame]
    on_done: Callable[[FilterBackgroundFrame], None]
    on_error: Callable[[Exception], None]


@pytest.fixture
def selector(
    qapp, cross_controller: Controller
) -> Iterator[tuple[SelectorWidget, CrossSelectionContext, list[PreviewJob]]]:
    ctx = cross_controller.interactive.begin_cross_selection()
    jobs: list[PreviewJob] = []

    def submit(
        compute: Callable[[], FilterBackgroundFrame],
        on_done: Callable[[FilterBackgroundFrame], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        jobs.append(PreviewJob(compute, on_done, on_error))

    widget = SelectorWidget(ctx, submit_preview=submit)
    try:
        yield widget, ctx, jobs
    finally:
        widget.teardown()
        widget.close()
        widget.deleteLater()
        qapp.processEvents()


def _limits(widget: SelectorWidget) -> tuple[tuple[float | None, float | None], ...]:
    return tuple(
        image.get_clim()
        for image in widget.figure.axes[0].get_images()
        if image.get_visible()
    )


@pytest.mark.parametrize("late", ["success", "failure"])
def test_pending_background_does_not_block_edits_or_replace_current_mode(
    selector, late: Literal["success", "failure"]
):
    widget, ctx, jobs = selector
    (old,) = jobs
    assert _limits(widget) == ()
    picker_button(widget, "erase_all").click()
    np.testing.assert_array_equal(widget.get_result().point_mask, [False] * 4)
    assert ctx.session.can_undo()
    picker_button(widget, "filter_background_mag").click()
    current = jobs[1]
    current.on_done(replace(current.compute(), limits=(0.15, 0.85)))
    assert _limits(widget) == ((0.15, 0.85),) * 2
    if late == "success":
        old.on_done(replace(old.compute(), limits=(1, 4)))
    else:
        old.on_error(RuntimeError("obsolete background failure"))
    assert _limits(widget) == ((0.15, 0.85),) * 2
    assert picker_button(widget, "filter_background_mag").isChecked()
    status = picker_control(widget, "status", QLabel).text()
    assert status == "Points: 0/4 kept (checked spectra)"
    ctx.session.undo()
    np.testing.assert_array_equal(widget.get_result().point_mask, [True] * 4)


def test_obsolete_background_stays_hidden_while_the_chosen_one_is_pending(selector):
    widget, _, jobs = selector
    (old,) = jobs
    picker_button(widget, "filter_background_mag").click()
    old.on_done(replace(old.compute(), limits=(1, 4)))
    assert _limits(widget) == ()
    assert _gray_cuts(widget) == []
    current = jobs[1]
    current.on_done(replace(current.compute(), limits=(0.15, 0.85)))
    assert _limits(widget) == ((0.15, 0.85),) * 2
    assert _gray_cuts(widget) == [0.15, 0.85]
    # The result kept in the background is ready when its mode is chosen again.
    picker_button(widget, "filter_background_z").click()
    assert _limits(widget) == ((1, 4),) * 2
    assert _gray_cuts(widget) == [1, 4]
    assert len(jobs) == 2


def test_obsolete_background_error_stays_silent_while_the_chosen_one_is_pending(
    selector,
):
    widget, _, jobs = selector
    (old,) = jobs
    picker_button(widget, "filter_background_mag").click()
    waiting = picker_control(widget, "status", QLabel).text()
    old.on_error(RuntimeError("obsolete background failure"))
    assert picker_control(widget, "status", QLabel).text() == waiting
    current = jobs[1]
    current.on_done(replace(current.compute(), limits=(0.15, 0.85)))
    assert _limits(widget) == ((0.15, 0.85),) * 2


def _gray_cuts(widget: SelectorWidget) -> list[float]:
    """The histogram's visible gray handles, in x-axis values."""
    (axes,) = picker_control(widget, "filter_histogram", FigureCanvasQTAgg).figure.axes
    return [
        np.asarray(line.get_xdata(), dtype=float)[0]
        for line in axes.lines
        if line.get_visible()
    ]


def test_filter_modes_restore_independent_gray_limits_without_editing_masks(selector):
    widget, ctx, jobs = selector
    applied = {}
    for mode, upper in (("z", 2.0), ("s", 3.0), ("mag", 4.0)):
        picker_button(widget, f"filter_background_{mode}").click()
        job = jobs[-1]
        frame = replace(
            job.compute(),
            limits=(1.0, 5.0),
            distribution=np.linspace(0, 6, 20, dtype=np.float32),
        )
        job.on_done(frame)
        _drag_upper_cut(widget, 5.0, upper)
        expected, duplicate = _limits(widget)
        assert expected == pytest.approx((1, upper), abs=0.05)
        assert duplicate == expected
        applied[mode] = expected
    for mode in applied:
        picker_button(widget, f"filter_background_{mode}").click()
        assert _limits(widget) == (applied[mode],) * 2
    assert not ctx.session.can_undo()
    assert len(jobs) == 3


def test_filter_outside_release_commits_only_the_last_valid_stroke(selector):
    widget, ctx, _ = selector
    canvas = widget.canvas
    canvas.draw()
    (axes,) = widget.figure.axes
    x, y = axes.transData.transform((0.4, 4.3))
    for event, point in (
        ("button_press_event", (x, y)),
        ("button_release_event", (-10, -10)),
    ):
        canvas.callbacks.process(
            event, MouseEvent(event, canvas, *point, button=MouseButton.LEFT)
        )
        if event == "button_press_event":
            assert not ctx.session.can_undo()
    np.testing.assert_array_equal(
        widget.get_result().point_mask, [True, False, True, False]
    )
    ctx.session.undo()
    np.testing.assert_array_equal(widget.get_result().point_mask, [True] * 4)
    assert not ctx.session.can_undo()


def _drag_upper_cut(widget: SelectorWidget, start: float, end: float) -> None:
    hist = picker_control(widget, "filter_histogram", FigureCanvasQTAgg)
    (axes,) = hist.figure.axes
    hist.draw()
    ymin, ymax = axes.get_ylim()
    y = (ymin * ymax) ** 0.5
    for name, value in (
        ("button_press_event", start),
        ("motion_notify_event", end),
        ("button_release_event", end),
    ):
        px, py = axes.transData.transform((value, y))
        hist.callbacks.process(
            name, MouseEvent(name, hist, px, py, button=MouseButton.LEFT)
        )


def test_filter_stage_ignores_unaligned_spectrum_without_points_and_publishes_only_needed_masks(
    qapp, cross_controller: Controller
):
    ctrl = cross_controller
    empty = ctrl.state.get_spectrum("empty")
    ctrl.state.remove_spectrum("empty")
    ctrl.state.put_spectrum(replace(empty, aligned=False))
    stage = FilterStage(ctrl)
    try:
        stage.attach()
        filter_view = stage.findChild(SelectorWidget)
        assert filter_view is not None
        assert (
            picker_control(filter_view, "status", QLabel).text()
            == "Points: 4/4 kept (checked spectra)"
        )
        for name in ("a", "b"):
            region = ctrl.state.get_spectrum(name).region_mask
            np.testing.assert_array_equal(region, np.ones((5, 3), dtype=bool))
        assert ctrl.state.get_spectrum("empty").region_mask is None
        np.testing.assert_array_equal(filter_view.get_result().point_mask, [True] * 4)
    finally:
        stage.quiesce()
        stage.dispose()
        stage.close()
        stage.deleteLater()
        qapp.processEvents()
