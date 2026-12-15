"""Disposable Qt controls for the app-owned joint-cloud selection."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace

import numpy as np
from matplotlib.backend_bases import MouseButton, MouseEvent
from numpy.typing import NDArray
from qtpy import QtCore, QtWidgets

from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    CrossSelectionResult,
    CrossSelectionState,
    CrossSelectionView,
    analyze_cross_selection,
    project_cross_selection,
    set_cross_selection_distance,
)
from zcu_tools.analysis.fluxdep.stroke import (
    BrushMode,
    BrushPoint,
    BrushStroke,
    BrushTool,
)
from zcu_tools.gui.app.fluxdep.interactive import CrossSelectionContext
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.cross_selection import CrossSelectionPlot

from .base import InteractiveMplWidget, picker_object_name

logger = logging.getLogger(__name__)

CrossSelectionPreviewSubmitter = Callable[
    [
        Callable[[], CrossSelectionView],
        Callable[[CrossSelectionView], None],
        Callable[[BackgroundError], None],
    ],
    None,
]


class SelectorWidget(InteractiveMplWidget):
    """View of one context, never a second committed selection/filter mask.

    Controls commit through shared Actions and Session.undo; the owner publishes.
    Canvas press captures width/mode; release commits one complete stroke,
    including an outside-axes release. Move is pointer-only preview.
    """

    def __init__(
        self,
        context: CrossSelectionContext,
        *,
        show_changes: bool = True,
        submit_preview: CrossSelectionPreviewSubmitter | None = None,
    ) -> None:
        """Attach an open context and show changes if requested.

        None submit_preview creates an owned runner for debounced projections.
        Injected submitter delivers on owner loop; caller owns external cleanup.
        Success/error must match current numerical snapshot/generation, attached
        widget and open input. Tool-only changes reproject without downsampling.
        Closed context raises FailedPreconditionError. Detach transfers no app
        ownership and does not cancel its session. Construct/use on the Qt owner.
        """
        context.session.ensure_input_open()
        super().__init__(controls_side="left")
        self.canvas.setObjectName(picker_object_name("spectrum"))
        self._context = context
        self._detached = False
        self._generation = 0
        self._view: CrossSelectionView | None = None
        self._observed = context.session.snapshot()
        self._previous: CrossSelectionState | None = None
        self._vertices: list[BrushPoint] = []
        self._gesture_width = 0.0
        self._gesture_mode: BrushMode = self._observed.mode
        self._build_plot(context.read_inputs())
        self._runner = BackgroundRunner(self) if submit_preview is None else None
        self._submit_preview = (
            submit_preview if submit_preview is not None else self._submit_owned
        )
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._start_preview)
        self._width = self._slider("Brush width", "brush_width")
        self._distance = self._slider("Min distance", "min_distance")
        self._mode = QtWidgets.QComboBox()
        self._mode.addItems(["Select", "Erase"])
        self.add_labelled("Operation", "operation", self._mode)
        self._width.valueChanged.connect(
            lambda value: self._execute(
                lambda: context.plugin.set_tool.execute(
                    context.session, BrushTool(width=value / 1000)
                )
            )
        )
        self.bind_commit_slider(
            self._distance,
            preview=self._preview_distance,
            commit=lambda value: self._execute(
                lambda: context.plugin.set_min_distance.execute(
                    context.session, value / 1000
                )
            ),
        )
        self._mode.currentTextChanged.connect(
            lambda text: self._execute(
                lambda: context.plugin.set_tool.execute(
                    context.session,
                    BrushTool(mode="select" if text == "Select" else "erase"),
                )
            )
        )
        self._button(
            "Perform on all",
            lambda: context.plugin.perform_on_all.execute(context.session, None),
        )
        self._button(
            "Clear", lambda: context.plugin.clear.execute(context.session, None)
        )
        self._undo = self._button("Undo", context.session.undo)
        self._show_changes = QtWidgets.QCheckBox("Show changes")
        self._show_changes.setAccessibleName("Show changes")
        self._show_changes.setChecked(show_changes)
        self._show_changes.toggled.connect(self._render)
        self.controls_layout.addWidget(self._show_changes)
        self._status = QtWidgets.QLabel()
        make_label_selectable(self._status)
        self._status.setAccessibleName("Status")
        self._status.setObjectName(picker_object_name("status"))
        self._status.setWordWrap(True)
        self.controls_layout.addWidget(self._status)
        self.controls_layout.addStretch()
        self._unsubscribe = context.session.subscribe(self._show_committed)
        self._reproject_controls()
        self._schedule_preview()

    @property
    def show_changes(self) -> bool:
        """Whether differences from the previous selection are displayed."""
        return self._show_changes.isChecked()

    def preview_view(self) -> CrossSelectionView | None:
        """Read detached latest successful view, or None pending/failed/detached.

        Never calculate inline or return a stale generation or mutable cache.
        """
        return deepcopy(self._view) if self._input_open() else None

    def get_result(self) -> CrossSelectionResult:
        """Synchronously analyze the latest open snapshot, never cached preview.

        Does not publish, close input or consume Undo. Closed/detached view raises
        FailedPreconditionError; numerical invalid state raises ValueError.
        """
        if not self._input_open():
            raise FailedPreconditionError("cross-selection view is detached or closed")
        return analyze_cross_selection(
            self._context.read_inputs(), self._context.session.snapshot()
        )

    def refresh_sources(self) -> None:
        """Request a new view after the app changes points, alignment or spectra.

        Invalidate outstanding projections, retaining session regions and tools.
        Must run on the Qt owner; detached and closed views are ignored.
        """
        if self._input_open():
            self._previous = None
            self._vertices.clear()
            self._render_pointer()
            self._schedule_preview()

    def on_press(self, event: MouseEvent) -> None:
        """Begin a left-button gesture in plot axes, capturing committed tool."""
        if not self._input_open() or event.button != MouseButton.LEFT:
            return
        point = self._point(event)
        if point is None:
            return
        state = self._context.session.snapshot()
        self._gesture_width, self._gesture_mode = state.width, state.mode
        self._vertices = [point]
        self._render_pointer()

    def on_move(self, event: MouseEvent) -> None:
        """Append valid flux/GHz vertices to pointer preview, without commit."""
        if not self._input_open() or not self._vertices:
            return
        point = self._point(event)
        if point is not None and point != self._vertices[-1]:
            self._vertices.append(point)
            self._render_pointer()

    def on_release(self, event: MouseEvent) -> None:
        """Submit one stroke, using collected vertices even outside axes.

        Failed stroke makes no partial commit; restore controls and show error.
        """
        if not self._input_open() or not self._vertices:
            return
        point = self._point(event)
        if point is not None and point != self._vertices[-1]:
            self._vertices.append(point)
        stroke = BrushStroke(
            tuple(self._vertices), self._gesture_width, self._gesture_mode
        )
        self._vertices.clear()
        self._render_pointer()
        self._execute(
            lambda: self._context.plugin.stroke.execute(self._context.session, stroke)
        )

    def quiesce(self) -> None:
        """Disable this view, stop timer, join/flush owned runner on owner loop.

        Invalidate deliveries first. External cleanup remains caller's. Does not
        cancel the app-owned context. Safe to repeat; reattach with a new widget.
        """
        self._detached = True
        self._scope.close()
        self._generation += 1
        self._timer.stop()
        self._view = None
        self._vertices.clear()
        self._render_pointer()
        if self._runner is not None:
            self._runner.quiesce()
        for control in self.findChildren(QtWidgets.QWidget):
            control.setEnabled(False)

    def teardown(self) -> None:
        """Permanently detach/unsubscribe and quiesce without cancelling context.

        Late success/error cannot update this view; safe to repeat.
        """
        self._unsubscribe()
        self.quiesce()

    def _slider(self, name: str, action: str) -> QtWidgets.QSlider:
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        # The full normalized cloud diagonal is shorter than either control's maximum.
        slider.setRange(0, 2000)
        self.add_labelled(name, action, slider)
        return slider

    def _button(
        self, name: str, operation: Callable[[], object]
    ) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(name)
        button.setAccessibleName(name)
        button.clicked.connect(lambda: self._execute(operation))
        self.controls_layout.addWidget(button)
        return button

    def _input_open(self) -> bool:
        if self._detached:
            return False
        try:
            self._context.session.ensure_input_open()
        except FailedPreconditionError:
            self._generation += 1
            self._timer.stop()
            self._view = None
            self._vertices.clear()
            self._render_pointer()
            with QtCore.QSignalBlocker(self._distance):
                visible = min(
                    self._observed.min_distance, self._distance.maximum() / 1000
                )
                self._distance.setValue(round(visible * 1000))
            for control in self.findChildren(QtWidgets.QWidget):
                control.setEnabled(False)
            return False
        return True

    def _execute(self, operation: Callable[[], object]) -> None:
        if not self._input_open():
            return
        try:
            operation()
        except (InvalidInputError, FailedPreconditionError) as exc:
            self._reproject_controls()
            self._status.setText(str(exc))
        except Exception as exc:
            # Isolate Qt callbacks while preserving the committed state and failure.
            logger.exception("Cross-selection control failed")
            self._reproject_controls()
            self._status.setText(str(exc))

    def _reproject_controls(self, *, keep_distance_preview: bool = False) -> None:
        state = self._context.session.snapshot()
        for slider, value in (
            (self._width, state.width),
            (self._distance, state.min_distance),
        ):
            if (
                slider is self._distance
                and keep_distance_preview
                and slider.isSliderDown()
            ):
                continue
            blocked = slider.blockSignals(True)
            visible = min(value, slider.maximum() / 1000)
            slider.setValue(round(visible * 1000))
            slider.blockSignals(blocked)
        blocked = self._mode.blockSignals(True)
        self._mode.setCurrentText("Select" if state.mode == "select" else "Erase")
        self._mode.blockSignals(blocked)
        self._undo.setEnabled(self._context.session.can_undo())

    def _show_committed(self) -> None:
        if not self._input_open():
            return
        state = self._context.session.snapshot()
        changed = not _same_analysis(state, self._observed)
        if changed:
            # Analysis Actions create Undo; Undo consumes it before notifying.
            forward = self._context.session.can_undo()
            self._previous = None if forward else self._observed
        self._observed = state
        self._reproject_controls(keep_distance_preview=not changed)
        if changed:
            self._schedule_preview()
        elif self._view is not None:
            self._update_preview_tool(self._view, state)
            self._render()

    def _update_preview_tool(
        self, view: CrossSelectionView, state: CrossSelectionState
    ) -> None:
        self._view = replace(
            view, state=replace(view.state, width=state.width, mode=state.mode)
        )

    def _preview_distance(self, _value: int) -> None:
        if self._input_open():
            self._schedule_preview()

    def _schedule_preview(self) -> None:
        self._generation += 1
        self._view = None
        self._status.setText("Updating selection…")
        self._timer.start()

    def _submit_owned(
        self,
        compute: Callable[[], CrossSelectionView],
        on_done: Callable[[CrossSelectionView], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None:
        if self._runner is None:
            raise RuntimeError("owned cross-selection runner is unavailable")
        self._runner.submit(compute, on_done=on_done, on_error=on_error)

    def _start_preview(self) -> None:
        if not self._input_open():
            return
        generation = self._generation
        state = self._context.session.snapshot()
        previous = deepcopy(self._previous)
        position = self._distance.sliderPosition()
        dragging = position != self._distance.value()

        def current() -> bool:
            return (
                generation == self._generation
                and self._input_open()
                and _same_analysis(state, self._context.session.snapshot())
            )

        def done(view: CrossSelectionView) -> None:
            if not current():
                return
            # Tool-only updates do not rerun downsampling; display their latest fields.
            self._update_preview_tool(deepcopy(view), self._context.session.snapshot())
            self._render()
            kept = view.result.point_mask
            self._status.setText(
                f"Selected {np.count_nonzero(kept)}/{kept.size}; "
                f"added {len(view.added_points)}, removed {len(view.removed_points)}"
            )

        def error(exc: BackgroundError) -> None:
            if not current():
                return
            self._view = None
            self._status.setText(str(exc))

        try:
            inputs = self._context.read_inputs()
            self._update_plot(inputs)

            def compute() -> CrossSelectionView:
                if dragging:
                    proposed = set_cross_selection_distance(
                        inputs, state, position / 1000
                    )
                    return project_cross_selection(inputs, proposed)
                return project_cross_selection(inputs, state, previous=previous)

            self._submit_preview(compute, done, error)
        except Exception as exc:
            # Submission failure is presentation-only; selection is already committed.
            logger.exception("Cross-selection preview submission failed")
            error(exc)

    def _update_plot(self, inputs: CrossSelectionInputs) -> None:
        bounds = (inputs.flux_bound, inputs.freq_bound)
        same_backgrounds = len(self._backgrounds) == len(inputs.backgrounds) and all(
            old is new
            for old, new in zip(self._backgrounds, inputs.backgrounds, strict=True)
        )
        if self._bounds == bounds and same_backgrounds:
            return
        axes = self.figure.axes[0]
        xlim, ylim = axes.get_xlim(), axes.get_ylim()
        preserve_limits = self._bounds == bounds
        self.figure.clear()
        self._build_plot(inputs)
        if preserve_limits:
            axes = self.figure.axes[0]
            axes.set_xlim(xlim)
            axes.set_ylim(ylim)

    def _build_plot(self, inputs: CrossSelectionInputs) -> None:
        self._backgrounds = inputs.backgrounds
        self._bounds = (inputs.flux_bound, inputs.freq_bound)
        self._plot = CrossSelectionPlot(self.figure, inputs)

    def _render(self) -> None:
        if self._input_open() and self._view is not None:
            self._plot.show_state(
                self._view, show_changes=self._show_changes.isChecked()
            )
            self.redraw()

    def _point(self, event: MouseEvent) -> BrushPoint | None:
        if (
            event.inaxes is not self.figure.axes[0]
            or event.xdata is None
            or event.ydata is None
            or not np.isfinite(event.xdata)
            or not np.isfinite(event.ydata)
        ):
            return None
        return BrushPoint(float(event.xdata), float(event.ydata))

    def _render_pointer(self) -> None:
        self._plot.show_pointer(self._vertices, self._gesture_width)
        self.redraw()


def _same_analysis(first: CrossSelectionState, second: CrossSelectionState) -> bool:
    if not (
        _same_regions(first.regions, second.regions)
        and first.min_distance == second.min_distance
    ):
        return False
    a, b = first.last_change, second.last_change
    if a is None or b is None:
        return a is b
    return (
        _same_regions(a.regions, b.regions)
        and a.min_distance == b.min_distance
        and a.vertices == b.vertices
        and a.width == b.width
    )


def _same_regions(
    first: Mapping[str, NDArray[np.bool_]], second: Mapping[str, NDArray[np.bool_]]
) -> bool:
    return first.keys() == second.keys() and all(
        np.array_equal(mask, second[name]) for name, mask in first.items()
    )
