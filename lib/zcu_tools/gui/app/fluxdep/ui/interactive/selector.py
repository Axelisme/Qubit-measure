"""Disposable Qt controls for the app-owned joint-cloud selection."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal, DecimalException
from math import isfinite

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
from zcu_tools.gui.widgets.input_feedback import RejectionLineEdit
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.cross_selection import (
    CrossSelectionPlot,
    min_distance_percent_text,
)

from ._spectrum_keys import SpectrumKeys
from ._spectrum_toolbar import SpectrumToolActions, SpectrumToolbar
from ._spectrum_view import NavigationTool, SpectrumView, control_held
from .base import InteractiveMplWidget, picker_object_name

logger = logging.getLogger(__name__)

_DISTANCE_STEPS_PER_FRACTION = 1000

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

    Controls edit through shared Actions and Session history; the owner publishes.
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
        window = QtWidgets.QMainWindow()
        super().__init__(controls_side="left", tool_window=window)
        self.canvas.setObjectName(picker_object_name("spectrum"))
        self.setFocusProxy(self.canvas)
        self._navigation_tool: NavigationTool | None = None
        self._context = context
        self._detached = False
        self._preview_paused = False
        self._preview_pending = False
        self._generation = 0
        self._view: CrossSelectionView | None = None
        self._observed = context.session.snapshot()
        self._previous: CrossSelectionState | None = None
        self._undoing_edit = False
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
        # ADR-0067: Disconnect the timer, controls and subscription before removal.
        self._scope.add_cleanup(self._timer.stop)
        self._scope.connect(self._timer.timeout, self._start_preview)
        keys = SpectrumKeys(self._scope, self, self.canvas)
        self._toolbar = SpectrumToolbar(
            self._scope,
            keys,
            SpectrumToolActions(
                execute=self._execute,
                set_mode=self._set_mode,
                choose_navigation=self._choose_navigation,
                reset_view=lambda: self._spectrum_view.reset(),
                undo=self._undo_edit,
                redo=self._redo_edit,
                erase_all=lambda: context.plugin.erase_all.execute(
                    context.session, None
                ),
                restore_all=lambda: context.plugin.restore_all.execute(
                    context.session, None
                ),
                change_width=self._change_width,
                width_text=lambda width: f"{width:.4g}",
            ),
        )
        window.addToolBar(self._toolbar)
        connection = self.canvas.mpl_connect(
            "scroll_event", self._scope.callback(self._scroll)
        )
        self._scope.add_cleanup(lambda: self.canvas.mpl_disconnect(connection))
        self._build_distance_controls()
        self._show_changes = QtWidgets.QCheckBox("Show changes")
        self._show_changes.setAccessibleName("Show changes")
        self._show_changes.setChecked(show_changes)
        self._scope.connect(self._show_changes.toggled, self._render)
        self.controls_layout.addWidget(self._show_changes)
        self._build_status(window)
        self._scope.add_cleanup(
            context.session.subscribe(self._scope.callback(self._show_committed))
        )
        self._reproject_controls()
        self._schedule_preview()

    def _build_status(self, window: QtWidgets.QMainWindow) -> None:
        self._status = QtWidgets.QLabel()
        make_label_selectable(self._status)
        self._status.setAccessibleName("Status")
        self._status.setObjectName(picker_object_name("status"))
        bar = QtWidgets.QStatusBar(window)
        bar.setSizeGripEnabled(False)
        bar.addWidget(self._status, 1)
        self._show_erased = QtWidgets.QCheckBox("Erased area")
        self._show_erased.setObjectName(picker_object_name("show_erased"))
        self._scope.connect(self._show_erased.toggled, self._render_erased_area)
        bar.addPermanentWidget(self._show_erased)
        window.setStatusBar(bar)

    @property
    def show_changes(self) -> bool:
        """Whether differences from the previous selection are displayed."""
        return self._show_changes.isChecked()

    @property
    def show_erased_area(self) -> bool:
        """Whether erased grid cells are tinted in this editor."""
        return self._show_erased.isChecked()

    def set_show_erased_area(self, *, visible: bool) -> None:
        """Restore the display setting without committing an edit or changing Undo."""
        self._show_erased.setChecked(visible)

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

    def set_preview_paused(self, *, paused: bool) -> None:
        """Pause new previews while hidden; resume pending work without recomputing.

        An already submitted job may finish. The caller must hide the editor
        while it is paused so it does not receive input.
        """
        if paused == self._preview_paused or not self._input_open():
            return
        self._preview_paused = paused
        if paused:
            self._timer.stop()
            if self._vertices:
                self._discard_stroke()
            self._spectrum_view.cancel_drag()
        elif self._preview_pending:
            self._timer.start()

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
        """Begin navigation or capture the committed brush for a left-button stroke."""
        if not self._input_open() or self._vertices:
            return
        if self._spectrum_view.start_drag(event, self._navigation_tool):
            return
        point = self._point(event)
        if point is None or event.button != MouseButton.LEFT:
            return
        state = self._context.session.snapshot()
        self._gesture_width, self._gesture_mode = state.width, state.mode
        self._vertices = [point]
        self._render_pointer()

    def on_move(self, event: MouseEvent) -> None:
        """Move the view or append valid flux/GHz vertices without commit."""
        if not self._input_open():
            return
        if self._spectrum_view.move_drag(event) or not self._vertices:
            return
        point = self._point(event)
        if point is not None and point != self._vertices[-1]:
            self._vertices.append(point)
            self._render_pointer()

    def on_release(self, event: MouseEvent) -> None:
        """Finish navigation or submit a complete stroke, even outside axes.

        Failed stroke makes no partial commit; restore controls and show error.
        """
        if not self._input_open() or self._spectrum_view.finish_drag(event):
            return
        if event.button != MouseButton.LEFT or not self._vertices:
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

    def stop_input(self) -> None:
        """Stop edits, debounce and preview delivery without waiting or hiding."""
        self._detached = True
        self._scope.close()
        self._generation += 1
        self._view = None
        self._discard_stroke()
        self._spectrum_view.cancel_drag()
        for control in self.findChildren(QtWidgets.QWidget):
            control.setEnabled(False)

    def quiesce(self) -> None:
        """Stop input and drain only the owned runner, not a borrowed executor."""
        self.stop_input()
        if self._runner is not None:
            self._runner.quiesce()

    def teardown(self) -> None:
        """Permanently detach/unsubscribe and quiesce without cancelling context.

        Late success/error cannot update this view; safe to repeat.
        """
        self.quiesce()

    def _build_distance_controls(self) -> None:
        self._distance_moved = False
        self._distance = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._distance.setRange(0, _DISTANCE_STEPS_PER_FRACTION // 10)
        self._distance.setAccessibleName("Min distance")
        self._distance.setObjectName(picker_object_name("min_distance"))
        self._distance_percent = RejectionLineEdit(
            "Min distance as a percentage of the normalized joint range."
        )
        self._distance_percent.setAccessibleName("Min distance (%)")
        self._distance_percent.setObjectName(picker_object_name("min_distance_percent"))
        self._distance_percent.setFixedWidth(68)
        label = QtWidgets.QLabel("Min distance")
        label.setBuddy(self._distance_percent)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self._distance, stretch=1)
        row.addWidget(self._distance_percent)
        row.addWidget(QtWidgets.QLabel("%"))
        self.controls_layout.addWidget(label)
        self.controls_layout.addLayout(row)
        self.bind_commit_slider(
            self._distance,
            preview=self._preview_distance,
            commit=lambda value: self._commit_distance(
                value / _DISTANCE_STEPS_PER_FRACTION
            ),
        )
        self._scope.connect(self._distance.sliderReleased, self._finish_distance_drag)
        self._scope.connect(self._distance_percent.editingFinished, self._edit_distance)

    def _edit_distance(self) -> None:
        field = self._distance_percent
        if not field.isModified() or not self._input_open():
            return
        field.setModified(False)
        try:
            percent = Decimal(field.text().strip())
            if not percent.is_finite() or percent < 0:
                raise ValueError
            distance = float(percent.scaleb(-2))
            if not isfinite(distance):
                raise ValueError
        except (DecimalException, ValueError):
            field.set_rejection("Enter a finite nonnegative percentage.")
            return
        self._commit_distance(distance)

    def _commit_distance(self, distance: float) -> None:
        context = self._context
        self._execute(
            lambda: context.plugin.set_min_distance.execute(context.session, distance)
        )
        if self._input_open():
            # A no-op commit may not emit a Session notification.
            self._project_distance(context.session.snapshot().min_distance)

    def _project_distance(self, distance: float) -> None:
        # Clamp only the handle; the field represents the exact committed fraction.
        max_distance = self._distance.maximum() / _DISTANCE_STEPS_PER_FRACTION
        position = round(min(distance, max_distance) * _DISTANCE_STEPS_PER_FRACTION)
        with QtCore.QSignalBlocker(self._distance):
            self._distance.setValue(position)
        self._show_distance_percent(distance)

    def _show_distance_percent(self, distance: float) -> None:
        self._distance_percent.setText(min_distance_percent_text(distance))
        self._distance_percent.set_rejection(None)

    def _finish_distance_drag(self) -> None:
        moved = self._distance_moved
        self._distance_moved = False
        # Qt emits no valueChanged if the handle returns to the starting tick.
        # Commit that tick only after a real move, not a press on a rounded handle.
        position = self._distance.sliderPosition()
        if moved and position == self._distance.value():
            self._commit_distance(position / _DISTANCE_STEPS_PER_FRACTION)

    def _choose_navigation(self, tool: NavigationTool) -> None:
        self._navigation_tool = tool
        self._discard_stroke()

    def _set_mode(self, mode: BrushMode) -> None:
        self._navigation_tool = None
        self._spectrum_view.cancel_drag()
        context = self._context
        context.plugin.set_tool.execute(context.session, BrushTool(mode=mode))

    def _change_width(self, width: float) -> None:
        context = self._context
        self._execute(
            lambda: context.plugin.set_tool.execute(
                context.session, BrushTool(width=width)
            )
        )

    def _undo_edit(self) -> None:
        self._discard_stroke()
        self._undoing_edit = True
        try:
            self._context.session.undo()
        finally:
            self._undoing_edit = False

    def _redo_edit(self) -> None:
        self._discard_stroke()
        self._context.session.redo()

    def _discard_stroke(self) -> None:
        self._vertices.clear()
        self._render_pointer()

    def _scroll(self, event: MouseEvent) -> None:
        if not self._input_open() or self._point(event) is None:
            return
        if control_held(event):
            self._toolbar.step_width(int(event.step))
        elif not self._vertices:
            self._spectrum_view.zoom_at_pointer(event)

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
            self._project_distance(self._observed.min_distance)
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

    def _reproject_controls(self, *, project_distance: bool = True) -> None:
        state = self._context.session.snapshot()
        if project_distance:
            self._project_distance(state.min_distance)
        self._toolbar.project(
            state.mode,
            state.width,
            navigating=self._navigation_tool is not None,
            can_undo=self._context.session.can_undo(),
            can_redo=self._context.session.can_redo(),
        )

    def _show_committed(self) -> None:
        if not self._input_open():
            return
        state = self._context.session.snapshot()
        changed = not _same_analysis(state, self._observed)
        if changed:
            # Show changes uses the reverted gesture for Undo and the saved one for Redo.
            self._previous = self._observed if self._undoing_edit else None
        distance_changed = state.min_distance != self._observed.min_distance
        self._observed = state
        self._reproject_controls(project_distance=distance_changed)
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

    def _preview_distance(self, position: int) -> None:
        self._distance_moved = True
        if self._input_open():
            self._show_distance_percent(position / _DISTANCE_STEPS_PER_FRACTION)
            self._schedule_preview()

    def _schedule_preview(self) -> None:
        self._generation += 1
        self._view = None
        self._status.setText("Updating selection…")
        self._preview_pending = True
        if not self._preview_paused:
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
        if self._preview_paused or not self._input_open():
            return
        self._preview_pending = False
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
            self._render_erased_area()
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
                        inputs, state, position / _DISTANCE_STEPS_PER_FRACTION
                    )
                    return project_cross_selection(inputs, proposed)
                return project_cross_selection(inputs, state, previous=previous)

            self._submit_preview(
                compute, self._scope.callback(done), self._scope.callback(error)
            )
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
        # A source edit changes the full range, not the operator's zoom.
        preserve_limits = not self._spectrum_view.at_full_view()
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
        self._spectrum_view = SpectrumView(self.figure)

    def _render(self) -> None:
        if self._input_open() and self._view is not None:
            self._plot.show_state(
                self._view, show_changes=self._show_changes.isChecked()
            )
            self.redraw()

    def _render_erased_area(self) -> None:
        self._plot.show_erased_area(
            self._observed.regions, visible=self.show_erased_area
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
