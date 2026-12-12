"""Qt detector and brush controls with generation-checked TwoTone projections."""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace

import numpy as np
from matplotlib.backend_bases import MouseButton, MouseEvent
from numpy.typing import NDArray
from qtpy import QtCore, QtWidgets

from zcu_tools.analysis.fluxdep.stroke import (
    BrushMode,
    BrushPoint,
    BrushStroke,
    BrushTool,
)
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickState,
    TwoTonePickView,
    analyze_twotone_pick,
    project_twotone_pick,
    set_twotone_settings,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    SourceDetection,
    TwoToneDetection,
    TwoToneDetectorParams,
    TwoToneInputs,
)
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.twotone import TwoTonePickPlot

from ._twotone_display import TwoToneDisplayPanel
from ._twotone_parameters import TwoToneParameterPanel
from .base import InteractiveMplWidget, picker_object_name

logger = logging.getLogger(__name__)

TwoTonePreviewSubmitter = Callable[
    [
        Callable[[], TwoTonePickView],
        Callable[[TwoTonePickView], None],
        Callable[[BackgroundError], None],
    ],
    None,
]


class FindPointsWidget(InteractiveMplWidget):
    """Controls and pointer preview of one app-owned TwoTone selection.

    Session is the sole authoritative state. Worker results are only derived
    views. Once the latest projection settles, Finish asks the app owner to
    publish committed points using the detector cache. The column holds a
    scrollable parameter panel, brush/display controls, status, and Finish.
    """

    def __init__(
        self,
        context: TwoTonePickContext,
        *,
        submit_preview: TwoTonePreviewSubmitter | None = None,
    ) -> None:
        """Attach open context and start an 80ms-debounced derived preview.

        None creates an owned BackgroundRunner. An injected submit_preview must
        deliver on owner and its caller owns external worker cleanup. Controls
        use shared Actions/Undo. Detector edits are projected before commit so
        rejection restores the controls without replacing Undo history. Closed
        context raises FailedPreconditionError.
        No spectrum ownership or domain cancellation is transferred.
        """
        context.session.ensure_input_open()
        super().__init__(controls_width=300, expand_controls=True)
        self._context = context
        self._generation = 0
        self._view: TwoTonePickView | None = None
        self._last_detection: TwoToneDetection | None = None
        self._pending_params: TwoToneDetectorParams | None = None
        self._settings_error: str | None = None
        self._observed = context.session.snapshot()
        self._previous: TwoTonePickState | None = None
        self._vertices: list[BrushPoint] = []
        self._gesture_width = 0.0
        self._gesture_mode: BrushMode = "erase"
        self._hide_points = False
        self.canvas.setObjectName(picker_object_name("spectrum"))
        self._plot = TwoTonePickPlot(self.figure, context.plugin.inputs)
        self._runner = BackgroundRunner(self) if submit_preview is None else None
        self._scope.add_cleanup(self._quiesce_runner)
        self._submit_preview = (
            submit_preview if submit_preview is not None else self._submit_owned
        )
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(80)
        self._scope.add_cleanup(self._timer.stop)
        self._scope.connect(self._timer.timeout, self._start_preview)
        self._add_settings()
        self._width = self._slider("Brush width", "brush_width", 0, 100)
        self._mode = self._combo("Operation", "operation", ("Select", "Erase"))
        self._scope.connect(
            self._width.valueChanged,
            lambda value: self._execute(
                lambda: context.plugin.set_tool.execute(
                    context.session, BrushTool(width=value / 1000)
                )
            ),
        )
        self._scope.connect(
            self._mode.currentTextChanged,
            lambda text: self._execute(
                lambda: context.plugin.set_tool.execute(
                    context.session,
                    BrushTool(mode="select" if text == "Select" else "erase"),
                )
            ),
        )
        self._undo = self._button("Undo", "undo", context.session.undo)
        self._button(
            "Clear",
            "clear",
            lambda: context.plugin.clear.execute(context.session, None),
        )
        self._button(
            "Perform on all",
            "perform_on_all",
            lambda: context.plugin.perform_on_all.execute(context.session, None),
        )
        self._status = QtWidgets.QLabel()
        make_label_selectable(self._status)
        self._status.setObjectName(picker_object_name("status"))
        self._status.setAccessibleName("Status")
        self._status.setWordWrap(True)
        # Keep the scroll viewport stable while the eight-line report is pending.
        self._status.setMinimumHeight(8 * self._status.fontMetrics().lineSpacing())
        self.controls_layout.addWidget(self._status)
        self._finish = self.add_finish_button(self._request_finish)
        self._scope.add_cleanup(self._disable_input)
        self._scope.add_cleanup(
            context.session.subscribe(self._scope.callback(self._show_committed))
        )
        self._reproject_controls()
        self.update_points()

    def _add_settings(self) -> None:
        self._parameters = TwoToneParameterPanel(
            self._scope, self._stage_settings, self._reject_settings
        )
        self._display_panel = TwoToneDisplayPanel(self._scope, self._render)
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName(picker_object_name("parameters"))
        scroll.setWidgetResizable(True)
        contents = QtWidgets.QWidget()
        groups = QtWidgets.QVBoxLayout(contents)
        groups.addWidget(self._parameters)
        groups.addWidget(self._display_panel)
        groups.addStretch(1)
        scroll.setWidget(contents)
        self.controls_layout.addWidget(scroll, stretch=1)

    def update_points(self) -> None:
        """Invalidate older views and schedule latest detached state off-main.

        Pending scatter/cache is cleared. Latest failure remains visible and
        preview_view returns None. Old/closed/detached completions are discarded.
        This presentation update never commits or changes Undo.
        """
        self._view = None
        if self._input_open():
            self._render_pending()
            self._schedule_preview()

    def _schedule_preview(self) -> None:
        self._generation += 1
        self._settings_error = None
        self._finish.setEnabled(False)
        self._status.setText("Calculating…")
        self._timer.start()

    def _stage_settings(self, params: TwoToneDetectorParams) -> None:
        if not self._input_open():
            return
        if params == self._observed.params:
            self._reproject_controls()
            return
        self._pending_params = params
        self._parameters.setEnabled(False)
        self._schedule_preview()

    def _reject_settings(self, exc: BackgroundError) -> None:
        if not self._input_open():
            return
        self._pending_params = None
        self._reproject_controls()
        if self._view is None:
            self.update_points()
        else:
            self._finish.setEnabled(True)
        self._settings_error = str(exc)
        self._show_status(self._view)

    def preview_view(self) -> TwoTonePickView | None:
        """Return the detached committed view only when the latest work has settled.

        Return None while a projection or parameter trial is pending, or when
        input is closed or detached. Never recompute inline.
        """
        if not self._input_open() or self._pending_params is not None:
            return None
        return deepcopy(self._view)

    def on_press(self, event: MouseEvent) -> None:
        """Start a left-button brush preview or hide markers with the right button."""
        if not self._input_open():
            return
        if event.button == MouseButton.RIGHT:
            self._hide_points = True
            self._render()
            return
        if event.button != MouseButton.LEFT:
            return
        point = self._point(event)
        if point is None:
            return
        state = self._context.session.snapshot()
        self._gesture_width, self._gesture_mode = state.width, state.mode
        self._vertices = [point]
        self._render_pointer()

    def on_move(self, event: MouseEvent) -> None:
        """Append finite in-axis vertices while a gesture is active; no commit."""
        if not self._vertices or not self._input_open():
            return
        point = self._point(event)
        if point is not None:
            self._vertices.append(point)
            self._render_pointer()

    def on_release(self, event: MouseEvent) -> None:
        """Commit one complete gesture on latest Session, then clear preview.

        Out-of-axis release uses the last valid vertex. Width/mode are captured
        on press; invalid/closed input is shown without committing. Right-button
        release restores markers without submitting.
        """
        if event.button == MouseButton.RIGHT and self._hide_points:
            self._hide_points = False
            self._render()
            return
        if event.button != MouseButton.LEFT or not self._vertices:
            return
        point = self._point(event)
        if point is not None:
            self._vertices.append(point)
        payload = BrushStroke(
            tuple(self._vertices), self._gesture_width, self._gesture_mode
        )
        self._vertices.clear()
        self._render_pointer()
        self._execute(
            lambda: self._context.plugin.stroke.execute(self._context.session, payload)
        )

    def get_result(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Synchronously derive sorted native device/GHz points from exact state.

        Never read preview cache or controls; propagate numerical failures.
        """
        result = analyze_twotone_pick(
            self._context.plugin.inputs, self._context.session.snapshot()
        )
        return result.dev_values, result.freqs

    def quiesce(self) -> None:
        """Idempotently detach/invalidate, stop debounce and join owned runner.

        Unsubscribe and discard late completions without closing Session.
        External injected submitter cleanup remains its caller's responsibility.
        """
        self._scope.close()

    def _quiesce_runner(self) -> None:
        if self._runner is None:
            return
        self._runner.stop_accepting()
        if not self._runner.quiesce():
            raise RuntimeError("TwoTone preview runner did not quiesce")

    def teardown(self) -> None:
        """Idempotently quiesce presentation without cancelling domain input."""
        self.quiesce()

    def _slider(
        self, name: str, action: str, lower: int, upper: int
    ) -> QtWidgets.QSlider:
        control = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        control.setRange(lower, upper)
        self.add_labelled(name, action, control)
        return control

    def _combo(
        self, name: str, action: str, choices: tuple[str, ...]
    ) -> QtWidgets.QComboBox:
        control = QtWidgets.QComboBox()
        control.addItems(list(choices))
        self.add_labelled(name, action, control)
        return control

    def _button(
        self, name: str, action: str, operation: Callable[[], object]
    ) -> QtWidgets.QPushButton:
        control = QtWidgets.QPushButton(name)
        control.setObjectName(picker_object_name(action))
        self._scope.connect(control.clicked, lambda: self._execute(operation))
        self.controls_layout.addWidget(control)
        return control

    def _input_open(self) -> bool:
        if self._scope.closed:
            return False
        try:
            self._context.session.ensure_input_open()
        except FailedPreconditionError:
            self._timer.stop()
            self._disable_input()
            return False
        return True

    def _disable_input(self) -> None:
        self._generation += 1
        self._view = None
        self._last_detection = None
        self._pending_params = None
        self._vertices.clear()
        for control in self.findChildren(QtWidgets.QWidget):
            if control is not self.canvas:
                control.setEnabled(False)

    def _execute(self, operation: Callable[[], object]) -> None:
        if not self._input_open():
            return
        try:
            operation()
        except (InvalidInputError, FailedPreconditionError) as exc:
            self._reproject_controls()
            self._status.setText(str(exc))
        except Exception as exc:
            # Isolate Qt callbacks; committed state and visible failure survive.
            logger.exception("TwoTone control failed")
            self._reproject_controls()
            self._status.setText(str(exc))

    def _reproject_controls(self) -> None:
        state = self._context.session.snapshot()
        self._parameters.project(state.params, self._last_detection)
        with QtCore.QSignalBlocker(self._width), QtCore.QSignalBlocker(self._mode):
            self._width.setValue(round(state.width * 1000))
            self._mode.setCurrentText("Select" if state.mode == "select" else "Erase")
        self._undo.setEnabled(self._context.session.can_undo())

    def _show_committed(self) -> None:
        if not self._input_open():
            return
        state = self._context.session.snapshot()
        analysis_changed = not _same_analysis(state, self._observed)
        if analysis_changed:
            self._previous = self._observed
        self._observed = state
        cancelled_settings = self._pending_params is not None
        self._pending_params = None
        self._reproject_controls()
        if not analysis_changed and not cancelled_settings and self._view is not None:
            self._view = replace(self._view, state=state)
            self._render()
        else:
            self.update_points()

    def _submit_owned(
        self,
        compute: Callable[[], TwoTonePickView],
        on_done: Callable[[TwoTonePickView], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None:
        if self._runner is None:
            raise RuntimeError("owned TwoTone preview runner is unavailable")
        self._runner.submit(compute, on_done=on_done, on_error=on_error)

    def _start_preview(self) -> None:
        if not self._input_open():
            return
        generation = self._generation
        state = self._context.session.snapshot()
        previous = deepcopy(self._previous)
        inputs = self._context.plugin.inputs
        params = self._pending_params
        last_detection = self._last_detection

        def compute() -> TwoTonePickView:
            if params is None:
                return _project_preview(inputs, state, previous, last_detection)
            proposal = set_twotone_settings(inputs, state, params)
            return _project_preview(inputs, proposal, state, last_detection)

        def done(view: TwoTonePickView) -> None:
            if generation != self._generation or not self._input_open():
                return
            if params is None:
                self._accept_preview(view)
            else:
                self._commit_settings(params, view)

        def error(exc: BackgroundError) -> None:
            if generation != self._generation or not self._input_open():
                return
            if params is not None:
                self._reject_settings(exc)
            else:
                self._view = None
                self._render_pending()
                self._status.setText(str(exc))

        try:
            self._submit_preview(
                compute,
                self._scope.callback(done),
                self._scope.callback(error),
            )
        except Exception as exc:
            # Submission itself is a preview failure, not a domain mutation.
            logger.exception("TwoTone preview submission failed")
            error(exc)

    def _commit_settings(
        self, params: TwoToneDetectorParams, view: TwoTonePickView
    ) -> None:
        self._pending_params = None

        def commit() -> None:
            self._context.plugin.set_settings.execute(self._context.session, params)
            if not self._input_open():
                return
            # The subscriber schedules a refresh. This exact view already passed
            # projection against the same before-image, so reuse it instead.
            self._timer.stop()
            self._accept_preview(view)

        self._execute(commit)

    def _accept_preview(self, view: TwoTonePickView) -> None:
        self._view = view
        self._last_detection = view.detection
        self._display_panel.project(view.detection)
        self._reproject_controls()
        self._render()
        self._show_status(view)
        self._finish.setEnabled(True)

    def _show_status(self, view: TwoTonePickView | None) -> None:
        lines = [self._settings_error] if self._settings_error else []
        if view is not None:
            lines.extend(
                (
                    f"Points: {view.result.dev_values.size} · Hidden: {view.hidden_points}",
                    f"Erased cells: {view.erased_cells}",
                    _source_status(1, view.detection.source1),
                    _source_status(2, view.detection.source2),
                )
            )
        self._status.setText("\n".join(lines))

    def _render(self) -> None:
        if not self._input_open():
            return
        if self._view is None:
            self._render_pending()
            return
        self._plot.show_state(
            self._view, self._display_panel.options(show_points=not self._hide_points)
        )
        self.redraw()

    def _render_pending(self) -> None:
        self._plot.show_pending(
            self._observed,
            self._display_panel.options(show_points=not self._hide_points),
            detection=self._last_detection,
        )
        self.redraw()

    def _point(self, event: MouseEvent) -> BrushPoint | None:
        if (
            event.inaxes is not self.figure.axes[0]
            or event.xdata is None
            or event.ydata is None
        ):
            return None
        if not np.isfinite(event.xdata) or not np.isfinite(event.ydata):
            return None
        return BrushPoint(float(event.xdata), float(event.ydata))

    def _render_pointer(self) -> None:
        self._plot.show_pointer(self._vertices, self._gesture_width)
        self.redraw()

    def _request_finish(self) -> None:
        if (
            self._input_open()
            and self._pending_params is None
            and self._view is not None
        ):
            self.finished.emit()


def _project_preview(
    inputs: TwoToneInputs,
    state: TwoTonePickState,
    previous: TwoTonePickState | None,
    last_detection: TwoToneDetection | None,
) -> TwoTonePickView:
    before = previous if previous is not None else state.last_change
    # A caller outside the panel can commit params without a detector check.
    # Preserve comparison with a valid before-image; if it fails, compare only
    # the masks at the current params so Undo or a correction can still settle.
    can_retry = (
        before is not None
        and before.params != state.params
        and (last_detection is None or before.params != last_detection.params)
    )
    try:
        return project_twotone_pick(inputs, state, previous=previous)
    except ValueError:
        if before is None or not can_retry:
            raise
        return project_twotone_pick(
            inputs, state, previous=replace(state, mask=before.mask, last_change=None)
        )


def _source_status(number: int, source: SourceDetection) -> str:
    def value(number: float) -> str:
        return f"{number:.3g}" if np.isfinite(number) else "—"

    return (
        f"Source {number} (σ):\n"
        f"Threshold {value(source.threshold)} · Prominence {value(source.prominence)}\n"
        f"Noise {value(source.noise_level)}"
    )


def _same_analysis(first: TwoTonePickState, second: TwoTonePickState) -> bool:
    if not (np.array_equal(first.mask, second.mask) and first.params == second.params):
        return False
    a, b = first.last_change, second.last_change
    if a is None or b is None:
        return a is b
    return (
        np.array_equal(a.mask, b.mask)
        and a.params == b.params
        and a.vertices == b.vertices
        and a.width == b.width
    )
