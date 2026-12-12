"""Qt detector and brush controls with generation-checked TwoTone projections."""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from typing import Literal

import numpy as np
from matplotlib.backend_bases import Event, MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PyQt6.QtCore import pyqtSignal as Signal
from qtpy import QtCore, QtGui, QtWidgets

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
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    SourceDetection,
    TwoToneDetection,
    TwoToneDetectorParams,
)
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.twotone import TwoTonePickDisplay, TwoTonePickPlot

from ._twotone_display import DetectionTab, TwoToneDisplayPanel
from ._twotone_keys import SpectrumKeys
from ._twotone_navigation import NavigationTool, SpectrumView, control_held
from ._twotone_parameters import ParameterGroup, TwoToneParameterFields
from .base import picker_object_name

logger = logging.getLogger(__name__)

TwoTonePreviewSubmitter = Callable[
    [
        Callable[[], TwoTonePickView],
        Callable[[TwoTonePickView], None],
        Callable[[BackgroundError], None],
    ],
    None,
]


class FindPointsWidget(QtWidgets.QWidget):
    """Edit an app-owned TwoTone selection in a dockable spectrum editor.

    Session is the sole authoritative state. Worker results are only derived
    views. The finished signal asks the host to publish the committed points
    after the latest view has settled. The host must tear down the editor
    before removing it, but may keep its Session open.
    """

    finished = Signal()

    def __init__(
        self,
        context: TwoTonePickContext,
        *,
        submit_preview: TwoTonePreviewSubmitter | None = None,
    ) -> None:
        """Attach open context and start an 80ms-debounced derived preview.

        None creates an owned BackgroundRunner. An injected submit_preview must
        deliver on owner and its caller owns external worker cleanup. Controls
        use shared Actions/Undo. Detector edits are validated and committed
        before the next projection. Rejection restores committed controls
        without changing Undo. Closed context raises FailedPreconditionError.
        No spectrum ownership or domain cancellation is transferred.
        """
        context.session.ensure_input_open()
        super().__init__()
        self._scope = LifetimeScope(self)
        self._context = context
        self._generation = 0
        self._view: TwoTonePickView | None = None
        self._last_detection: TwoToneDetection | None = None
        self._input_error: str | None = None
        self._observed = context.session.snapshot()
        self._vertices: list[BrushPoint] = []
        self._gesture_width = 0.0
        self._gesture_mode: BrushMode = "erase"
        self._hide_points = False
        self._navigation_tool: NavigationTool | None = None
        self._figure = Figure(figsize=(8, 5))
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setObjectName(picker_object_name("spectrum"))
        self._plot = TwoTonePickPlot(
            self._figure, context.plugin.inputs, annotated=False
        )
        self._spectrum_view = SpectrumView(self._figure)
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
        self._build_shell()
        self._scope.add_cleanup(self._disable_input)
        self._scope.add_cleanup(
            context.session.subscribe(self._scope.callback(self._show_committed))
        )
        self._reproject_controls()
        self.update_points()

    def _build_shell(self) -> None:
        window = QtWidgets.QMainWindow(self)
        window.setWindowFlags(QtCore.Qt.WindowType.Widget)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(window)
        window.setCentralWidget(self._canvas)
        self.setFocusProxy(self._canvas)
        self._keys = SpectrumKeys(self._scope, self, self._canvas)
        self._connect_canvas()
        self._tabs = self._build_tabs()
        dock = QtWidgets.QDockWidget("Detection", window)
        dock.setObjectName(picker_object_name("detection"))
        dock.setFeatures(
            dock.DockWidgetFeature.DockWidgetMovable
            | dock.DockWidgetFeature.DockWidgetFloatable
        )
        dock.setWidget(self._tabs)
        window.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        window.resizeDocks([dock], [350], QtCore.Qt.Orientation.Horizontal)
        self._scope.add_cleanup(lambda: _close_detection(dock))
        window.addToolBar(self._build_toolbar())
        bar = QtWidgets.QStatusBar(window)
        window.setStatusBar(bar)
        self._build_status(bar)
        self._scope.connect(self._tabs.currentChanged, self._tab_changed)

    def _build_tabs(self) -> QtWidgets.QTabWidget:
        freqs = self._context.plugin.inputs.spectrum.freqs
        self._span_mhz = 1000.0 * abs(float(freqs[-1] - freqs[0]))
        self._parameters = TwoToneParameterFields(
            self._scope,
            self._commit_settings,
            self._show_input_error,
            self._span_mhz / (freqs.size - 1),
            self._reset_parameters,
        )
        self._display_panel = TwoToneDisplayPanel(
            self._scope,
            self._context.plugin.inputs,
            self._render,
            self._commit_histogram_threshold,
        )
        tabs = QtWidgets.QTabWidget()
        tabs.setObjectName(picker_object_name("detection_tabs"))
        for name, sections in (
            (
                "Signal",
                (
                    self._display_panel.signal_background,
                    self._display_panel.signal_histogram,
                    self._parameters.signal,
                ),
            ),
            (
                "Source 1",
                (self._display_panel.source1_histogram, self._parameters.source1),
            ),
            (
                "Source 2",
                (self._display_panel.source2_histogram, self._parameters.source2),
            ),
            ("Display", (self._display_panel, self._parameters.merge)),
        ):
            page = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(page)
            for section in sections:
                layout.addWidget(section)
            layout.addStretch()
            index = tabs.addTab(page, name)
            self._keys.bind(
                str(index + 1), "", lambda index=index: tabs.setCurrentIndex(index)
            )
        tabs.setCurrentIndex(DetectionTab.DISPLAY)
        self._keys.hint("1–4", "Signal, Source 1, Source 2, Display")
        self._keys.bind(
            "V", "Switch background on Signal or Display", self._cycle_background
        )
        return tabs

    def _build_toolbar(self) -> QtWidgets.QToolBar:
        toolbar = QtWidgets.QToolBar("Tools")
        toolbar.setObjectName(picker_object_name("tools"))
        toolbar.setMovable(True)
        self._erase = self._action_button(
            "Erase (E)", "erase", lambda: self._set_mode("erase")
        )
        self._select = self._action_button(
            "Select (S)", "select", lambda: self._set_mode("select")
        )
        zoom = self._action_button(
            "Zoom (Z)", "zoom", lambda: self._choose_navigation("zoom")
        )
        pan = self._action_button(
            "Pan (P)", "pan", lambda: self._choose_navigation("pan")
        )
        reset = self._action_button(
            "Reset view (Home)", "reset_view", self._spectrum_view.reset
        )
        modes = QtWidgets.QButtonGroup(toolbar)
        for button in (self._erase, self._select, zoom, pan):
            button.setCheckable(True)
            modes.addButton(button)
            toolbar.addWidget(button)
        self._keys.bind("E", "Erase brush", self._erase.click)
        self._keys.bind("S", "Select brush", self._select.click)
        self._keys.bind("Z", "Zoom: drag a rectangle", zoom.click)
        self._keys.bind("P", "Pan: drag the view", pan.click)
        self._keys.bind("Home", "Reset to the whole spectrum", reset.click)
        toolbar.addWidget(reset)
        self._add_width(toolbar)

        context = self._context
        toolbar.addSeparator()
        self._undo = self._action_button("Undo (Ctrl+Z)", "undo", context.session.undo)
        erase_all = self._action_button(
            "Erase all",
            "erase_all",
            lambda: context.plugin.erase_all.execute(context.session, None),
        )
        restore_all = self._action_button(
            "Restore all",
            "restore_all",
            lambda: context.plugin.restore_all.execute(context.session, None),
        )
        keys = QtWidgets.QPushButton("Keys (F1)")
        keys.setObjectName(picker_object_name("keys"))
        keys.setCheckable(True)
        self._scope.connect(
            keys.toggled, lambda visible: self._keys.show(visible=visible)
        )
        self._keys.bind(
            "Ctrl+Z",
            "Undo a selection or parameter edit",
            self._undo.click,
            editor_wide=True,
        )
        self._keys.bind("F1", "Show or hide this list", keys.click, editor_wide=True)
        self._keys.hint("Left drag on spectrum", "Use the selected tool")
        self._keys.hint("Wheel", "Zoom about the pointer")
        self._keys.hint("Middle drag", "Pan the view")
        self._keys.hint("Ctrl+middle drag", "Zoom to a rectangle")
        self._keys.hint("Right button (hold)", "Hide points while held")
        self._keys.hint(
            "Left drag on histogram", "Adjust gray limits or a source threshold"
        )
        for button in (self._undo, erase_all, restore_all, keys):
            toolbar.addWidget(button)
        return toolbar

    def _add_width(self, toolbar: QtWidgets.QToolBar) -> None:
        label = QtWidgets.QLabel("Width")
        self._width = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._width.setObjectName(picker_object_name("brush_width"))
        self._width.setAccessibleName("Brush width")
        self._width.setRange(0, 100)
        self._width.setFixedWidth(110)
        self._width_value = QtWidgets.QLabel()
        self._width_value.setObjectName(picker_object_name("brush_radius"))
        label.setBuddy(self._width)
        for widget in (label, self._width, self._width_value):
            toolbar.addWidget(widget)
        self._scope.connect(self._width.valueChanged, self._change_width)

    def _build_status(self, bar: QtWidgets.QStatusBar) -> None:
        self._status = QtWidgets.QLabel()
        make_label_selectable(self._status)
        self._status.setObjectName(picker_object_name("status"))
        self._status.setAccessibleName("Status")
        self._status.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred
        )
        self._status.setStyleSheet("font-size: 12px;")
        self._finish = QtWidgets.QPushButton("Finish")
        self._finish.setObjectName(picker_object_name("finish"))
        self._scope.connect(self._finish.clicked, self._request_finish)
        bar.setSizeGripEnabled(False)
        bar.addWidget(self._status, 1)
        for widget in (
            self._display_panel.erased_area,
            self._display_panel.origin,
            self._finish,
        ):
            bar.addPermanentWidget(widget)

    def _connect_canvas(self) -> None:
        connect = self._canvas.mpl_connect
        callback = self._scope.callback
        for connection in (
            connect("resize_event", callback(self._fit_layout)),
            connect("button_press_event", callback(self._press)),
            connect("motion_notify_event", callback(self._move)),
            connect("button_release_event", callback(self._release)),
            connect("scroll_event", callback(self._scroll)),
        ):
            self._scope.add_cleanup(
                lambda connection=connection: self._canvas.mpl_disconnect(connection)
            )

    def _fit_layout(self, _event: Event) -> None:
        self._figure.tight_layout()

    def _tab_changed(self, index: int) -> None:
        brush_enabled = index != DetectionTab.SIGNAL
        for control in (self._erase, self._select, self._width):
            control.setEnabled(brush_enabled)
        if not brush_enabled:
            self._vertices.clear()
            self._render_pointer()
        self._render()

    def _cycle_background(self) -> None:
        if self._tabs.currentIndex() in (DetectionTab.SIGNAL, DetectionTab.DISPLAY):
            self._display_panel.cycle_background()

    def _choose_navigation(self, tool: NavigationTool) -> None:
        self._navigation_tool = tool
        if self._vertices:
            self._vertices.clear()
            self._render_pointer()

    def _set_mode(self, mode: BrushMode) -> None:
        self._navigation_tool = None
        self._spectrum_view.cancel_drag()
        context = self._context
        context.plugin.set_tool.execute(context.session, BrushTool(mode=mode))

    def _change_width(self, value: int) -> None:
        context = self._context
        self._execute(
            lambda: context.plugin.set_tool.execute(
                context.session, BrushTool(width=value / 1000)
            )
        )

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
        self._input_error = None
        self._finish.setEnabled(False)
        self._set_status("Calculating…")
        self._timer.start()

    def _commit_histogram_threshold(
        self, source: Literal[1, 2], threshold: float
    ) -> None:
        try:
            self._parameters.set_threshold(source, threshold)
        except ValueError as exc:
            self._show_input_error(ValueError(f"Threshold (σ): {exc}"))

    def _commit_settings(self, params: TwoToneDetectorParams) -> None:
        if not self._input_open():
            return
        if params == self._observed.params:
            self._reproject_controls()
            return
        self._execute(
            lambda: self._context.plugin.set_settings.execute(
                self._context.session, params
            )
        )

    def _reset_parameters(self, group: ParameterGroup) -> None:
        context = self._context
        defaults = context.plugin.default_params

        def reset() -> None:
            current = context.session.snapshot().params
            match group:
                case "signal":
                    params = replace(current, signal=defaults.signal)
                case "source1":
                    params = replace(current, source1=defaults.source1)
                case "source2":
                    params = replace(current, source2=defaults.source2)
                case "merge":
                    params = replace(current, merge=defaults.merge)
            if params != current:
                context.plugin.set_settings.execute(context.session, params)
            if group in ("source1", "source2"):
                self._display_panel.reset_source_range(
                    "z" if group == "source1" else "S",
                    wait_for_detection=self._view is None,
                )

        self._execute(reset)

    def _show_input_error(self, exc: Exception) -> None:
        if not self._input_open():
            return
        self._reproject_controls()
        self._input_error = str(exc)
        self._show_status(self._view)

    def preview_view(self) -> TwoTonePickView | None:
        """Return the detached committed view only when the latest work has settled.

        Return None while a projection is pending or when input is closed or
        detached. Never recompute inline.
        """
        if not self._input_open():
            return None
        return deepcopy(self._view)

    def _scroll(self, event: MouseEvent) -> None:
        if self._input_open() and not self._vertices and not control_held(event):
            self._spectrum_view.zoom_at_pointer(event)

    def _press(self, event: MouseEvent) -> None:
        if event.inaxes is not self._figure.axes[0] or not self._input_open():
            return
        if event.button == MouseButton.RIGHT:
            self._hide_points = True
            self._render()
            return
        if self._vertices or self._spectrum_view.start_drag(
            event, self._navigation_tool
        ):
            return
        if (
            event.button != MouseButton.LEFT
            or self._tabs.currentIndex() == DetectionTab.SIGNAL
        ):
            return
        point = self._point(event)
        if point is None:
            return
        state = self._context.session.snapshot()
        self._gesture_width, self._gesture_mode = state.width, state.mode
        self._vertices = [point]
        self._render_pointer()

    def _move(self, event: MouseEvent) -> None:
        if not self._input_open() or self._spectrum_view.move_drag(event):
            return
        if not self._vertices:
            return
        point = self._point(event)
        if point is not None:
            self._vertices.append(point)
            self._render_pointer()

    def _release(self, event: MouseEvent) -> None:
        # An out-of-axis release commits the stroke through its last valid vertex.
        if event.button == MouseButton.RIGHT and self._hide_points:
            self._hide_points = False
            self._render()
            return
        if self._spectrum_view.finish_drag(event):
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

    def closeEvent(self, a0: QtGui.QCloseEvent | None) -> None:
        """Retire the editor, including any floating Detection window."""
        self.teardown()
        super().closeEvent(a0)

    def _action_button(
        self, name: str, action: str, operation: Callable[[], object]
    ) -> QtWidgets.QPushButton:
        control = QtWidgets.QPushButton(name)
        control.setObjectName(picker_object_name(action))
        self._scope.connect(control.clicked, lambda: self._execute(operation))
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
        self._vertices.clear()
        self._spectrum_view.cancel_drag()
        self.setEnabled(False)

    def _execute(self, operation: Callable[[], object]) -> None:
        if not self._input_open():
            return
        try:
            operation()
        except (InvalidInputError, FailedPreconditionError) as exc:
            self._show_input_error(exc)
        except Exception as exc:
            # Isolate Qt callbacks; committed state and visible failure survive.
            logger.exception("TwoTone control failed")
            self._show_input_error(exc)

    def _reproject_controls(self) -> None:
        state = self._context.session.snapshot()
        self._parameters.project(state.params, self._last_detection)
        with QtCore.QSignalBlocker(self._width):
            self._width.setValue(round(state.width * 1000))
        if self._navigation_tool is None:
            (self._select if state.mode == "select" else self._erase).setChecked(True)
        self._width_value.setText(f"{state.width * self._span_mhz:.3g} MHz")
        self._undo.setEnabled(self._context.session.can_undo())

    def _show_committed(self) -> None:
        if not self._input_open():
            return
        state = self._context.session.snapshot()
        analysis_changed = not _same_analysis(state, self._observed)
        self._observed = state
        self._reproject_controls()
        if not analysis_changed and self._view is not None:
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
        inputs = self._context.plugin.inputs

        def compute() -> TwoTonePickView:
            return project_twotone_pick(inputs, state)

        def done(view: TwoTonePickView) -> None:
            if generation == self._generation and self._input_open():
                self._accept_preview(view)

        def error(exc: BackgroundError) -> None:
            if generation == self._generation and self._input_open():
                self._view = None
                self._render_pending()
                self._set_status(str(exc))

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

    def _accept_preview(self, view: TwoTonePickView) -> None:
        self._view = view
        self._last_detection = view.detection
        self._display_panel.project(view.detection)
        self._reproject_controls()
        self._render()
        self._show_status(view)
        self._finish.setEnabled(True)

    def _show_status(self, view: TwoTonePickView | None) -> None:
        if self._input_error:
            self._set_status(self._input_error)
        elif view is not None:
            self._set_status(
                f"Points: {view.result.dev_values.size} · Hidden: {view.hidden_points}"
                f" · Erased cells: {view.erased_cells}  |  "
                f"{_source_status(1, view.detection.source1)}  |  "
                f"{_source_status(2, view.detection.source2)}"
            )

    def _set_status(self, message: str) -> None:
        self._status.setText(message)
        self._status.setToolTip(message)

    def _render(self) -> None:
        if not self._input_open():
            return
        if self._view is None:
            self._render_pending()
            return
        self._plot.show_state(self._view, self._display_options())
        self._canvas.draw_idle()

    def _render_pending(self) -> None:
        self._plot.show_pending(
            self._observed,
            self._display_options(),
            detection=self._last_detection,
        )
        self._canvas.draw_idle()

    def _display_options(self) -> TwoTonePickDisplay:
        tab = DetectionTab(self._tabs.currentIndex())
        return self._display_panel.options(tab, hide_points=self._hide_points)

    def _point(self, event: MouseEvent) -> BrushPoint | None:
        if (
            event.inaxes is not self._figure.axes[0]
            or event.xdata is None
            or event.ydata is None
        ):
            return None
        if not np.isfinite(event.xdata) or not np.isfinite(event.ydata):
            return None
        return BrushPoint(float(event.xdata), float(event.ydata))

    def _render_pointer(self) -> None:
        self._plot.show_pointer(self._vertices, self._gesture_width)
        self._canvas.draw_idle()

    def _request_finish(self) -> None:
        if self._input_open() and self._view is not None:
            self.finished.emit()


def _close_detection(dock: QtWidgets.QDockWidget) -> None:
    # Closing a floating dock only hides it; also remove its top-level status.
    dock.close()
    if dock.isFloating():
        dock.setFloating(False)
    dock.hide()


def _source_status(number: int, source: SourceDetection) -> str:
    def value(number: float) -> str:
        return f"{number:.3g}" if np.isfinite(number) else "—"

    return (
        f"S{number}: threshold {value(source.threshold)}, "
        f"prominence {value(source.prominence)}, noise {value(source.noise_level)}"
    )


def _same_analysis(first: TwoTonePickState, second: TwoTonePickState) -> bool:
    return first.params == second.params and np.array_equal(first.mask, second.mask)
