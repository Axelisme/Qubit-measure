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
    apply_mask_stroke,
)
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickView,
    analyze_twotone_pick,
    project_twotone_detection,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    SourceDetection,
    SourcePoints,
    TwoToneDetectorParams,
    frequency_step_mhz,
)
from zcu_tools.gui.app.fluxdep.interactive import TwoTonePickContext
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.palette import (
    TWOTONE_ERASE_COLOR,
    TWOTONE_SELECT_COLOR,
)
from zcu_tools.plotting.fluxdep.twotone import (
    TwoToneBackground,
    TwoTonePickDisplay,
    TwoTonePickPlot,
    twotone_background,
)

from ._twotone_display import DetectionTab, TwoToneDisplayPanel
from ._twotone_keys import SpectrumKeys
from ._twotone_navigation import NavigationTool, SpectrumView, control_held
from ._twotone_parameters import ParameterGroup, TwoToneParameterFields
from ._twotone_preview import (
    TwoTonePreviewCache,
    TwoTonePreviewRequest,
    TwoTonePreviewResults,
    TwoToneStage,
)
from .base import picker_object_name

logger = logging.getLogger(__name__)
_WIDTH_STEP = 2
_PARAMETER_GROUPS: tuple[ParameterGroup, ...] = (
    "signal",
    "source1",
    "source2",
    "merge",
)

TwoTonePreviewSubmitter = Callable[
    [
        TwoTonePreviewRequest,
        Callable[[TwoTonePreviewResults], None],
        Callable[[BackgroundError], None],
    ],
    None,
]


class FindPointsWidget(QtWidgets.QWidget):
    """Edit an app-owned TwoTone selection in a dockable spectrum editor.

    Session is the sole authoritative state. Worker results are only derived
    views. The finished signal asks the host to publish the committed points
    after the visible page has settled. The host must tear down the editor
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
        self._preview = TwoTonePreviewCache()
        self._pending: TwoTonePreviewRequest | None = None
        self._ready = False
        self._magnitude: NDArray[np.float32] | None = None
        self._input_error: str | None = None
        self._observed = context.session.snapshot()
        self._vertices: list[BrushPoint] = []
        self._tentative_mask: NDArray[np.bool_] | None = None
        self._gesture_width = 0.0
        self._gesture_mode: BrushMode = "erase"
        self._hide_points = False
        self._hover_pixel: tuple[float, float] | None = None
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
        self._reproject_toolbar()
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
        dock = QtWidgets.QDockWidget("Detection", window)
        dock.setObjectName(picker_object_name("detection"))
        dock.setFeatures(
            dock.DockWidgetFeature.DockWidgetMovable
            | dock.DockWidgetFeature.DockWidgetFloatable
        )
        self._tabs = self._build_tabs(dock)
        dock.setWidget(self._tabs)
        window.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        window.resizeDocks([dock], [350], QtCore.Qt.Orientation.Horizontal)
        self._scope.add_cleanup(lambda: _close_detection(dock))
        window.addToolBar(self._build_toolbar())
        bar = QtWidgets.QStatusBar(window)
        window.setStatusBar(bar)
        self._build_status(bar)
        self._scope.connect(self._tabs.currentChanged, self._tab_changed)

    def _build_tabs(self, dock: QtWidgets.QDockWidget) -> QtWidgets.QTabWidget:
        inputs = self._context.plugin.inputs
        freqs = inputs.spectrum.freqs
        self._span_mhz = 1000.0 * abs(float(freqs[-1] - freqs[0]))
        self._parameters = TwoToneParameterFields(
            self._scope,
            self._commit_settings,
            self._show_input_error,
            frequency_step_mhz(inputs),
            self._reset_parameters,
            execute=self._execute,
        )
        self._display_panel = TwoToneDisplayPanel(
            self._scope,
            self._render,
            self.update_points,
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
                str(index + 1),
                "",
                lambda index=index: tabs.setCurrentIndex(index),
                editor_wide=True,
                floating_host=dock,
            )
        tabs.setCurrentIndex(DetectionTab.DISPLAY)
        self._keys.hint("1–4", "Signal, Source 1, Source 2, Display")
        self._keys.bind(
            "V",
            "Switch background on Signal or Display",
            self._cycle_background,
            editor_wide=True,
            floating_host=dock,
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
        reset = self._action_button("Reset view (Home)", "reset_view", self._reset_view)
        _tint_selected_tool(self._erase, TWOTONE_ERASE_COLOR)
        _tint_selected_tool(self._select, TWOTONE_SELECT_COLOR)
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
        self._undo = self._action_button("Undo (Ctrl+Z)", "undo", self._undo_edit)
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
        self._keys.bind("[", "", lambda: self._step_width(-1))
        self._keys.bind("]", "", lambda: self._step_width(1))
        self._keys.hint("[ / ] or Ctrl+wheel", "Change brush width")
        for button in (self._undo, erase_all, restore_all, keys):
            toolbar.addWidget(button)
        return toolbar

    def _add_width(self, toolbar: QtWidgets.QToolBar) -> None:
        self._width_label = QtWidgets.QLabel("Width")
        self._width = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._width.setObjectName(picker_object_name("brush_width"))
        self._width.setAccessibleName("Brush width")
        self._width.setToolTip("Brush radius. Ctrl+wheel or [ and ] over the spectrum.")
        # A normalized radius of 2 already covers the full grid from any grid cell.
        self._width.setRange(0, 2000)
        self._width.setFixedWidth(110)
        self._width_value = QtWidgets.QLabel()
        self._width_value.setObjectName(picker_object_name("brush_radius"))
        self._width_label.setBuddy(self._width)
        for widget in (self._width_label, self._width, self._width_value):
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
            connect("figure_leave_event", callback(self._leave_canvas)),
            connect("button_release_event", callback(self._release)),
            connect("scroll_event", callback(self._scroll)),
        ):
            self._scope.add_cleanup(
                lambda connection=connection: self._canvas.mpl_disconnect(connection)
            )
        self._scope.install_event_filter(self._canvas, self._check_mouse_capture)

    def _fit_layout(self, _event: Event) -> None:
        self._figure.tight_layout()
        self._render_cursor()

    def _tab_changed(self, index: int) -> None:
        brush_enabled = index != DetectionTab.SIGNAL
        for control in (
            self._erase,
            self._select,
            self._width_label,
            self._width,
            self._width_value,
        ):
            control.setEnabled(brush_enabled)
        if not brush_enabled:
            self._discard_stroke()
        self.update_points()

    def _cycle_background(self) -> None:
        if self._tabs.currentIndex() in (DetectionTab.SIGNAL, DetectionTab.DISPLAY):
            self._display_panel.cycle_background()

    def _choose_navigation(self, tool: NavigationTool) -> None:
        self._navigation_tool = tool
        self._discard_stroke()
        self._render()

    def _reset_view(self) -> None:
        self._spectrum_view.reset()
        self._render_cursor()

    def _undo_edit(self) -> None:
        self._discard_stroke()
        self._context.session.undo()

    def _set_mode(self, mode: BrushMode) -> None:
        self._navigation_tool = None
        self._spectrum_view.cancel_drag()
        context = self._context
        context.plugin.set_tool.execute(context.session, BrushTool(mode=mode))

    def _step_width(self, steps: int) -> None:
        if self._width.isEnabled():
            self._width.setValue(self._width.value() + steps * _WIDTH_STEP)

    def _change_width(self, value: int) -> None:
        context = self._context
        self._execute(
            lambda: context.plugin.set_tool.execute(
                context.session, BrushTool(width=value / 1000)
            )
        )

    def update_points(self) -> None:
        """Refresh the visible page, debouncing only the work it is missing.

        Superseded requests cannot update controls or draw points. While this
        page is pending, Finish is unavailable. This update never edits Session.
        """
        if not self._input_open():
            return
        params = self._observed.params
        current = self._preview.current(params)
        stages = self._missing_stages(current)
        self._input_error = None
        if not stages:
            self._cancel_preview()
        else:
            request = TwoTonePreviewRequest(self._context.plugin.inputs, params, stages)
            if self._pending is None or request.supersedes(self._pending):
                self._generation += 1
                self._pending = request
                self._timer.start()
        self._ready = not stages
        self._finish.setEnabled(self._ready)
        self._project_page(current)
        self._show_status()

    def _missing_stages(
        self, current: TwoTonePreviewResults
    ) -> frozenset[TwoToneStage]:
        stages: set[TwoToneStage] = set()
        tab = self._tab()
        if tab == DetectionTab.DISPLAY:
            return frozenset(("merged",)) if current.merged is None else frozenset()
        kind = self._display_options().signal
        if kind != "mag" and current.signal is None:
            stages.add("signal")
        if kind == "S" and current.scan is None:
            stages.add("scan")
        if tab == DetectionTab.SOURCE1 and current.source1 is None:
            stages.add("source1")
        if tab == DetectionTab.SOURCE2 and current.source2 is None:
            stages.add("source2")
        return frozenset(stages)

    def _cancel_preview(self) -> None:
        if self._pending is not None:
            self._generation += 1
            self._pending = None
            self._timer.stop()

    def _commit_histogram_threshold(
        self, source: Literal[1, 2], threshold: float
    ) -> None:
        def commit() -> None:
            try:
                self._parameters.set_threshold(source, threshold)
            except ValueError as exc:
                self._show_input_error(ValueError(f"Threshold (σ): {exc}"))

        self._execute(commit)

    def _commit_settings(self, params: TwoToneDetectorParams) -> None:
        if not self._input_open():
            return
        if params == self._observed.params:
            self._input_error = None
            self._project_page(self._preview.current(params))
            self._show_status()
            return
        self._context.plugin.set_settings.execute(self._context.session, params)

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
                # ADR-0067: A Session subscriber can retire the editor during the commit.
                if (
                    not self._input_open()
                    or context.session.snapshot().params != params
                ):
                    return
            self._parameters.clear_rejections(group)
            self._input_error = None
            if group in ("source1", "source2"):
                self._display_panel.reset_source_range(
                    "z" if group == "source1" else "S"
                )
            self._project_page(self._preview.current(self._observed.params))
            self._show_status()

        self._execute(reset)

    def _show_input_error(self, exc: Exception) -> None:
        if not self._input_open():
            return
        self._input_error = str(exc)
        self._project_page(self._preview.current(self._observed.params))
        self._show_status()

    def preview_view(self) -> TwoTonePickView | None:
        """Return a detached full view when merged results match committed settings.

        Return None when merge is outstanding or unavailable, or when input is
        closed or detached. Refilter the current selection without detection.
        """
        if not self._input_open():
            return None
        state = self._observed
        detection = self._preview.current(state.params).merged
        if detection is None:
            return None
        return project_twotone_detection(deepcopy(detection), state)

    def _scroll(self, event: MouseEvent) -> None:
        if not self._input_open() or self._point(event) is None:
            return
        self._track_pointer(event)
        if control_held(event):
            self._step_width(int(event.step))
        elif not self._vertices:
            self._spectrum_view.zoom_at_pointer(event)
        self._render_cursor()

    def _press(self, event: MouseEvent) -> None:
        if not self._input_open():
            return
        point = self._point(event)
        if point is None:
            return
        self._track_pointer(event)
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
            self._render_cursor()
            return
        state = self._context.session.snapshot()
        self._gesture_width, self._gesture_mode = state.width, state.mode
        # ADR-0067: The detached mask is for drawing only, never for a commit.
        self._tentative_mask = state.mask
        self._vertices = [point]
        self._paint_tentative((point,))
        self._render()

    def _move(self, event: MouseEvent) -> None:
        if not self._input_open():
            return
        self._track_pointer(event)
        if self._spectrum_view.move_drag(event):
            self._render_cursor()
            return
        point = self._point(event)
        if self._vertices and point is not None and point != self._vertices[-1]:
            self._paint_tentative((self._vertices[-1], point))
            self._vertices.append(point)
            self._render()
        else:
            self._render_cursor()

    def _track_pointer(self, event: MouseEvent) -> None:
        # Remember display pixels, not a data point that could move under zoom.
        self._hover_pixel = (event.x, self._figure.bbox.height - event.y)

    def _leave_canvas(self, _event: Event) -> None:
        self._hover_pixel = None
        self._render_cursor()

    def _check_mouse_capture(
        self, _watched: QtCore.QObject | None, event: QtCore.QEvent | None
    ) -> bool:
        if event is not None and event.type() in (
            QtCore.QEvent.Type.UngrabMouse,
            QtCore.QEvent.Type.Hide,
        ):
            self._hover_pixel = None
            self._hide_points = False
            self._discard_stroke()
            self._render()
        return False

    def _paint_tentative(self, segment: tuple[BrushPoint, ...]) -> None:
        mask = self._tentative_mask
        if mask is None:
            return
        spectrum = self._context.plugin.inputs.spectrum
        try:
            apply_mask_stroke(
                spectrum.dev_values,
                spectrum.freqs,
                mask,
                segment,
                self._gesture_width,
                select=self._gesture_mode == "select",
            )
        except ValueError:
            # Keep the last valid preview; release validates the whole stroke.
            return

    def _discard_stroke(self) -> None:
        self._tentative_mask = None
        self._vertices.clear()

    def _release(self, event: MouseEvent) -> None:
        if not self._input_open():
            return
        self._track_pointer(event)
        # An out-of-axis release commits the stroke through its last valid vertex.
        if event.button == MouseButton.RIGHT and self._hide_points:
            self._hide_points = False
            self._render()
            return
        if self._spectrum_view.finish_drag(event):
            self._render_cursor()
            return
        if event.button != MouseButton.LEFT or not self._vertices:
            self._render_cursor()
            return
        point = self._point(event)
        if point is not None and point != self._vertices[-1]:
            self._vertices.append(point)
        payload = BrushStroke(
            tuple(self._vertices), self._gesture_width, self._gesture_mode
        )
        self._discard_stroke()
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
        self._cancel_preview()
        self._ready = False
        self._discard_stroke()
        self._hover_pixel = None
        self._render_cursor()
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

    def _reproject_toolbar(self) -> None:
        state = self._observed
        with QtCore.QSignalBlocker(self._width):
            visible = min(state.width, self._width.maximum() / 1000)
            self._width.setValue(round(visible * 1000))
        if self._navigation_tool is None:
            (self._select if state.mode == "select" else self._erase).setChecked(True)
        self._width_value.setText(f"{state.width * self._span_mhz:.3g} MHz")
        self._undo.setEnabled(self._context.session.can_undo())

    def _show_committed(self) -> None:
        if not self._input_open():
            return
        state = self._context.session.snapshot()
        params_changed = state.params != self._observed.params
        if params_changed:
            self._display_panel.cancel_pending_resets()
        if params_changed or not np.array_equal(state.mask, self._observed.mask):
            self._discard_stroke()
        self._observed = state
        self._reproject_toolbar()
        if params_changed:
            self.update_points()
        else:
            self._render()
            self._show_status()

    def _submit_owned(
        self,
        compute: TwoTonePreviewRequest,
        on_done: Callable[[TwoTonePreviewResults], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None:
        if self._runner is None:
            raise RuntimeError("owned TwoTone preview runner is unavailable")
        self._runner.submit(compute, on_done=on_done, on_error=on_error)

    def _start_preview(self) -> None:
        if not self._input_open():
            return
        generation, request = self._generation, self._pending
        if request is None:
            return

        def done(result: TwoTonePreviewResults) -> None:
            if generation == self._generation and self._input_open():
                self._pending = None
                self._preview.accept(request.params, result)
                self._ready = True
                self._finish.setEnabled(True)
                self._project_page(self._preview.current(self._observed.params))
                self._show_status()

        def error(exc: BackgroundError) -> None:
            if generation == self._generation and self._input_open():
                self._pending = None
                self._input_error = str(exc)
                self._show_status()

        try:
            self._submit_preview(
                request,
                self._scope.callback(done),
                self._scope.callback(error),
            )
        except Exception as exc:
            # Submission itself is a preview failure, not a domain mutation.
            logger.exception("TwoTone preview submission failed")
            error(exc)

    def _project_page(self, current: TwoTonePreviewResults) -> None:
        tab = self._tab()
        self._parameters.project(self._observed.params, _PARAMETER_GROUPS[tab], current)
        kind = self._display_options().signal
        first, second = self._page_sources(current)
        source = {"z": first, "S": second, "mag": None}[kind]
        self._display_panel.project(tab, kind, self._background(kind, current), source)
        self._render()

    def _show_status(self) -> None:
        message = self._input_error or self._parameters.rejection_message(
            _PARAMETER_GROUPS[self._tab()]
        )
        if message:
            self._set_status(message)
        elif not self._ready:
            self._set_status("Calculating…")
        else:
            state = self._observed
            current = self._preview.current(state.params)
            sources = self._page_sources(current)
            point_sets = self._page_points(current, *sources)
            erased = int(state.mask.size - np.count_nonzero(state.mask))
            parts, kept, hidden = [], 0, 0
            for number, (source, points) in enumerate(
                zip(sources, point_sets, strict=True), start=1
            ):
                if source is not None and points is not None:
                    selected = int(
                        np.count_nonzero(state.mask[points.trace, points.freq_index])
                    )
                    kept += selected
                    hidden += points.trace.size - selected
                    parts.append(_source_status(number, source))
            parts.insert(
                0, f"Points: {kept} · Hidden: {hidden} · Erased cells: {erased}"
            )
            self._set_status("  |  ".join(parts))

    def _set_status(self, message: str) -> None:
        self._status.setText(message)
        self._status.setToolTip(message)

    def _render(self) -> None:
        if not self._input_open():
            return
        display = self._display_options()
        state = self._observed
        current = self._preview.current(state.params)
        values = self._background(display.signal, current)
        if values is None and not self._ready:
            signal, scan = self._preview.previous_background()
            values = self._background(
                display.signal, TwoTonePreviewResults(signal=signal, scan=scan)
            )
        points = (
            self._page_points(current, *self._page_sources(current))
            if self._ready
            else (None, None)
        )
        if self._tentative_mask is not None:
            state = replace(state, mask=self._tentative_mask)
        self._plot.show_page(state, display, values, points)
        self._render_cursor()

    def _background(
        self, kind: TwoToneBackground, current: TwoTonePreviewResults
    ) -> NDArray[np.float32] | None:
        match kind:
            case "mag":
                if self._magnitude is None:
                    self._magnitude = twotone_background(
                        self._context.plugin.inputs, "mag"
                    )
                return self._magnitude
            case "z":
                return current.signal.z_magnitude if current.signal else None
            case "S":
                return current.scan.score if current.scan else None

    def _page_sources(
        self, current: TwoTonePreviewResults
    ) -> tuple[SourceDetection | None, SourceDetection | None]:
        match self._tab():
            case DetectionTab.DISPLAY if current.merged is not None:
                return current.merged.source1, current.merged.source2
            case DetectionTab.SOURCE1:
                return current.source1, None
            case DetectionTab.SOURCE2:
                return None, current.source2
            case _:
                return None, None

    def _page_points(
        self,
        current: TwoTonePreviewResults,
        first: SourceDetection | None,
        second: SourceDetection | None,
    ) -> tuple[SourcePoints | None, SourcePoints | None]:
        match self._tab():
            case DetectionTab.SOURCE1:
                return current.source1_candidates, None
            case DetectionTab.SOURCE2:
                return None, current.source2_candidates
            case _:
                return (
                    first.points if first else None,
                    second.points if second else None,
                )

    def _tab(self) -> DetectionTab:
        return DetectionTab(self._tabs.currentIndex())

    def _display_options(self) -> TwoTonePickDisplay:
        return self._display_panel.options(self._tab(), hide_points=self._hide_points)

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

    def _render_cursor(self) -> None:
        point = self._cursor_point()
        self._plot.show_cursor(point, self._observed.width, self._observed.mode)
        self._canvas.draw_idle()

    def _cursor_point(self) -> BrushPoint | None:
        if (
            self._hover_pixel is None
            or self._navigation_tool is not None
            or self._tabs.currentIndex() == DetectionTab.SIGNAL
        ):
            return None
        axes = self._figure.axes[0]
        x, top = self._hover_pixel
        y = self._figure.bbox.height - top
        if not axes.bbox.contains(x, y):
            return None
        device, frequency = axes.transData.inverted().transform((x, y))
        return BrushPoint(float(device), float(frequency))

    def _request_finish(self) -> None:
        if self._input_open() and self._ready:
            self._discard_stroke()
            self._render()
            self.finished.emit()


def _tint_selected_tool(button: QtWidgets.QPushButton, color: str) -> None:
    red, green, blue, _ = QtGui.QColor(color).getRgb()
    button.setStyleSheet(
        "QPushButton:checked:enabled {"
        f" background-color: rgba({red}, {green}, {blue}, 70);"
        f" border: 1px solid {color}; border-radius: 3px; }}"
    )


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
