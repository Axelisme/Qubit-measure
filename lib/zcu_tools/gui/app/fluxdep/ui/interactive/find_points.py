"""Qt detector and brush controls with generation-checked TwoTone projections."""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from matplotlib.backend_bases import Event, MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from qtpy import QtCore, QtGui, QtWidgets

from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.stroke import (
    BrushMode,
    BrushPoint,
    BrushStroke,
)
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickView,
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
from zcu_tools.gui.session.ports import BackgroundError
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.twotone import (
    TwoToneBackground,
    TwoTonePickDisplay,
    TwoTonePickPlot,
    twotone_background,
)

from ._brush_gesture import BrushGesture
from ._plot_layers import PlotLayers
from ._spectrum_keys import SpectrumKeys
from ._spectrum_toolbar import SpectrumToolActions, SpectrumToolbar
from ._spectrum_view import NavigationTool, SpectrumView, control_held
from ._twotone_display import DetectionTab, TwoToneDisplayPanel, TwoToneDisplaySettings
from ._twotone_parameters import ParameterGroup, TwoToneParameterFields
from ._twotone_preview import (
    TwoTonePreviewCache,
    TwoTonePreviewRequest,
    TwoTonePreviewResults,
    TwoToneStage,
)
from .base import picker_object_name

logger = logging.getLogger(__name__)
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


@dataclass(frozen=True)
class TwoToneViewSettings:
    """J3 presentation to restore for this spectrum, independent of picker state.

    tab is the active Detection tab. display contains background and overlay
    preferences. xlim and ylim are the visible native device/GHz axis limits.
    """

    tab: DetectionTab
    display: TwoToneDisplaySettings
    xlim: tuple[float, float]
    ylim: tuple[float, float]


class FindPointsWidget(QtWidgets.QWidget):
    """Edit an app-owned TwoTone selection in a dockable spectrum editor.

    Session is the sole authoritative editor state. Preview deliveries only
    change the view. The app owner publishes points independently. The host
    must tear down the editor before removing it and may keep Session open.
    """

    def __init__(
        self,
        context: TwoTonePickContext,
        *,
        submit_preview: TwoTonePreviewSubmitter | None = None,
        read_saved_points: Callable[[], NativePoints | None] | None = None,
    ) -> None:
        """Attach open context and start an 80ms-debounced derived preview.

        None borrows the context plugin's app executor; submit_preview can
        override it with a callable that delivers on the owner loop. The view
        never drains an executor. Controls use shared Actions and Undo; rejected
        detector edits do not change Undo. read_saved_points may supply the
        published device/GHz points applicable to the current Session inputs;
        a missing query or a None result leaves Display to merged detection.
        Closed input raises FailedPreconditionError.
        """
        context.session.ensure_input_open()
        super().__init__()
        self._scope = LifetimeScope(self)
        self._input_stopped = False
        self._page_active = True
        self._refresh_on_resume = False
        self._context = context
        self._read_saved_points = read_saved_points
        self._saved_points = (
            read_saved_points() if read_saved_points is not None else None
        )
        self._generation = 0
        self._preview = TwoTonePreviewCache()
        self._pending: TwoTonePreviewRequest | None = None
        self._ready = False
        self._magnitude: NDArray[np.float32] | None = None
        self._input_error: str | None = None
        self._observed = context.session.snapshot()
        self._gesture: BrushGesture | None = None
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
        self._submit_preview = (
            submit_preview if submit_preview is not None else self._submit_app_preview
        )
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(80)
        self._scope.add_cleanup(self._timer.stop)
        self._scope.connect(self._timer.timeout, self._start_preview)
        self._build_shell()
        self._layers = PlotLayers(self._scope, self._canvas, self._plot.dynamic_artists)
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
        self._detection = dock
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
        self._toolbar = self._build_toolbar()
        window.addToolBar(self._toolbar)
        bar = QtWidgets.QStatusBar(window)
        window.setStatusBar(bar)
        self._build_status(bar)
        self._scope.connect(self._tabs.currentChanged, self._tab_changed)

    def _build_tabs(self, dock: QtWidgets.QDockWidget) -> QtWidgets.QTabWidget:
        inputs = self._context.plugin.inputs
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

    def _build_toolbar(self) -> SpectrumToolbar:
        context = self._context
        return SpectrumToolbar(
            self._scope,
            self._keys,
            SpectrumToolActions(
                execute=self._execute,
                set_mode=self._set_mode,
                choose_navigation=self._choose_navigation,
                reset_view=self._reset_view,
                undo=lambda: self._restore_edit(context.session.undo),
                redo=lambda: self._restore_edit(context.session.redo),
                erase_all=lambda: context.plugin.erase_all.execute(
                    context.session, None
                ),
                restore_all=lambda: context.plugin.restore_all.execute(
                    context.session, None
                ),
                change_width=self._change_width,
                width_text=lambda width: f"{width:g} px",
                preview_width=self._render_cursor,
            ),
            pixel_radius=True,
            extra_gestures=(
                ("Right button (hold)", "Hide points while held"),
                ("Left drag on histogram", "Adjust gray limits or a source threshold"),
            ),
        )

    def _build_status(self, bar: QtWidgets.QStatusBar) -> None:
        self._status = QtWidgets.QLabel()
        make_label_selectable(self._status)
        self._status.setObjectName(picker_object_name("status"))
        self._status.setAccessibleName("Status")
        self._status.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred
        )
        self._status.setStyleSheet("font-size: 12px;")
        bar.setSizeGripEnabled(False)
        bar.addWidget(self._status, 1)
        self._brush_status = QtWidgets.QLabel()
        self._brush_status.setObjectName(picker_object_name("brush_status"))
        self._brush_status.setToolTip("Brush radius at the current zoom")
        self._brush_status.setAccessibleName("Brush radius in MHz")
        bar.addPermanentWidget(self._brush_status)
        bar.addPermanentWidget(self._display_panel.erased_area)
        bar.addPermanentWidget(self._display_panel.origin)

    def _connect_canvas(self) -> None:
        connect = self._canvas.mpl_connect
        callback = self._scope.callback
        for connection in (
            connect("resize_event", callback(self._fit_layout)),
            connect("draw_event", callback(self._update_cursor)),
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
        self._canvas.draw_idle()

    def _tab_changed(self, index: int) -> None:
        brush_enabled = index != DetectionTab.SIGNAL
        self._toolbar.set_brush_enabled(enabled=brush_enabled)
        if not brush_enabled:
            self._discard_stroke()
        self.update_points()

    def _cycle_background(self) -> None:
        if self._tabs.currentIndex() in (DetectionTab.SIGNAL, DetectionTab.DISPLAY):
            self._display_panel.cycle_background()

    def _choose_navigation(self, tool: NavigationTool) -> None:
        self._navigation_tool = tool
        self._discard_stroke()
        self._render_points()

    def _reset_view(self) -> None:
        self._spectrum_view.reset()
        self._render_cursor()

    def _restore_edit(self, restore: Callable[[], object]) -> None:
        self._discard_stroke()
        restore()

    def _set_mode(self, mode: BrushMode) -> None:
        self._navigation_tool = None
        self._spectrum_view.cancel_drag()
        self._context.brush.mode = mode
        self._reproject_toolbar()
        self._render_cursor()

    def _change_width(self, width: float) -> None:
        self._context.brush.radius_px = int(width)
        self._reproject_toolbar()
        self._render_cursor()

    def update_points(self) -> None:
        """Refresh the visible page, debouncing only the work it is missing.

        Superseded requests cannot update controls or draw points. This update
        never edits Session or publishes points.
        """
        if not self._input_open():
            return
        if not self._page_active:
            self._refresh_on_resume = True
            return
        self._refresh_on_resume = False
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
        self._project_page(current)
        self._show_status()

    def _missing_stages(
        self, current: TwoTonePreviewResults
    ) -> frozenset[TwoToneStage]:
        stages: set[TwoToneStage] = set()
        tab = self._tab()
        if tab == DetectionTab.DISPLAY and self._saved_points is None:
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
            self._toolbar.step_width(int(event.step))
        elif self._gesture is None:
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
            self._render_points()
            return
        if self._gesture is not None or self._spectrum_view.start_drag(
            event, self._navigation_tool
        ):
            return
        if (
            event.button != MouseButton.LEFT
            or self._tabs.currentIndex() == DetectionTab.SIGNAL
        ):
            self._render_cursor()
            return
        brush = self._context.brush
        self._gesture = BrushGesture(
            self._context.plugin.inputs.spectrum,
            self._context.session.snapshot().mask,
            BrushStroke((point,), self._data_radius(brush.radius_px), brush.mode),
            self._saved_points if self._tab() == DetectionTab.DISPLAY else None,
        )
        self._render_points()

    def _move(self, event: MouseEvent) -> None:
        if not self._input_open():
            return
        self._track_pointer(event)
        if self._spectrum_view.move_drag(event):
            self._render_cursor()
            return
        if self._gesture is not None and self._gesture.extend(self._point(event)):
            self._render_points()
        else:
            self._render_cursor()

    def _track_pointer(self, event: MouseEvent) -> None:
        # Remember display pixels, not a data point that could move under zoom.
        self._hover_pixel = (event.x, self._figure.bbox.height - event.y)

    def _leave_canvas(self, _event: Event) -> None:
        if self._hover_pixel is not None:
            self._hover_pixel = None
            if self._page_active:
                self._render_cursor()
            else:
                self._refresh_on_resume = True

    def _check_mouse_capture(
        self, _watched: QtCore.QObject | None, event: QtCore.QEvent | None
    ) -> bool:
        if event is not None and event.type() in (
            QtCore.QEvent.Type.UngrabMouse,
            QtCore.QEvent.Type.Hide,
        ):
            self._clear_pointer_preview()
        return False

    def _clear_pointer_preview(self) -> None:
        if self._hover_pixel is None and not (self._hide_points or self._gesture):
            return
        self._hover_pixel = None
        self._hide_points = False
        self._discard_stroke()
        if self._page_active:
            self._render_points()
        else:
            self._refresh_on_resume = True

    def _discard_stroke(self) -> None:
        self._gesture = None

    def _release(self, event: MouseEvent) -> None:
        if not self._input_open():
            return
        self._track_pointer(event)
        # An out-of-axis release commits the stroke through its last valid vertex.
        if event.button == MouseButton.RIGHT and self._hide_points:
            self._hide_points = False
            self._render_points()
            return
        if self._spectrum_view.finish_drag(event):
            self._render_cursor()
            return
        if event.button != MouseButton.LEFT or self._gesture is None:
            self._render_cursor()
            return
        payload = self._gesture.finish(self._point(event))
        self._discard_stroke()
        self._execute(
            lambda: self._context.plugin.stroke.execute(self._context.session, payload)
        )

    def view_settings(self) -> TwoToneViewSettings:
        """Capture the active tab, display settings and axis limits before detach."""
        (axes,) = self._figure.axes
        return TwoToneViewSettings(
            self._tab(),
            self._display_panel.settings(),
            axes.get_xlim(),
            axes.get_ylim(),
        )

    def restore_view_settings(self, settings: TwoToneViewSettings) -> None:
        """Restore this spectrum's tab, display and view without a session commit."""
        (axes,) = self._figure.axes
        axes.set_xlim(settings.xlim)
        axes.set_ylim(settings.ylim)
        self._display_panel.restore_settings(settings.display)
        with QtCore.QSignalBlocker(self._tabs):
            self._tabs.setCurrentIndex(settings.tab)
        self._tab_changed(settings.tab)

    def set_page_active(self, *, active: bool) -> None:
        """Suspend hidden-page input and debounce, or resume the kept editor.

        Return a floating Detection dock to the editor when leaving the page.
        Already submitted previews can finish into the cache while hidden.
        """
        if active == self._page_active or self._scope.closed:
            return
        self._page_active = active
        if active:
            if self._detection.isHidden():
                self._detection.show()
            if self._refresh_on_resume:
                self._reproject_toolbar()
                self.update_points()
        else:
            if self._timer.isActive():
                self._cancel_preview()
                self._refresh_on_resume = True
            self._clear_pointer_preview()
            self._spectrum_view.cancel_drag()
            if self._detection.isFloating():
                _close_detection(self._detection)

    def stop_input(self) -> None:
        """Keep the plot mounted but stop edits and pending preview submissions."""
        self._input_stopped = True
        self._tabs.setEnabled(False)  # Detection may be floating as its own window.
        self._disable_input()

    def teardown(self) -> None:
        """Detach presentation, stop debounce and ignore late preview deliveries.

        Does not close Session or wait for the app's worker.
        """
        self._scope.close()

    def closeEvent(self, a0: QtGui.QCloseEvent | None) -> None:
        """Retire the editor, including any floating Detection window."""
        self.teardown()
        super().closeEvent(a0)

    def _input_open(self) -> bool:
        if self._scope.closed or self._input_stopped:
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
        if not self._page_active or not self._input_open():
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
        brush = self._context.brush
        self._toolbar.project(
            brush.mode,
            brush.radius_px,
            navigating=self._navigation_tool is not None,
            can_undo=self._context.session.can_undo(),
            can_redo=self._context.session.can_redo(),
        )

    def _show_committed(self) -> None:
        if not self._input_open():
            return
        state = self._context.session.snapshot()
        params_changed = state.params != self._observed.params
        if params_changed:
            self._display_panel.cancel_pending_resets()
        point_inputs_changed = params_changed or not np.array_equal(
            state.mask, self._observed.mask
        )
        previous_saved = self._saved_points
        if self._read_saved_points is not None:
            self._saved_points = self._read_saved_points()
        if point_inputs_changed:
            self._discard_stroke()
        self._observed = state
        if not self._page_active:
            self._refresh_on_resume = True
            return
        self._reproject_toolbar()
        if params_changed or previous_saved is not self._saved_points:
            self.update_points()
        else:
            self._render()
            self._show_status()

    def _submit_app_preview(
        self,
        compute: TwoTonePreviewRequest,
        on_done: Callable[[TwoTonePreviewResults], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None:
        def deliver(result: object) -> None:
            if isinstance(result, TwoTonePreviewResults):
                on_done(result)
            else:
                on_error(TypeError("TwoTone preview returned an invalid result"))

        self._context.plugin.run_background(compute, deliver, on_error)

    def _start_preview(self) -> None:
        if not self._page_active or not self._input_open():
            return
        generation, request = self._generation, self._pending
        if request is None:
            return

        def done(result: TwoTonePreviewResults) -> None:
            if generation == self._generation and self._input_open():
                self._pending = None
                self._preview.accept(request.params, result)
                if self._page_active:
                    self._ready = True
                    self._project_page(self._preview.current(self._observed.params))
                    self._show_status()
                else:
                    self._refresh_on_resume = True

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
        elif self._tab() == DetectionTab.DISPLAY and self._saved_points is not None:
            count = self._saved_points["dev_values"].size
            erased = self._observed.mask.size - np.count_nonzero(self._observed.mask)
            background = "" if self._ready else " · Calculating background…"
            self._set_status(
                f"Saved points: {count} · Erased cells: {erased} · Sources not recorded{background}"
            )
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
        self._plot.show_page_background(state.mask, display, values)
        self._render_points()

    def _render_points(self) -> None:
        display = self._display_options()
        gesture = self._gesture
        saved = self._saved_points if gesture is None else gesture.saved_points()
        if self._tab() == DetectionTab.DISPLAY and saved is not None:
            self._plot.show_saved_points(display, saved)
        else:
            current = self._preview.current(self._observed.params)
            sources = (
                self._page_points(current, *self._page_sources(current))
                if self._ready
                else (None, None)
            )
            mask = self._observed.mask if gesture is None else gesture.mask
            self._plot.show_page_points(mask, display, sources)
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
        self._update_cursor()
        self._layers.refresh()

    def _update_cursor(self, _event: Event | None = None) -> None:
        brush = self._context.brush
        pixels = self._toolbar.visible_width(brush.radius_px)
        radius = self._data_radius(pixels)
        self._brush_status.setText(f"{radius[1] * 1000:.3g} MHz")
        if self._gesture is not None:
            self._plot.show_cursor(
                self._cursor_point(), self._gesture.radius, self._gesture.mode
            )
        else:
            self._plot.show_cursor(self._cursor_point(), radius, brush.mode)

    def _data_radius(self, pixels: float) -> tuple[float, float]:
        (axes,) = self._figure.axes
        device_lo, device_hi = axes.get_xlim()
        freq_lo, freq_hi = axes.get_ylim()
        # Matplotlib uses physical pixels; the toolbar uses Qt's logical pixels.
        pixels *= self._canvas.device_pixel_ratio
        return (
            pixels * abs(device_hi - device_lo) / axes.bbox.width,
            pixels * abs(freq_hi - freq_lo) / axes.bbox.height,
        )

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
