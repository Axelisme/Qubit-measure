"""Qt view of the app-owned cross-spectrum selection."""

from collections.abc import Callable
from functools import partial

import numpy as np
from matplotlib.backend_bases import Event, MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy import QtCore, QtGui, QtWidgets

from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionResult,
    CrossSelectionState,
    analyze_cross_selection,
    stroke_cross_selection_state,
)
from zcu_tools.analysis.fluxdep.stroke import BrushMode, BrushPoint, BrushStroke
from zcu_tools.gui.app.fluxdep.cross_selection import RegionStroke
from zcu_tools.gui.app.fluxdep.interactive import CrossSelectionContext
from zcu_tools.gui.app.fluxdep.state import SpectrumEntry
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.lifetime import LifetimeScope
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.ports import BackgroundAdmissionClosedError, BackgroundError
from zcu_tools.gui.widgets.selectable_text import make_label_selectable
from zcu_tools.plotting.fluxdep.cross_selection import CrossSelectionPlot
from zcu_tools.plotting.fluxdep.twotone import TwoToneBackground

from ._brush_gesture import StrokeGesture
from ._filter_background import FilterBackgroundFrame, compute_filter_backgrounds
from ._filter_display import FilterDisplay
from ._filter_spectra import FilterSpectra
from ._plot_layers import PlotLayers
from ._spectrum_keys import SpectrumKeys
from ._spectrum_toolbar import SpectrumToolActions, SpectrumToolbar
from ._spectrum_view import NavigationTool, SpectrumView, control_held
from .base import PlotViewport, picker_object_name

FilterBackgroundSubmitter = Callable[
    [
        Callable[[], FilterBackgroundFrame],
        Callable[[FilterBackgroundFrame], None],
        Callable[[BackgroundError], None],
    ],
    None,
]


class SelectorWidget(QtWidgets.QWidget):
    """Edit one open cross-spectrum Session on the Qt owner thread.

    Press captures a fixed flux/GHz brush. A detached preview updates points
    until release submits one edit. Display settings never submit. Figure and
    canvas are owned by this widget; teardown does not close the Session.
    """

    def __init__(
        self,
        context: CrossSelectionContext,
        *,
        submit_preview: FilterBackgroundSubmitter | None = None,
    ) -> None:
        """Attach the context; raise FailedPreconditionError if input has closed.

        A provided submitter runs background preparation off-thread, delivers
        on the Qt owner loop, and is drained by its caller. Otherwise this
        widget owns and drains a Qt worker.
        """
        context.session.ensure_input_open()
        super().__init__()
        self._scope = LifetimeScope(self)
        self._context = context
        self._inputs = context.read_inputs()
        self._sources = context.read_spectra()
        self._committed = context.session.snapshot()
        self._preview: CrossSelectionState | None = None
        self._gesture: StrokeGesture | None = None
        self._targets: tuple[str, ...] = ()
        self._navigation_tool: NavigationTool | None = None
        self._hover_pixel: tuple[float, float] | None = None
        self._hide_points = False
        self._paused = False
        self._generation = 0
        self._frames: dict[TwoToneBackground, FilterBackgroundFrame] = {}
        self._pending: set[TwoToneBackground] = set()
        self._runner = BackgroundRunner(self) if submit_preview is None else None
        self._submit = self._submit_owned if submit_preview is None else submit_preview
        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setObjectName(picker_object_name("spectrum"))
        self.setFocusProxy(self.canvas)
        self._plot = CrossSelectionPlot(self.figure, self._inputs)
        self._view = SpectrumView(self.figure)
        self._build_shell()
        self._connect_canvas()
        self._layers = PlotLayers(
            self._scope, self.canvas, (*self._plot.dynamic_artists, self._view.zoom_box)
        )
        self._spectra.project(self._inputs.spectrums, self._sources)
        self._scope.add_cleanup(
            context.session.subscribe(self._scope.callback(self._show_committed))
        )
        self._show_committed()
        self._request_background()

    def _build_shell(self) -> None:
        window = QtWidgets.QMainWindow(self)
        window.setWindowFlags(QtCore.Qt.WindowType.Widget)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(window)
        window.setCentralWidget(self.canvas)
        self._spectra = FilterSpectra(
            self._scope, change=self._change_spectra, hover=self._hover_spectrum
        )
        self._display = FilterDisplay(
            self._scope,
            self._spectra,
            change_background=self._request_background,
            redraw_gray=self._show_background,
            redraw_points=self._show_points,
            redraw_erased_area=self._show_erased_area,
        )
        window.addDockWidget(
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self._display
        )
        window.resizeDocks([self._display], [325], QtCore.Qt.Orientation.Horizontal)
        keys = SpectrumKeys(self._scope, self, self.canvas)
        keys.bind(
            "V",
            "Cycle the background",
            self._display.cycle_background,
            editor_wide=True,
            floating_host=self._display,
        )
        self._toolbar = self._build_toolbar(keys)
        window.addToolBar(self._toolbar)
        bar = QtWidgets.QStatusBar(window)
        window.setStatusBar(bar)
        bar.setSizeGripEnabled(False)
        self._status = QtWidgets.QLabel()
        make_label_selectable(self._status)
        self._status.setAccessibleName("Status")
        self._status.setObjectName(picker_object_name("status"))
        self._status.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred
        )
        bar.addWidget(self._status, 1)
        self._brush_status = QtWidgets.QLabel()
        self._brush_status.setObjectName(picker_object_name("brush_status"))
        self._brush_status.setAccessibleName("Brush radius in MHz")
        bar.addPermanentWidget(self._brush_status)
        bar.addPermanentWidget(self._display.erased_area)

    def _build_toolbar(self, keys: SpectrumKeys) -> SpectrumToolbar:
        context = self._context
        return SpectrumToolbar(
            self._scope,
            keys,
            SpectrumToolActions(
                execute=self._execute,
                set_mode=self._set_mode,
                choose_navigation=self._choose_navigation,
                reset_view=self._view.reset,
                undo=context.session.undo,
                redo=context.session.redo,
                erase_all=lambda: context.plugin.erase_all.execute(
                    context.session, self._names()
                ),
                restore_all=lambda: context.plugin.restore_all.execute(
                    context.session, self._names()
                ),
                change_width=self._change_width,
                preview_width=self._show_cursor,
            ),
            extra_gestures=(
                ("Right button (hold)", "Hide points while held"),
                ("Left drag on histogram", "Adjust gray limits"),
            ),
        )

    def _connect_canvas(self) -> None:
        connect, callback = self.canvas.mpl_connect, self._scope.callback
        for cid in (
            connect("resize_event", callback(self._fit_layout)),
            connect("draw_event", callback(self._update_cursor)),
            connect("button_press_event", callback(self._press)),
            connect("motion_notify_event", callback(self._move)),
            connect("button_release_event", callback(self._release)),
            connect("figure_leave_event", callback(self._leave)),
            connect("scroll_event", callback(self._scroll)),
        ):
            self._scope.add_cleanup(partial(self.canvas.mpl_disconnect, cid))
        self._scope.install_event_filter(self.canvas, self._capture_lost)

    def _fit_layout(self, _event: Event) -> None:
        self.figure.tight_layout()

    def get_result(self) -> CrossSelectionResult:
        """Read the latest committed result without publication or consuming history.

        Raise FailedPreconditionError after either the editor or Session closes.
        """
        if self._scope.closed:
            raise FailedPreconditionError("cross-selection view is detached")
        self._context.session.ensure_input_open()
        return analyze_cross_selection(
            self._context.read_inputs(), self._context.session.snapshot()
        )

    def viewport(self) -> PlotViewport:
        """Capture the single axes' visible limits without changing them."""
        (axes,) = self.figure.axes
        return ((axes.get_xlim(), axes.get_ylim()),)

    def restore_viewport(self, viewport: PlotViewport) -> None:
        """Restore the viewport from this editor's previous single axes."""
        (axes,) = self.figure.axes
        ((xlim, ylim),) = viewport
        axes.set_xlim(xlim)
        axes.set_ylim(ylim)
        self.canvas.draw_idle()

    def set_preview_paused(self, *, paused: bool) -> None:
        """Suspend gestures and new background work while hidden.

        Redock Display, and hide a floating toolbar until the page returns.
        """
        if self._scope.closed or paused == self._paused:
            return
        self._paused = paused
        self._toolbar.set_page_active(active=not paused)
        if paused:
            self._plot.highlight(None)
            self._view.cancel_drag()
            self._clear_pointer()
            self._display.redock()
        else:
            self._request_background()

    def refresh_sources(self) -> None:
        """Read current points, grids and backgrounds without submitting an edit."""
        if self._scope.closed:
            return
        viewport = None if self._view.at_full_view() else self.viewport()
        self._inputs = self._context.read_inputs()
        self._plot.update_inputs(self._inputs)
        self._layers.set_artists((*self._plot.dynamic_artists, self._view.zoom_box))
        self._view.rebase()
        if viewport is not None:
            self.restore_viewport(viewport)
        sources = self._context.read_spectra()
        self._spectra.project(self._inputs.spectrums, sources)
        self._plot.show_spectra(self._names())
        self._show_committed()
        if self._background_sources_changed(sources):
            self._sources = sources
            self._generation += 1
            self._frames.clear()
            self._pending.clear()
            self._request_background()

    def _background_sources_changed(self, sources: tuple[SpectrumEntry, ...]) -> bool:
        return len(self._sources) != len(sources) or any(
            old.name != new.name
            or old.spec_type != new.spec_type
            or old.raw is not new.raw
            or old.flux_offset != new.flux_offset
            or old.flux_period != new.flux_period
            or (old.twotone_state.params if old.twotone_state else None)
            != (new.twotone_state.params if new.twotone_state else None)
            for old, new in zip(self._sources, sources, strict=True)
        )

    def stop_input(self) -> None:
        """Disable input and late background deliveries without leaving the page."""
        if not self._scope.closed:
            self._view.cancel_drag()
            self._layers.refresh()
        self._scope.close()
        self._display.setEnabled(False)
        self.setEnabled(False)

    def quiesce(self) -> None:
        """Stop input and drain only the owned background worker, if any."""
        self.stop_input()
        if self._runner is not None:
            self._runner.quiesce()

    def teardown(self) -> None:
        """Retire this view without cancelling the app-owned Session."""
        self.quiesce()

    def closeEvent(self, a0: QtGui.QCloseEvent | None) -> None:
        """Retire a standalone editor, including a floating Display dock."""
        self.teardown()
        super().closeEvent(a0)

    def _names(self) -> tuple[str, ...]:
        return self._spectra.checked_names()

    def _change_spectra(self) -> None:
        self._plot.show_spectra(self._names())
        self._show_points()
        self.canvas.draw_idle()

    def _hover_spectrum(self, name: str | None) -> None:
        if not self._paused:
            self._plot.highlight(name)
            self._layers.refresh()

    def _execute(self, operation: Callable[[], object]) -> None:
        if self._scope.closed or self._paused:
            return
        try:
            self._drop_gesture()
            operation()
        except (InvalidInputError, FailedPreconditionError) as exc:
            self._show_points()
            self._status.setText(str(exc))

    def _set_mode(self, mode: BrushMode) -> None:
        self._context.brush.mode = mode
        self._navigation_tool = None
        self._view.cancel_drag()
        self._show_points()

    def _choose_navigation(self, tool: NavigationTool) -> None:
        self._navigation_tool = tool
        self._show_points()

    def _change_width(self, radius: int) -> None:
        self._context.brush.radius_px = radius
        self._show_cursor()

    def _point(self, event: MouseEvent) -> BrushPoint | None:
        x, y = event.xdata, event.ydata
        if (
            event.inaxes is self.figure.axes[0]
            and x is not None
            and y is not None
            and np.isfinite((x, y)).all()
        ):
            return BrushPoint(float(x), float(y))
        return None

    def _track(self, event: MouseEvent) -> None:
        self._hover_pixel = self._view.pointer_pixel(event)

    def _press(self, event: MouseEvent) -> None:
        point = self._point(event)
        if point is None:
            return
        self._track(event)
        if event.button is MouseButton.RIGHT:
            self._hide_points = True
            self._show_points()
        elif (
            self._gesture is None
            and not self._view.start_drag(event, self._navigation_tool)
            and event.button is MouseButton.LEFT
        ):
            self._targets = self._names()
            self._preview = self._committed
            brush = self._context.brush
            self._gesture = StrokeGesture(
                BrushStroke(
                    (point,), self._view.data_radius(brush.radius_px), brush.mode
                ),
                self._paint_segment,
            )
            self._show_points()

    def _paint_segment(self, stroke: BrushStroke) -> None:
        if self._preview is not None:
            self._preview = stroke_cross_selection_state(
                self._inputs, self._preview, stroke, self._targets
            )

    def _move(self, event: MouseEvent) -> None:
        self._track(event)
        if (
            not self._view.move_drag(event)
            and self._gesture is not None
            and self._gesture.extend(self._point(event))
        ):
            self._show_points()
        else:
            self._show_cursor()

    def _release(self, event: MouseEvent) -> None:
        self._track(event)
        if event.button is MouseButton.RIGHT:
            self._hide_points = False
            self._show_points()
        elif self._view.finish_drag(event):
            self._show_cursor()
        elif event.button is MouseButton.LEFT and self._gesture is not None:
            context = self._context
            payload = RegionStroke(
                self._gesture.finish(self._point(event)), self._targets
            )
            self._execute(
                lambda: context.plugin.stroke.execute(context.session, payload)
            )

    def _scroll(self, event: MouseEvent) -> None:
        if self._point(event) is None:
            return
        self._track(event)
        if control_held(event):
            self._toolbar.step_width(int(event.step))
        elif self._gesture is None:
            self._view.zoom_at_pointer(event)
        self._show_cursor()

    def _leave(self, _event: Event) -> None:
        self._hover_pixel = None
        self._show_cursor()

    def _capture_lost(
        self, _watched: QtCore.QObject | None, event: QtCore.QEvent | None
    ) -> bool:
        if event is not None and event.type() in (
            QtCore.QEvent.Type.UngrabMouse,
            QtCore.QEvent.Type.Hide,
        ):
            self._view.cancel_drag()
            self._clear_pointer()
        return False

    def _drop_gesture(self) -> None:
        self._gesture = None
        self._preview = None

    def _clear_pointer(self) -> None:
        self._hover_pixel = None
        self._hide_points = False
        self._drop_gesture()
        self._show_points()

    def _cursor_point(self) -> BrushPoint | None:
        if self._hover_pixel is None or self._navigation_tool is not None:
            return None
        point = self._view.data_at_pixel(self._hover_pixel)
        return BrushPoint(*point) if point is not None else None

    def _update_cursor(self, _event: Event | None = None) -> None:
        brush = self._context.brush
        pixels = self._toolbar.visible_width(brush.radius_px)
        radius = self._view.data_radius(pixels)
        gesture = self._gesture
        if gesture is not None:
            radius = gesture.radius
        self._brush_status.setText(f"Brush radius: {radius[1] * 1000:.3g} MHz")
        self._plot.show_cursor(
            self._cursor_point(), radius, gesture.mode if gesture else brush.mode
        )

    def _show_cursor(self) -> None:
        self._update_cursor()
        self._layers.refresh()

    def _show_points(self) -> None:
        result = analyze_cross_selection(self._inputs, self._preview or self._committed)
        self._plot.show_points(
            result,
            kept=self._display.kept.isChecked() and not self._hide_points,
            erased=self._display.erased.isChecked() and not self._hide_points,
        )
        kept, total = self._spectra.show_counts(result)
        self._status.setText(f"Points: {kept}/{total} kept (checked spectra)")
        self._show_cursor()

    def _show_committed(self) -> None:
        context = self._context
        self._drop_gesture()
        self._committed = context.session.snapshot()
        self._toolbar.project(
            context.brush.mode,
            context.brush.radius_px,
            navigating=self._navigation_tool is not None,
            can_undo=context.session.can_undo(),
            can_redo=context.session.can_redo(),
        )
        if self._display.erased_area.isChecked():
            self._show_erased_area()
        self._show_points()

    def _show_erased_area(self) -> None:
        self._plot.show_erased_area(
            self._committed.regions, visible=self._display.erased_area.isChecked()
        )
        self.canvas.draw_idle()

    def _show_background(self) -> None:
        frame = self._frames.get(self._display.background)
        if frame is not None:
            self._plot.show_backgrounds(frame.images, self._display.image_limits(frame))
        else:
            # Dip depth is shared by all frames of the current source generation.
            available = next(iter(self._frames.values()), None)
            if available is None:
                self._plot.show_backgrounds((), {})
            else:
                self._plot.show_backgrounds(
                    available.one_tone_images, available.one_tone
                )
        self.canvas.draw_idle()

    def _request_background(self) -> None:
        kind = self._display.background
        self._display.project(self._frames.get(kind))
        self._show_background()
        if self._paused or kind in self._frames or kind in self._pending:
            return
        generation = self._generation
        self._pending.add(kind)

        def done(frame: FilterBackgroundFrame) -> None:
            if generation != self._generation:
                return
            self._pending.remove(kind)
            first_frame = not self._frames
            self._frames[kind] = frame
            is_current = kind == self._display.background
            if is_current:
                self._display.project(frame)
            if is_current or first_frame:
                self._show_background()

        def error(exc: BackgroundError) -> None:
            if generation != self._generation:
                return
            self._pending.remove(kind)
            if kind == self._display.background:
                self._status.setText(f"Background unavailable: {exc}")

        work = partial(compute_filter_backgrounds, self._sources, kind)
        try:
            self._submit(work, self._scope.callback(done), self._scope.callback(error))
        except BackgroundAdmissionClosedError as exc:
            error(exc)

    def _submit_owned(
        self,
        work: Callable[[], FilterBackgroundFrame],
        on_done: Callable[[FilterBackgroundFrame], None],
        on_error: Callable[[BackgroundError], None],
    ) -> None:
        if self._runner is None:
            raise RuntimeError("The Filter does not own a background worker")
        self._runner.submit(work, on_done=on_done, on_error=on_error)
