"""InteractiveMplWidget — shared base for the fluxdep interactive tools.

A QWidget that owns a matplotlib Figure + FigureCanvasQTAgg and connects the
canvas mouse events to overridable handlers (``on_press`` / ``on_move`` /
``on_release``, all no-ops by default). Subclasses add Qt controls to
``controls_layout`` top-down: settings, edit actions (Undo / Clear), then the
status text. The window's stage bar switches stages. Controls carry
``fluxdep.picker.<action>`` objectNames.

This mirrors the notebook tools' ``fig.canvas.mpl_connect`` interaction, but the
canvas is a Qt-embedded FigureCanvasQTAgg (not an inline/ipympl canvas) — all
painting happens on the Qt main thread, so a plain ``draw_idle`` is sufficient
(no cross-thread marshalling like measure-gui's liveplot).
"""

from __future__ import annotations

from collections.abc import Callable

from matplotlib.backend_bases import Event, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from zcu_tools.gui.lifetime import LifetimeScope


def picker_object_name(action: str) -> str:
    """objectName of a picker control, ``fluxdep.picker.<action>``."""
    return f"fluxdep.picker.{action}"


PlotViewport = tuple[tuple[tuple[float, float], tuple[float, float]], ...]


def bind_commit_slider(
    scope: LifetimeScope,
    slider: QSlider,
    *,
    preview: Callable[[int], None],
    commit: Callable[[int], None],
) -> None:
    """Preview thumb moves; commit on release or a non-drag value change.

    Qt leaves value() unchanged during dragging and emits valueChanged only
    when release or a non-drag action changes it. Callback values use the
    slider's integer units. Block signals when projecting a committed value.
    """
    slider.setTracking(False)
    scope.connect(slider.sliderMoved, preview)
    scope.connect(slider.valueChanged, commit)


class InteractiveMplWidget(QWidget):
    """Place a stretchable Qt-embedded canvas beside a control column."""

    def __init__(
        self,
        parent: QWidget | None = None,
        controls_side: str = "right",
        *,
        controls_width: int = 220,
        tool_window: QMainWindow | None = None,
    ) -> None:
        """Place the controls beside the canvas with width in Qt pixels.

        An optional tool_window hosts this layout as its central widget and is
        embedded here. The caller can add toolbars and a status bar to it.
        """
        super().__init__(parent)
        self._scope = LifetimeScope(self)
        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvasQTAgg(self.figure)

        controls = QWidget()
        column = QVBoxLayout(controls)
        self.controls_layout = QVBoxLayout()
        column.addLayout(self.controls_layout)
        column.addStretch(1)
        controls.setFixedWidth(controls_width)

        # ``controls_side`` places the control column left or right of the canvas.
        # Default "right" suits the standalone editor widgets; the analysis tabs
        # put their controls on the LEFT, so the cross-spectrum filter uses "left"
        # to match Search / Show.
        content = self
        if tool_window is not None:
            tool_window.setWindowFlags(Qt.WindowType.Widget)
            root = QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)
            root.addWidget(tool_window)
            content = QWidget()
            tool_window.setCentralWidget(content)
        layout = QHBoxLayout(content)
        if controls_side == "left":
            layout.addWidget(controls)
            layout.addWidget(self.canvas, stretch=1)
        else:
            layout.addWidget(self.canvas, stretch=1)
            layout.addWidget(controls)

        # Plot builders lay out once for the default figure size; re-fit on resize
        # so tick and axis labels stay inside the canvas Qt actually gives us.
        connect = self.canvas.mpl_connect
        callback = self._scope.callback
        connections = (
            connect("resize_event", callback(self._fit_layout)),
            connect("button_press_event", callback(self._dispatch_press)),
            connect("motion_notify_event", callback(self._dispatch_move)),
            connect("button_release_event", callback(self._dispatch_release)),
        )
        self._scope.add_cleanup(lambda: self._disconnect_canvas(connections))

    def add_labelled(self, name: str, action: str, control: QWidget) -> None:
        """Append a visible label for control, then control, to controls_layout.

        The label names control as its buddy and as its accessibleName; action
        sets objectName ``fluxdep.picker.<action>``. Use it for every slider and
        drop-down so none appears without a name.
        """
        label = QLabel(name)
        label.setBuddy(control)
        control.setAccessibleName(name)
        control.setObjectName(picker_object_name(action))
        self.controls_layout.addWidget(label)
        self.controls_layout.addWidget(control)

    def bind_commit_slider(
        self,
        slider: QSlider,
        *,
        preview: Callable[[int], None],
        commit: Callable[[int], None],
    ) -> None:
        """Connect a slider's preview and commit callbacks to this view's scope."""
        bind_commit_slider(self._scope, slider, preview=preview, commit=commit)

    def _disconnect_canvas(self, connections: tuple[int, ...]) -> None:
        for connection in connections:
            self.canvas.mpl_disconnect(connection)

    def viewport(self) -> PlotViewport:
        """Capture each axes' visible x and y limits in figure order."""
        return tuple((axes.get_xlim(), axes.get_ylim()) for axes in self.figure.axes)

    def restore_viewport(self, viewport: PlotViewport) -> None:
        """Restore a viewport captured from this picker layout."""
        for axes, (xlim, ylim) in zip(self.figure.axes, viewport, strict=True):
            axes.set_xlim(xlim)
            axes.set_ylim(ylim)
        self.redraw()

    def redraw(self) -> None:
        self.canvas.draw_idle()

    def _fit_layout(self, _event: Event) -> None:
        self.figure.tight_layout()

    # --- overridable mouse handlers (default no-op) ----------------------

    def on_press(self, event: MouseEvent) -> None:
        """Mouse button pressed inside an axes. Override in subclass."""

    def on_move(self, event: MouseEvent) -> None:
        """Mouse moved inside an axes. Override in subclass."""

    def on_release(self, event: MouseEvent) -> None:
        """Mouse released, including outside axes so a gesture can finish."""

    # --- dispatch (filter to in-axes events) -----------------------------

    def _dispatch_press(self, event: MouseEvent) -> None:
        if event.inaxes is not None:
            self.on_press(event)

    def _dispatch_move(self, event: MouseEvent) -> None:
        if event.inaxes is not None:
            self.on_move(event)

    def _dispatch_release(self, event: MouseEvent) -> None:
        self.on_release(event)
