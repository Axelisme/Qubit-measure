"""Spectrum viewport limits and navigation, independent of selection and Undo."""

from dataclasses import dataclass
from typing import Literal

from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patheffects import Normal, Stroke
from matplotlib.transforms import Transform
from qtpy import QtCore, QtGui

NavigationTool = Literal["zoom", "pan"]

_Limits = tuple[float, float]
_Point = tuple[float, float]


@dataclass(frozen=True)
class _RectangleDrag:
    button: MouseButton
    start: _Point


@dataclass(frozen=True)
class _PanDrag:
    button: MouseButton
    start: _Point
    xlim: _Limits
    ylim: _Limits
    to_start_data: Transform


def control_held(event: MouseEvent) -> bool:
    """Read Ctrl from the originating Qt mouse or wheel event, if any."""
    qt_event = event.guiEvent
    return isinstance(qt_event, QtGui.QInputEvent) and bool(
        qt_event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier
    )


class SpectrumView:
    """Apply navigation to the displayed axes without editing the selection."""

    def __init__(self, figure: Figure) -> None:
        """Capture the whole-spectrum limits of a Figure with one linear axes.

        Construct after plotting has set its initial limits. The view owns
        subsequent limit changes; projection updates only change artists.
        """
        (self._axes,) = figure.axes
        self._canvas = figure.canvas
        self._whole_x = self._axes.get_xlim()
        self._whole_y = self._axes.get_ylim()
        self._drag: _RectangleDrag | _PanDrag | None = None
        self._box = Rectangle(
            (0, 0),
            0,
            0,
            fill=False,
            edgecolor="#242424",
            linestyle="--",
            linewidth=1.0,
            visible=False,
            zorder=8,
        )
        self._box.set_path_effects(
            [Stroke(linewidth=2.5, foreground="white"), Normal()]
        )
        self._box.set_in_layout(False)
        self._axes.add_patch(self._box)

    @property
    def zoom_box(self) -> Rectangle:
        """Return the attached rectangle to register as a dynamic plot overlay."""
        return self._box

    def start_drag(self, event: MouseEvent, left_tool: NavigationTool | None) -> bool:
        """Capture a middle drag or a left drag with the given navigation tool.

        The press must be inside the axes. Ctrl+middle zooms; middle alone pans.
        Pass None when left drag belongs to the brush. Return True when
        navigation consumes the press, including while another drag is active.
        """
        if self._drag is not None:
            return True
        button = event.button
        if event.inaxes is not self._axes:
            return False
        if button is MouseButton.MIDDLE:
            tool = "zoom" if control_held(event) else "pan"
        elif button is MouseButton.LEFT and left_tool is not None:
            tool = left_tool
        else:
            return False
        if tool == "zoom":
            self._drag = _RectangleDrag(button, self._box_point(event))
        else:
            to_data = self._axes.transData.inverted()
            x, y = to_data.transform((event.x, event.y))
            self._drag = _PanDrag(
                button,
                (float(x), float(y)),
                self._axes.get_xlim(),
                self._axes.get_ylim(),
                to_data,
            )
        return True

    def move_drag(self, event: MouseEvent) -> bool:
        """Update the zoom box or pan; refresh overlays after calling.

        Only panning queues a full redraw. Return False if no drag is active.
        """
        drag = self._drag
        if drag is None:
            return False
        if isinstance(drag, _PanDrag):
            self._pan_to(event, drag)
        else:
            x, y = self._box_point(event)
            left, bottom = drag.start
            self._box.set_bounds(left, bottom, x - left, y - bottom)
            self._box.set_visible(True)
        return True

    def finish_drag(self, event: MouseEvent) -> bool:
        """Finish panning or apply the nonempty zoom box on release of its button.

        Refresh overlays after calling, even if the viewport did not change.
        Return True if the release belonged to a navigation drag.
        """
        drag = self._drag
        if drag is None or event.button is not drag.button:
            return False
        self.cancel_drag()
        if isinstance(drag, _PanDrag):
            self._pan_to(event, drag)
        else:
            x, y = self._box_point(event)
            left, bottom = drag.start
            if x != left and y != bottom:
                self._show((left, x), (bottom, y))
        return True

    def cancel_drag(self) -> None:
        """Hide the zoom box without changing limits; refresh overlays after calling."""
        self._drag = None
        self._box.set_visible(False)

    def at_full_view(self) -> bool:
        """Return whether both axes show the full range rather than a user viewport."""
        return (
            self._axes.get_xlim() == self._whole_x
            and self._axes.get_ylim() == self._whole_y
        )

    def rebase(self) -> None:
        """Use the axes' current limits as the new Reset view target."""
        self.cancel_drag()
        self._whole_x = self._axes.get_xlim()
        self._whole_y = self._axes.get_ylim()

    def data_radius(self, pixels: float) -> tuple[float, float]:
        """Convert a Qt logical-pixel radius to the visible axis units."""
        physical = pixels * self._canvas.device_pixel_ratio
        dx = abs(self._axes.get_xlim()[1] - self._axes.get_xlim()[0])
        dy = abs(self._axes.get_ylim()[1] - self._axes.get_ylim()[0])
        return (
            physical * dx / self._axes.bbox.width,
            physical * dy / self._axes.bbox.height,
        )

    def pointer_pixel(self, event: MouseEvent) -> _Point:
        """Capture the pointer in physical pixels from the canvas's top-left."""
        return event.x, self._canvas.figure.bbox.height - event.y

    def data_at_pixel(self, pixel: _Point) -> _Point | None:
        """Project a captured top-left pixel into the current view, or None outside."""
        x, top = pixel
        y = self._canvas.figure.bbox.height - top
        if not self._axes.bbox.contains(x, y):
            return None
        data_x, data_y = self._axes.transData.inverted().transform((x, y))
        return float(data_x), float(data_y)

    def reset(self) -> None:
        """Cancel any drag and show the original whole-spectrum range."""
        self.cancel_drag()
        self._show(self._whole_x, self._whole_y)

    def zoom_at_pointer(self, event: MouseEvent) -> None:
        """Scale by scroll steps around the event's data point on this axes.

        Ignore scrolls outside the axes. At a whole-spectrum edge, fit the
        requested range inside the spectrum even if the anchor must shift.
        """
        x, y = event.xdata, event.ydata
        if (
            self._drag is not None
            or event.inaxes is not self._axes
            or x is None
            or y is None
        ):
            return
        scale = 1.2 ** -max(-100.0, min(100.0, event.step))
        self._show(
            _scale_about(self._axes.get_xlim(), x, scale, self._whole_x),
            _scale_about(self._axes.get_ylim(), y, scale, self._whole_y),
        )

    def _pan_to(self, event: MouseEvent, drag: _PanDrag) -> None:
        # Use the press-time transform so redraws and clamps cannot accumulate drift.
        x, y = drag.to_start_data.transform((event.x, event.y))
        dx, dy = drag.start[0] - float(x), drag.start[1] - float(y)
        self._show(
            (drag.xlim[0] + dx, drag.xlim[1] + dx),
            (drag.ylim[0] + dy, drag.ylim[1] + dy),
        )

    def _box_point(self, event: MouseEvent) -> _Point:
        bounds = self._axes.bbox
        x = min(bounds.xmax, max(bounds.xmin, event.x))
        y = min(bounds.ymax, max(bounds.ymin, event.y))
        data_x, data_y = self._axes.transData.inverted().transform((x, y))
        return float(data_x), float(data_y)

    def _show(self, x: _Limits, y: _Limits) -> None:
        self._axes.set_xlim(_within(x, self._whole_x))
        self._axes.set_ylim(_within(y, self._whole_y))
        self._canvas.draw_idle()


def _scale_about(
    limits: _Limits, anchor: float, scale: float, whole: _Limits
) -> _Limits:
    start, end = limits
    # Stop before further zoom would make the ticks or transform degenerate.
    scale = max(scale, 1e-6 * abs((whole[1] - whole[0]) / (end - start)))
    return anchor + scale * (start - anchor), anchor + scale * (end - anchor)


def _within(limits: _Limits, whole: _Limits) -> _Limits:
    low, high = sorted(limits)
    left, right = sorted(whole)
    width = high - low
    if width >= right - left:
        return whole
    if low < left:
        low, high = left, left + width
    elif high > right:
        low, high = right - width, right
    return (low, high) if whole[0] < whole[1] else (high, low)
