"""Native device/GHz TwoTone figures for Qt, Notebook and headless output."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload, override

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from zcu_tools.analysis.fluxdep.stroke import BrushPoint
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickState,
    TwoTonePickView,
    filter_twotone_source_points,
    project_twotone_pick,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    SourceDetection,
    TwoToneDetection,
    TwoToneInputs,
)

from ._background import NonUniformBackground
from .brush import BrushBand
from .palette import (
    ADDED_COLOR,
    ADDED_MARKER,
    REMOVED_COLOR,
    REMOVED_MARKER,
    TWOTONE_SOURCE1_COLOR,
    TWOTONE_SOURCE2_COLOR,
)

_PENDING_VALUE_RANGE = (0.0, 1.0)


@dataclass(frozen=True)
class TwoTonePickDisplay:
    """TwoTone presentation options; none changes the selection or detector.

    signal chooses the |z| or S grayscale background. value_range sets its
    light gray and black limits (ordered, finite, in σ_new); below the lower
    limit is white. None uses default_value_range for the chosen source. show_source1 and
    show_source2 toggle current points by source. show_points hides all point
    markers, including additions/removals. show_changes overlays the latest
    stroke and its changes. show_erased tints erased cells; show_origin=False
    leaves the background outside the selection blank.
    """

    signal: Literal["z", "S"] = "z"
    value_range: tuple[float, float] | None = None
    show_source1: bool = True
    show_source2: bool = True
    show_points: bool = True
    show_changes: bool = False
    show_erased: bool = False
    show_origin: bool = True

    @staticmethod
    def default_value_range(source: SourceDetection) -> tuple[float, float]:
        """Return (threshold − prominence/2, threshold) in σ_new.

        Pass source 1 for |z| and source 2 for S. A nonpositive prominence
        puts both limits at the threshold, a white/black cutoff. If the
        threshold or prominence is not finite, use the pending range (0, 1)
        to display any scores that are available.
        """
        if not (math.isfinite(source.threshold) and math.isfinite(source.prominence)):
            return _PENDING_VALUE_RANGE
        return source.threshold - max(0.0, source.prominence) / 2, source.threshold


_DEFAULT_DISPLAY = TwoTonePickDisplay()
_SIGNAL_GRAY = LinearSegmentedColormap.from_list(
    "twotone_gray", ["#c8c8c8", "black"]
).with_extremes(under="white", bad="white")


# Match Normalize's positional clipping option (None uses the instance default).
_Clip = bool | None


class _GrayNormalize(Normalize):
    """Keep equal cuts as a white/black cutoff instead of flattening to gray."""

    @overload
    def __call__(self, value: float, clip: _Clip = None) -> float: ...

    @overload
    def __call__(self, value: np.ndarray, clip: _Clip = None) -> np.ma.MaskedArray: ...

    @overload
    def __call__(self, value: ArrayLike, clip: _Clip = None) -> ArrayLike: ...

    @override
    def __call__(self, value: ArrayLike, clip: _Clip = None) -> ArrayLike:
        if self.vmin is None or self.vmin != self.vmax:
            return super().__call__(value, clip)
        data, scalar = self.process_value(value)
        clip = self.clip if clip is None else clip
        cutoff = np.ma.where(data < self.vmin, 0.0 if clip else -1.0, 1.0)
        cutoff = np.ma.masked_where(np.isnan(data), cutoff)
        return cutoff[0] if scalar else cutoff


class TwoTonePickPlot:
    """Project numerical views onto a supplied Figure without committing state.

    Background and mask cells follow native sample coordinates in either scan
    direction, including nonuniform axes.
    """

    def __init__(self, figure: Figure, inputs: TwoToneInputs) -> None:
        """Create native device/GHz spectrum artists; preserve the Figure canvas.

        inputs supplies immutable axes for extents. No pyplot registration,
        presentation, analysis state publication or Qt canvas ownership occurs.
        """
        self._inputs = inputs
        self._axes = figure.add_subplot(111)
        spectrum = inputs.spectrum
        device_first = float(spectrum.dev_values[0])
        device_last = float(spectrum.dev_values[-1])
        frequency_first = float(spectrum.freqs[0])
        frequency_last = float(spectrum.freqs[-1])
        # Brush radii use sample endpoint spans, not the padded image limits.
        self._x_span = abs(device_last - device_first)
        self._y_span = abs(frequency_last - frequency_first)
        self._background = NonUniformBackground(
            "Device value (native)", "Frequency (GHz)"
        )
        self._mask_segment = NonUniformBackground(
            "Device value (native)", "Frequency (GHz)", vmin=0, vmax=1
        )
        # NonUniformImage does not bake scalar alpha into its Agg raster.
        # The erased overlay only displays ones; encode its color and opacity.
        erased_cmap = ListedColormap([(0.85, 0.10, 0.10, 0.15)], name="erased")
        self._background.init_ax(self._axes, cmap=_SIGNAL_GRAY, norm=_GrayNormalize())
        self._mask_segment.init_ax(self._axes, cmap=erased_cmap)
        for segment in (self._background, self._mask_segment):
            segment.update(
                self._axes,
                spectrum.dev_values,
                spectrum.freqs,
                np.zeros(spectrum.signals.shape),
            )
        # Freeze limits before overlays can autoscale against placeholder data.
        self._axes.set_xlim(self._axes.get_xlim())
        self._axes.set_ylim(self._axes.get_ylim())
        # Layout uses the axes decorations, not image extents outside a zoomed view.
        background, self._mask = self._axes.get_images()
        background.set_in_layout(False)
        self._mask.set_in_layout(False)
        self._mask.set_visible(False)
        self._source1 = self._axes.scatter(
            [], [], s=12, color=TWOTONE_SOURCE1_COLOR, label="Source 1", zorder=4
        )
        self._source2 = self._axes.scatter(
            [], [], s=12, color=TWOTONE_SOURCE2_COLOR, label="Source 2", zorder=4
        )
        self._added = self._axes.scatter(
            [],
            [],
            s=45,
            marker=ADDED_MARKER,
            edgecolors=ADDED_COLOR,
            facecolors="none",
            label="Added",
            zorder=5,
        )
        self._removed = self._axes.scatter(
            [],
            [],
            s=30,
            color=REMOVED_COLOR,
            marker=REMOVED_MARKER,
            label="Removed",
            zorder=5,
        )
        # The latest committed stroke, then an uncommitted drag above it.
        x_span, y_span = self._x_span, self._y_span
        self._stroke = BrushBand(self._axes, x_span=x_span, y_span=y_span, zorder=6)
        self._pointer = BrushBand(self._axes, x_span=x_span, y_span=y_span, zorder=7)
        self._axes.set_xlabel("Device value (native)")
        self._axes.set_ylabel("Frequency (GHz)")
        self._axes.minorticks_on()
        self._axes.grid(True, alpha=0.25)
        self._axes.legend(loc="upper right", fontsize="small")
        figure.subplots_adjust(left=0.12, right=0.97, bottom=0.13, top=0.82)

    def show_state(
        self,
        view: TwoTonePickView,
        display: TwoTonePickDisplay = _DEFAULT_DISPLAY,
    ) -> None:
        """Render the view with the given display options, without mutating it."""
        state = view.state
        self._show_background(state, display, view.detection)
        for artist, source, show in (
            (self._source1, view.detection.source1, display.show_source1),
            (self._source2, view.detection.source2, display.show_source2),
        ):
            artist.set_offsets(
                np.column_stack(filter_twotone_source_points(source.points, state.mask))
            )
            artist.set_visible(display.show_points and show)
        self._added.set_offsets(view.added_points)
        self._removed.set_offsets(view.removed_points)
        self._added.set_visible(display.show_points and display.show_changes)
        self._removed.set_visible(display.show_points and display.show_changes)
        self._stroke.show(
            view.stroke_vertices if display.show_changes else (), view.stroke_width
        )
        info = f"Points {view.result.dev_values.size}"
        if display.show_changes:
            info += f" (+{len(view.added_points)}, -{len(view.removed_points)})"
        self._set_title(state, info)

    def show_pending(
        self,
        state: TwoTonePickState,
        display: TwoTonePickDisplay,
        *,
        detection: TwoToneDetection | None = None,
    ) -> None:
        """Render the current mask without points while detection is unavailable.

        Use the previous detection's background when provided; otherwise leave
        the background blank. Do not present any previous points as current.
        """
        self._show_background(state, display, detection)
        for artist in (self._source1, self._source2, self._added, self._removed):
            artist.set_visible(False)
        self._stroke.show((), 0)
        self._set_title(state)

    def _show_background(
        self,
        state: TwoTonePickState,
        display: TwoTonePickDisplay,
        detection: TwoToneDetection | None,
    ) -> None:
        if detection is None:
            signal = np.full(state.mask.shape, np.nan)
            lower, upper = display.value_range or _PENDING_VALUE_RANGE
        else:
            if display.signal == "z":
                signal = detection.z_magnitude
                source = detection.source1
            else:
                signal = detection.source2_signal
                source = detection.source2
            lower, upper = display.value_range or display.default_value_range(source)
        self._background.vmin, self._background.vmax = lower, upper
        if not display.show_origin:
            signal = np.where(state.mask, signal, np.nan)
        spectrum = self._inputs.spectrum
        self._background.update(self._axes, spectrum.dev_values, spectrum.freqs, signal)
        if display.show_erased:
            self._mask_segment.update(
                self._axes,
                spectrum.dev_values,
                spectrum.freqs,
                np.where(state.mask, np.nan, 1.0),
            )
        self._mask.set_visible(display.show_erased)

    def _set_title(self, state: TwoTonePickState, info: str = "") -> None:
        radius = (
            f"Radius {state.width:g} = {state.width * self._x_span:g} device / "
            f"{state.width * self._y_span:g} GHz"
        )
        # Reserve the second title line while detection is pending.
        self._axes.set_title(f"{radius}\n{info}", fontsize=9, wrap=True)

    def show_pointer(self, vertices: Sequence[BrushPoint], width: float) -> None:
        """Show an uncommitted drag: the band its brush sweeps along vertices.

        vertices are native device/GHz; width is the normalized radius the
        drag will commit. Empty vertices clear it. The caller redraws.
        """
        self._pointer.show(vertices, width)


def make_twotone_pick_figure(
    inputs: TwoToneInputs,
    state: TwoTonePickState,
    display: TwoTonePickDisplay = _DEFAULT_DISPLAY,
    *,
    previous: TwoTonePickState | None = None,
) -> Figure:
    """Return a separate Agg Figure of exact state and optional latest changes.

    Compute via the numerical projection owner; previous overrides stored
    before-image for changes such as Undo. Propagate ValueError for invalid state. Do not register with pyplot or mutate state/history/canvas.
    """
    view = project_twotone_pick(inputs, state, previous=previous)
    figure = Figure(figsize=(8, 5))
    FigureCanvasAgg(figure)
    plot = TwoTonePickPlot(figure, inputs)
    plot.show_state(view, display)
    return figure
