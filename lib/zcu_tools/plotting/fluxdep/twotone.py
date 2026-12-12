"""Native device/GHz TwoTone figures shared by Qt preview and headless output."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from zcu_tools.analysis.fluxdep.stroke import BrushPoint
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickState,
    TwoTonePickView,
    project_twotone_pick,
)
from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneDetection, TwoToneInputs

from ._background import NonUniformBackground
from .brush import BrushBand
from .palette import (
    ADDED_COLOR,
    ADDED_MARKER,
    REMOVED_COLOR,
    REMOVED_MARKER,
)


@dataclass(frozen=True)
class TwoTonePickDisplay:
    """TwoTone presentation options; none changes the selection or detector.

    signal chooses the |z| or S grayscale background. value_range sets its
    white/black limits in detector noise units; None uses the chosen source's
    threshold minus half its prominence, and its threshold. show_source1 and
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


_DEFAULT_DISPLAY = TwoTonePickDisplay()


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
        self._figure = figure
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
        for segment, cmap in (
            (self._background, colormaps["gray_r"].with_extremes(under="white")),
            (self._mask_segment, erased_cmap),
        ):
            segment.init_ax(self._axes, cmap=cmap)
            segment.update(
                self._axes,
                spectrum.dev_values,
                spectrum.freqs,
                np.zeros(spectrum.signals.shape),
            )
        # Freeze limits before overlays can autoscale against placeholder data.
        self._axes.set_xlim(self._axes.get_xlim())
        self._axes.set_ylim(self._axes.get_ylim())
        self._mask = self._axes.get_images()[-1]
        self._mask.set_visible(False)
        self._source1 = self._axes.scatter(
            [], [], s=12, color="#f47230", label="Source 1", zorder=4
        )
        self._source2 = self._axes.scatter(
            [], [], s=12, color="#257de0", label="Source 2", zorder=4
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
            points = source.points
            keep = state.mask[points.trace, points.freq_index]
            artist.set_offsets(
                np.column_stack((points.dev_values[keep], points.freqs[keep]))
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
            lower, upper = display.value_range or (0.0, 1.0)
        else:
            if display.signal == "z":
                signal = detection.z_magnitude
                source = detection.source1
            else:
                signal = detection.source2_signal
                source = detection.source2
            if display.value_range is None:
                upper = source.threshold
                lower = upper - source.prominence / 2
                if not lower < upper:
                    # A zero or unavailable prominence still needs distinct limits.
                    lower = upper - max(abs(upper), 1.0) * 1e-6
            else:
                lower, upper = display.value_range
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
        self._axes.set_title(
            f"{radius}\n{info}" if info else radius, fontsize=9, wrap=True
        )
        self._figure.tight_layout()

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
