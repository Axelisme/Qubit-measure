"""Native device/GHz TwoTone figures for Qt, Notebook and headless output."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal, overload, override

import numpy as np
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import (
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
    to_rgba,
)
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from numpy.typing import ArrayLike, NDArray

from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.stroke import BrushMode, BrushPoint
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickState,
    TwoTonePickView,
    filter_twotone_source_points,
    project_twotone_pick,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    Source2Scan,
    SourceDetection,
    SourcePoints,
    TwoToneDetection,
    TwoToneInputs,
    TwoToneSignal,
)

from ._background import NonUniformBackground
from .palette import (
    TWOTONE_ERASE_COLOR,
    TWOTONE_SELECT_COLOR,
    TWOTONE_SOURCE1_COLOR,
    TWOTONE_SOURCE2_COLOR,
)

_PENDING_VALUE_RANGE = (0.0, 1.0)


TwoToneBackground = Literal["mag", "z", "S"]


def twotone_background(
    inputs: TwoToneInputs,
    kind: TwoToneBackground,
    *,
    signal: TwoToneSignal | None = None,
    scan: Source2Scan | None = None,
) -> NDArray[np.float32]:
    """Return the unmasked (device, frequency) values for one background.

    'mag' uses raw IQ magnitude in acquisition units. 'z' uses ``signal``
    from these inputs; 'S' uses ``scan`` from these inputs. Both are in noise
    units with NaN where scores are unavailable. Raise ValueError for an
    unknown kind or a missing result required by that kind.
    """
    match kind:
        case "mag":
            return np.abs(inputs.spectrum.signals).astype(np.float32)
        case "z":
            if signal is None:
                raise ValueError("The 'z' background requires a signal result")
            return signal.z_magnitude
        case "S":
            if scan is None:
                raise ValueError("The 'S' background requires a scan result")
            return scan.score
    raise ValueError(f"Unknown TwoTone background: {kind!r}")


def default_background_range(
    inputs: TwoToneInputs, detection: TwoToneDetection, signal: TwoToneBackground
) -> tuple[float, float]:
    """Return the default gray limits for this spectrum and its detection.

    For 'mag', use the 1st and 99th percentiles of the plotted magnitude.
    For 'z' and 'S', use the corresponding source's threshold minus half
    its nonnegative prominence, and the threshold itself, in noise units.
    Unavailable source criteria use (0, 1). An unknown background raises
    ValueError.
    """
    values = twotone_background(
        inputs, signal, signal=detection.signal, scan=detection.scan
    )
    return background_range(values, _background_source(detection, signal))


def _background_source(
    detection: TwoToneDetection, kind: TwoToneBackground
) -> SourceDetection | None:
    return {"mag": None, "z": detection.source1, "S": detection.source2}[kind]


def background_range(
    values: NDArray[np.float32], source: SourceDetection | None = None
) -> tuple[float, float]:
    """Choose gray limits from a plotted grid or its available source criteria.

    Without criteria, use the 1st and 99th percentiles of finite cells. With
    criteria, use the threshold minus half the nonnegative prominence and the
    threshold. An empty grid or unavailable criteria use (0, 1).
    """
    if source is None:
        finite = values[np.isfinite(values)]
        if not finite.size:
            return _PENDING_VALUE_RANGE
        low, high = np.percentile(finite, [1, 99])
        return float(low), float(high)
    if not (math.isfinite(source.threshold) and math.isfinite(source.prominence)):
        return _PENDING_VALUE_RANGE
    return source.threshold - max(0.0, source.prominence) / 2, source.threshold


@dataclass(frozen=True)
class TwoTonePickDisplay:
    """TwoTone presentation options; none changes the selection or detector.

    signal chooses raw magnitude ('mag'), |z| ('z'), or S ('S'). value_range
    sets the ordered, finite light gray and black limits in the background's
    units. Values below the lower limit are white. None uses the limits from
    default_background_range.
    show_source1 and show_source2 toggle current points by source. show_points
    hides all points. show_erased tints erased cells; show_origin=False leaves
    the background outside the selection blank.
    """

    signal: TwoToneBackground = "z"
    value_range: tuple[float, float] | None = None
    show_source1: bool = True
    show_source2: bool = True
    show_points: bool = True
    show_erased: bool = False
    show_origin: bool = True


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

    def __init__(
        self, figure: Figure, inputs: TwoToneInputs, *, annotated: bool = True
    ) -> None:
        """Create native device/GHz spectrum artists on the supplied Figure.

        inputs supplies immutable axes for extents. Pass annotated=False to
        omit the title and legend while preserving axis labels and the canvas.
        No pyplot registration, presentation or state publication occurs.
        """
        self._inputs = inputs
        self._annotated = annotated
        self._axes = figure.add_subplot(111)
        spectrum = inputs.spectrum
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
        self._saved = self._axes.scatter(
            [], [], s=18, facecolor="white", edgecolor="black", visible=False, zorder=4
        )
        self._cursor = Ellipse((0, 0), 0, 0, visible=False, zorder=7)
        self._cursor.set_in_layout(False)
        self._axes.add_patch(self._cursor)
        self._axes.set_xlabel("Device value (native)")
        self._axes.set_ylabel("Frequency (GHz)")
        self._axes.minorticks_on()
        self._axes.grid(True, alpha=0.25)
        if annotated:
            self._axes.legend(loc="upper right", fontsize="small")
        figure.subplots_adjust(
            left=0.12, right=0.97, bottom=0.13, top=0.82 if annotated else 0.97
        )

    def show_state(
        self,
        view: TwoTonePickView,
        display: TwoTonePickDisplay = _DEFAULT_DISPLAY,
        mask: NDArray[np.bool_] | None = None,
        *,
        heading: str = "",
    ) -> None:
        """Render the view's detection with display options and a selection mask.

        If provided, mask replaces the committed selection for display only.
        Supply a boolean array of the same (device, frequency) shape, where
        True keeps the cell. A different shape or dtype raises ValueError.
        Neither the view nor the mask is modified. Heading adds a line above
        the point count on annotated figures.
        """
        state = view.state
        selection = state.mask if mask is None else mask
        if selection.shape != state.mask.shape or selection.dtype != np.bool_:
            raise ValueError("mask must match the committed boolean selection shape")
        detection = view.detection
        values = twotone_background(
            self._inputs, display.signal, signal=detection.signal, scan=detection.scan
        )
        if display.value_range is None:
            source = _background_source(detection, display.signal)
            display = replace(display, value_range=background_range(values, source))
        self.show_page(
            replace(state, mask=selection),
            display,
            values,
            (detection.source1.points, detection.source2.points),
            heading=heading,
        )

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
        values = None
        if detection is not None:
            values = twotone_background(
                self._inputs,
                display.signal,
                signal=detection.signal,
                scan=detection.scan,
            )
            if display.value_range is None:
                display = replace(
                    display,
                    value_range=default_background_range(
                        self._inputs, detection, display.signal
                    ),
                )
        self.show_page(state, display, values)

    def show_page(
        self,
        state: TwoTonePickState,
        display: TwoTonePickDisplay,
        background: NDArray[np.float32] | None,
        points: tuple[SourcePoints | None, SourcePoints | None] = (None, None),
        *,
        heading: str = "",
    ) -> None:
        """Render a partial preview with the given (device, frequency) background.

        None leaves the background blank. Points are supplied in source 1,
        source 2 order; omit a source to hide it. state.mask filters the points
        and background. Neither the state nor stage outputs are modified.
        Without explicit gray limits, use the background's finite percentiles.
        """
        self.show_page_background(state.mask, display, background)
        self.show_page_points(state.mask, display, points, heading=heading)

    @property
    def dynamic_artists(self) -> tuple[Artist, ...]:
        """Return the point sets and brush, separate from the background artists."""
        return self._source1, self._source2, self._saved, self._cursor

    def show_page_background(
        self,
        mask: NDArray[np.bool_],
        display: TwoTonePickDisplay,
        background: NDArray[np.float32] | None,
    ) -> None:
        """Set the background and erased area for the committed device/GHz mask.

        None leaves the background blank. Without explicit gray limits, use
        the background's finite percentiles.
        """
        limits = display.value_range
        if limits is None:
            limits = (
                _PENDING_VALUE_RANGE
                if background is None
                else background_range(background)
            )
        self._show_background(mask, display, background, limits)

    def show_page_points(
        self,
        mask: NDArray[np.bool_],
        display: TwoTonePickDisplay,
        points: tuple[SourcePoints | None, SourcePoints | None],
        *,
        heading: str = "",
    ) -> None:
        """Filter the two source point sets by the given display mask.

        This leaves the background and erased area unchanged. On annotated
        figures, heading adds a line above the counts.
        """
        self._saved.set_visible(False)
        point_count = 0
        for artist, source, show in (
            (self._source1, points[0], display.show_source1),
            (self._source2, points[1], display.show_source2),
        ):
            artist.set_visible(source is not None and display.show_points and show)
            if source is not None:
                device, frequency = filter_twotone_source_points(source, mask)
                point_count += device.size
                artist.set_offsets(np.column_stack((device, frequency)))
        self._set_title(
            f"Points {point_count}"
            if any(point is not None for point in points)
            else "",
            heading=heading,
        )

    def show_saved_page(
        self,
        state: TwoTonePickState,
        display: TwoTonePickDisplay,
        background: NDArray[np.float32] | None,
        points: NativePoints,
    ) -> None:
        """Draw v3's published native coordinates without inferring point sources.

        The points have already been picked, so the grid mask affects the
        background but is not used to re-filter these points.
        """
        self.show_page_background(state.mask, display, background)
        self.show_saved_points(display, points)
        self._set_title(f"Saved points {points['dev_values'].size}")

    def show_saved_points(
        self, display: TwoTonePickDisplay, points: NativePoints
    ) -> None:
        """Show published device/GHz points rather than the two detector sources."""
        self._source1.set_visible(False)
        self._source2.set_visible(False)
        self._saved.set_offsets(
            np.column_stack((points["dev_values"], points["freqs"]))
        )
        self._saved.set_visible(display.show_points)

    def _show_background(
        self,
        mask: NDArray[np.bool_],
        display: TwoTonePickDisplay,
        background: NDArray[np.float32] | None,
        limits: tuple[float, float],
    ) -> None:
        signal = (
            np.full(mask.shape, np.nan, dtype=np.float32)
            if background is None
            else background
        )
        lower, upper = limits
        self._background.vmin, self._background.vmax = lower, upper
        if not display.show_origin:
            signal = np.where(mask, signal, np.nan)
        spectrum = self._inputs.spectrum
        self._background.update(self._axes, spectrum.dev_values, spectrum.freqs, signal)
        if display.show_erased:
            self._mask_segment.update(
                self._axes,
                spectrum.dev_values,
                spectrum.freqs,
                np.where(mask, np.nan, 1.0),
            )
        self._mask.set_visible(display.show_erased)

    def _set_title(self, info: str, *, heading: str = "") -> None:
        if self._annotated:
            title = f"{heading}\n{info}" if heading else info
            self._axes.set_title(title, fontsize=9, wrap=True)

    def show_cursor(
        self, point: BrushPoint | None, radius: tuple[float, float], mode: BrushMode
    ) -> None:
        """Show a footprint with native device/GHz semiaxes, or hide it for None.

        Erase draws a translucent red fill; Select draws an unfilled blue ring.
        The caller refreshes the canvas.
        """
        self._cursor.set_visible(point is not None)
        if point is None:
            return
        self._cursor.set_center((point.x, point.y))
        self._cursor.set_width(2 * radius[0])
        self._cursor.set_height(2 * radius[1])
        if mode == "erase":
            self._cursor.set_facecolor(to_rgba(TWOTONE_ERASE_COLOR, 0.35))
            self._cursor.set_edgecolor("none")
        else:
            self._cursor.set_facecolor("none")
            self._cursor.set_edgecolor(TWOTONE_SELECT_COLOR)
            self._cursor.set_linewidth(2.0)


def make_twotone_pick_figure(
    inputs: TwoToneInputs,
    state: TwoTonePickState,
    display: TwoTonePickDisplay = _DEFAULT_DISPLAY,
) -> Figure:
    """Return a separate Agg Figure of the supplied selection and display options.

    Invalid inputs or state raise ValueError. Do not register with pyplot or
    change the supplied state.
    """
    view = project_twotone_pick(inputs, state)
    figure = Figure(figsize=(8, 5))
    FigureCanvasAgg(figure)
    plot = TwoTonePickPlot(figure, inputs)
    plot.show_state(view, display)
    return figure
