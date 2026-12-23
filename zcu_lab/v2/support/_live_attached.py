"""Caller-thread artist tools, independent of presentation and plot lifetime."""

from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.container import ErrorbarContainer
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from numpy.typing import NDArray

from ._live_format import (
    HeatmapFormat,
    LineFormat,
    NonUniformHeatmapFormat,
    ScatterFormat,
)


@dataclass
class LineData:
    xs: NDArray[np.float64]
    signals: NDArray[np.float64]


@dataclass
class ScatterData:
    xs: NDArray[np.float64]
    ys: NDArray[np.float64]
    colors: NDArray[np.float64]


@dataclass
class HeatmapData:
    xs: NDArray[np.float64]
    ys: NDArray[np.float64]
    signals: NDArray[np.float64]


def heatmap_data(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    signals: NDArray[np.float64],
) -> HeatmapData:
    """Validate real nonempty 1D axes and signals shaped (len(xs), len(ys)).

    Return float64 arrays without changing the inputs. Invalid dimensions,
    shape or complex data raises ValueError.
    """
    if any(np.iscomplexobj(data) for data in (xs, ys, signals)):
        raise ValueError("Heatmap updates require real-valued data")
    x_data, y_data, signal_data = (
        np.asarray(data, dtype=np.float64) for data in (xs, ys, signals)
    )
    if x_data.ndim != 1 or y_data.ndim != 1 or not x_data.size or not y_data.size:
        raise ValueError("Heatmap axes must be non-empty one-dimensional arrays")
    if signal_data.shape != (x_data.size, y_data.size):
        raise ValueError("Heatmap signals shape must match the x and y axes")
    return HeatmapData(x_data, y_data, signal_data)


def line_data(
    xs: NDArray[np.float64],
    signals: NDArray[np.float64],
    num_lines: int,
) -> LineData:
    """Return validated float64 line data without mutating the input arrays.

    xs is real 1D; signals has shape (num_lines, len(xs)). For num_lines=1,
    signals may also be 1D. num_lines is the factory's positive line count.
    Invalid dimensions, shape or complex data raises ValueError.
    """
    if np.iscomplexobj(xs) or np.iscomplexobj(signals):
        raise ValueError("Line plot updates require real-valued data")
    x_data = np.asarray(xs, dtype=np.float64)
    y_data = np.asarray(signals, dtype=np.float64)
    if y_data.ndim == 1:
        y_data = y_data[None, :]
    if x_data.ndim != 1 or y_data.ndim != 2 or y_data.shape != (num_lines, x_data.size):
        raise ValueError("Line plot data must match the line count and x length")
    return LineData(x_data, y_data)


def scatter_data(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    colors: NDArray[np.float64],
) -> ScatterData:
    """Return float64 scatter data for nonempty real 1D xs, ys and colors.

    All three arrays must have equal length. Colors are scalar coordinates.
    Invalid dimensions, shape or complex data raises ValueError before mutation.
    """
    if any(np.iscomplexobj(data) for data in (xs, ys, colors)):
        raise ValueError("Scatter updates require real-valued data")
    x_data, y_data, color_data = (
        np.asarray(data, dtype=np.float64) for data in (xs, ys, colors)
    )
    if (
        x_data.ndim != 1
        or x_data.size == 0
        or y_data.shape != x_data.shape
        or color_data.shape != x_data.shape
    ):
        raise ValueError("Scatter data must be nonempty vectors of equal length")
    return ScatterData(x_data, y_data, color_data)


class AttachedLine:
    """Lines attached to caller-owned axes, updated with set(xs, signals).

    Construction adds artists without changing labels, title, ticks or grid.
    Construction and set run only on the caller thread, without copying for
    dispatch, refreshing or presenting. Use set inside @plots.on_plot_thread
    after display. No axes-claim check is made. Authors coordinate shared
    artists, autoscale and color limits. This tool
    does not bind a Plots lifetime. Removing its artists makes set raise
    RuntimeError. Matplotlib errors propagate without rolling back mutations.
    """

    def __init__(self, axes: Axes, *, num_lines: int = 1) -> None:
        """Add num_lines lines to axes; reject counts below one with ValueError."""
        if num_lines < 1:
            raise ValueError("Line count must be positive")
        self._axes = axes
        self._num_lines = num_lines
        self._format = LineFormat("", "", num_lines=num_lines)
        self._format.attach_ax(axes)

    def set(
        self, xs: NDArray[np.float64], signals: NDArray[np.float64]
    ) -> tuple[Line2D, ...]:
        """Replace real 1D xs and signals shaped (num_lines, len(xs)).

        A single line also accepts 1D signals. NaN marks unmeasured samples.
        Autoscale axes to the new data and return the changed line artists.
        Invalid dimensions, shape or complex input raises ValueError before
        mutation. Labels and title remain unchanged; no refresh or dispatch.
        """
        data = line_data(xs, signals, self._num_lines)
        return self._format.update(self._axes, data.xs, data.signals)


class AttachedErrorbar:
    """Live lines and vertical error bars on caller-owned axes.

    Construct before display. Update inside @plots.on_plot_thread after display.
    Neither operation dispatches, refreshes, presents or changes labels or title.
    No axes-claim check is made. Removing an artist or its axes makes set raise
    RuntimeError. Matplotlib errors propagate without rolling back mutations.
    """

    def __init__(
        self,
        axes: Axes,
        *,
        num_lines: int = 1,
        connect: bool = True,
        capsize: float = 0.0,
        label: str | None = None,
        marker: str | None = None,
    ) -> None:
        """Attach num_lines empty series; reject counts below one with ValueError.

        Connect dots by default; connect=False draws circles without a line.
        Positive capsize sets the error bar cap size in points; otherwise there
        are no caps. Label names each series for a caller-created legend; None
        leaves the series unnamed. marker is a Matplotlib marker for every
        series; None keeps the default dot or circle.
        """
        if num_lines < 1:
            raise ValueError("Line count must be positive")
        self._axes = axes
        self._series: list[tuple[Line2D, LineCollection, tuple[Line2D, ...]]] = []
        for _ in range(num_lines):
            fmt = ".-" if connect else "o"
            (line,) = axes.plot([], [], fmt, markersize=5 if connect else 6)
            if marker is not None:
                line.set(marker=marker, markersize=6)
            color = line.get_color()
            bars = LineCollection([], colors=color)
            axes.add_collection(bars)
            caps = (
                tuple(
                    axes.add_line(
                        Line2D(
                            [],
                            [],
                            color=color,
                            marker="_",
                            linestyle="none",
                            markersize=2 * capsize,
                        )
                    )
                    for _ in range(2)
                )
                if capsize > 0
                else ()
            )
            if label is not None:
                axes.add_container(
                    ErrorbarContainer((line, caps, (bars,)), has_yerr=True, label=label)
                )
            self._series.append((line, bars, caps))

    def set(
        self,
        xs: NDArray[np.float64],
        signals: NDArray[np.float64],
        yerr: NDArray[np.float64],
    ) -> tuple[Line2D | LineCollection, ...]:
        """Replace points and symmetric y-errors; autoscale and return artists.

        xs is real 1D; signals and yerr are real (num_lines, len(xs)), or
        1D for a single line. Error lengths are nonnegative. NaN means missing:
        a finite point with NaN error stays visible without a bar or caps.
        Return the same attached point, bar and optional cap artists, updated
        in place. Invalid shape, complex data or negative errors raise ValueError
        before mutation.
        """
        data = line_data(xs, signals, len(self._series))
        errors = line_data(xs, yerr, len(self._series)).signals
        if np.any(errors < 0):
            raise ValueError("Error lengths must be nonnegative")
        ax = self._axes
        figure = ax.get_figure()
        if (
            figure is None
            or ax not in figure.axes
            or any(
                line not in ax.lines
                or bars not in ax.collections
                or any(cap not in ax.lines for cap in caps)
                for line, bars, caps in self._series
            )
        ):
            raise RuntimeError("Live error bar artists were removed")
        changed: list[Line2D | LineCollection] = []
        endpoints = []
        for (line, bars, caps), y, error in zip(
            self._series, data.signals, errors, strict=True
        ):
            line.set_data(data.xs, y)
            visible = np.isfinite(data.xs) & np.isfinite(y) & np.isfinite(error)
            x, y, error = data.xs[visible], y[visible], error[visible]
            lower, upper = y - error, y + error
            segments = np.stack(
                (np.column_stack((x, lower)), np.column_stack((x, upper))), axis=1
            )
            bars.set_segments(list(segments))
            if caps:
                low_cap, high_cap = caps
                low_cap.set_data(x, lower)
                high_cap.set_data(x, upper)
            endpoints.append(segments.reshape(-1, 2))
            changed.extend((line, bars, *caps))
        ax.relim(visible_only=True)
        # Matplotlib relim does not include LineCollections on every supported version.
        ax.update_datalim(np.concatenate(endpoints))
        ax.autoscale_view()
        return tuple(changed)


class AttachedHeatmap:
    """Heatmap attached to caller-owned axes, updated with set(xs, ys, signals).

    Add only an image, preserving labels and title. Construction and set run
    on the caller thread without dispatch, refresh or presentation. Use set
    inside @plots.on_plot_thread after display. No axes-claim check is made.
    Authors coordinate shared artists,
    autoscale and color limits. This tool does not bind a Plots lifetime.
    Removing its image or axes makes set raise RuntimeError. Matplotlib errors
    propagate without rollback.
    """

    def __init__(
        self,
        axes: Axes,
        *,
        uniform: bool = True,
        clim: tuple[float, float] | None = None,
        cmap: str = "RdBu_r",
    ) -> None:
        """Add a nearest-sample image to axes with fixed or automatic color limits.

        uniform=True spans the endpoints evenly; False supports monotonic,
        uneven centers in either scan direction. clim fixes (min, max);
        None rescales to each update's finite data range. cmap is a registered
        Matplotlib name. An unknown name raises ValueError before attachment.
        """
        self._axes = axes
        vmin, vmax = clim if clim is not None else (None, None)
        self._format = (
            HeatmapFormat("", "", vmin=vmin, vmax=vmax)
            if uniform
            else NonUniformHeatmapFormat("", "", vmin=vmin, vmax=vmax)
        )
        self._format.attach_ax(axes, cmap=cmap)

    def set(
        self,
        xs: NDArray[np.float64],
        ys: NDArray[np.float64],
        signals: NDArray[np.float64],
    ) -> tuple[AxesImage, ...]:
        """Replace real signals shaped (len(xs), len(ys)), returning the image.

        xs and ys must be nonempty real 1D arrays. NaN marks unmeasured samples.
        Invalid dimensions, shape or complex input raises ValueError before
        mutation. Update spatial extent and color limits without changing
        labels or title, refreshing or dispatching. The axes data limits then
        cover the current artists, so overlays drawn later autoscale from them.
        """
        data = heatmap_data(xs, ys, signals)
        return self._format.update(self._axes, data.xs, data.ys, data.signals)


class AttachedScatter:
    """Scalar-colored points on caller-owned axes, updated with set.

    Add only artists, preserving labels, title and grid settings. Construction
    and set run on the caller thread without dispatch, refresh or presentation.
    Use set inside @plots.on_plot_thread after display. No axes-claim check is
    made. Authors coordinate shared artists,
    autoscale and color limits. This tool does not bind a Plots lifetime.
    Removing its artists or axes makes set raise RuntimeError. Matplotlib
    errors propagate without rollback.
    """

    def __init__(self, axes: Axes) -> None:
        """Attach an empty scalar-colored point collection to axes."""
        self._axes = axes
        self._format = ScatterFormat("", "")
        self._format.attach_ax(axes)

    def set(
        self,
        xs: NDArray[np.float64],
        ys: NDArray[np.float64],
        *,
        colors: NDArray[np.float64],
    ) -> tuple[PathCollection, ...]:
        """Replace nonempty real 1D xs, ys and scalar colors of equal length.

        NaN marks unmeasured samples. Autoscale spatial and color limits to the
        new data and return the changed collection. Invalid dimensions, shape
        or complex input raises ValueError before mutation. Do not change
        labels or title, dispatch or refresh.
        """
        data = scatter_data(xs, ys, colors)
        return self._format.update(self._axes, data.xs, data.ys, colors=data.colors)
