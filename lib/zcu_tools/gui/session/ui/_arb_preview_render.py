"""Synchronous, Qt-free rasterization for the local Arb waveform preview."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from zcu_tools.resources.waveform_assets import ArbWaveformPreview


TRACE_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c")


@dataclass(frozen=True)
class ArbPreviewFrame:
    """An owned RGBA8 raster and its linear plot geometry, in top-left pixels."""

    rgba: bytes
    width: int
    height: int
    plot_rect: tuple[float, float, float, float]
    xlim: tuple[float, float]
    ylim: tuple[float, float]


def render_preview(
    title: str,
    series: "ArbWaveformPreview | None" = None,
    *,
    normalized: bool = True,
    viewport: tuple[int, int] = (700, 300),
    device_pixel_ratio: float = 1.0,
) -> ArbPreviewFrame:
    """Lay out in logical pixels and return the raster and axes in device pixels."""
    dpi = 100 * device_pixel_ratio
    width, height = (round(size * device_pixel_ratio) for size in viewport)
    # Agg truncates the float pixel extent. Round the inches up by one ULP
    # so a product just below an integer does not lose an entire pixel.
    figsize = (
        math.nextafter(width / dpi, math.inf),
        math.nextafter(height / dpi, math.inf),
    )
    figure = Figure(figsize=figsize, dpi=dpi, layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.set_xlabel("Time (µs)")
    axes.set_ylabel("Normalized amplitude" if normalized else "Amplitude")
    axes.grid(True, alpha=0.3)
    if series is None:
        axes.set_ylim(-1.05, 1.05)
        axes.text(0.5, 0.5, title, transform=axes.transAxes, ha="center", wrap=True)
    else:
        channels = (series.idata, series.qdata, series.abs_data)
        for channel, color in zip(channels, TRACE_COLORS, strict=True):
            axes.plot(series.time, channel, color=color)
        axes.set_title(title)
        axes.set_xlim(float(series.time[0]), float(series.time[-1]))
        low = min(0.0, *(float(np.min(channel)) for channel in channels))
        high = max(0.0, *(float(np.max(channel)) for channel in channels))
        pad = max((high - low) * 0.05, 0.05)
        axes.set_ylim(low - pad, high + pad)

    canvas.draw()
    width, height = canvas.get_width_height()
    left, bottom, plot_width, plot_height = axes.bbox.bounds
    xmin, xmax = axes.get_xlim()
    ymin, ymax = axes.get_ylim()
    return ArbPreviewFrame(
        rgba=bytes(canvas.buffer_rgba()),
        width=width,
        height=height,
        plot_rect=(left, height - bottom - plot_height, plot_width, plot_height),
        xlim=(float(xmin), float(xmax)),
        ylim=(float(ymin), float(ymax)),
    )
