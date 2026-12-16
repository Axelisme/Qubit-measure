"""Native one-tone peak-selection rendering, without GUI state ownership."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.onetone import (
    OneToneInputs,
    OneTonePickState,
    analyze_onetone_pick,
)
from zcu_tools.analysis.fluxdep.processing import onetone_background

from ._background import NonUniformBackground
from .palette import KEPT_COLOR


class OneTonePickPlot:
    """Own image/curve artists and project committed peak indices.

    Uses Device value/GHz axes and normalized-amplitude curve, ticks and grids.
    The background is the spectrum's dip depth under gray_r, so resonator
    dips draw dark on a light background. Background cells follow the native
    sample coordinates, including descending and nonuniform axes.
    Does not own analysis state, Qt canvas, presentation, or a pyplot manager.
    """

    def __init__(self, figure: Figure, inputs: OneToneInputs) -> None:
        """Build two panels in the supplied empty figure without switching canvas.

        inputs provides read-only spectrum and curve preprocessing.
        No flux reference lines are drawn. ValueError rejects a nonempty figure.
        """
        if figure.axes:
            raise ValueError("one-tone plotting requires an empty figure")
        self._inputs = inputs
        spectrum = inputs.spectrum
        ax_image = figure.add_subplot(2, 1, 1)
        ax_curve = figure.add_subplot(2, 1, 2)
        background = onetone_background(spectrum.signals)
        image = NonUniformBackground(
            "Device value",
            "Frequency (GHz)",
            vmin=background.vmin,
            vmax=background.vmax,
        )
        image.init_ax(ax_image, cmap="gray_r")
        image.update(ax_image, spectrum.dev_values, spectrum.freqs, background.values)
        # Keep later overlays from autoscaling against the segment placeholder.
        ax_image.set_ylim(ax_image.get_ylim())
        ax_image.axhline(
            spectrum.freqs[inputs.max_freq_index], color="red", linewidth=1
        )
        ax_curve.plot(spectrum.dev_values, inputs.smoothed)
        for axes in (ax_image, ax_curve):
            axes.set_xlabel("Device value")
            axes.set_xlim(spectrum.dev_values[0], spectrum.dev_values[-1])
            axes.minorticks_on()
            axes.grid(True, which="major", alpha=0.35)
            axes.grid(True, which="minor", alpha=0.15)
        ax_image.set_ylabel("Frequency (GHz)")
        ax_curve.set_ylabel("Normalized amplitude")
        self._scatter_image = ax_image.scatter([], [], color=KEPT_COLOR, s=30, zorder=5)
        self._scatter_curve = ax_curve.scatter([], [], color=KEPT_COLOR, s=30, zorder=5)
        figure.tight_layout()

    def show_state(
        self, state: OneTonePickState, *, saved_points: NativePoints | None = None
    ) -> None:
        """Update existing peak artists from committed state without analysis writes.

        When supplied, saved_points are the native coordinates to plot on the
        IQ background; the lower curve still marks state.peak_indices. Otherwise
        use the current slice for both panels. Out-of-bounds indices raise ValueError.
        """
        result = analyze_onetone_pick(self._inputs, state)
        indices = np.asarray(state.peak_indices, dtype=np.intp)
        image_points = (
            (result.dev_values, result.freqs)
            if saved_points is None
            else (saved_points["dev_values"], saved_points["freqs"])
        )
        self._scatter_image.set_offsets(np.column_stack(image_points))
        self._scatter_curve.set_offsets(
            np.column_stack((result.dev_values, self._inputs.smoothed[indices]))
        )


def make_onetone_pick_figure(
    inputs: OneToneInputs,
    state: OneTonePickState,
) -> Figure:
    """Return a separate Agg Figure projecting native device/GHz peak selection.

    No pyplot registration, presentation or ownership transfer. Invalid peak
    indices raise ValueError. The caller owns the figure lifetime.
    """
    figure = Figure(figsize=(8, 7))
    FigureCanvasAgg(figure)
    plot = OneTonePickPlot(figure, inputs)
    plot.show_state(state)
    return figure
