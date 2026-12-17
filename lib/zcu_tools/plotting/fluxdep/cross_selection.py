"""Render cross-spectrum backgrounds and live selection overlays."""

from collections.abc import Mapping

import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import PathCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from matplotlib.path import Path
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionBackground,
    CrossSelectionInputs,
    CrossSelectionResult,
)
from zcu_tools.analysis.fluxdep.stroke import BrushMode, BrushPoint

from ._background import NonUniformBackground
from .brush import show_brush_cursor
from .palette import DROPPED_COLOR, KEPT_COLOR

_X_LABEL = "Calibrated flux (Φ/Φ₀)"
_Y_LABEL = "Frequency (GHz)"
_GRAY = LinearSegmentedColormap.from_list(
    "filter_gray", [(0.78, 0.78, 0.78, 0.0), (0.0, 0.0, 0.0, 1.0)]
).with_extremes(under=(0, 0, 0, 0), bad=(0, 0, 0, 0))
_ERASED = ListedColormap([(0.85, 0.10, 0.10, 0.15)])


class CrossSelectionPlot:
    """Calibrated flux/GHz spectrum rendering without Qt or Session side effects."""

    def __init__(self, figure: Figure, inputs: CrossSelectionInputs) -> None:
        """Attach one axes to the caller's empty Figure and set the joint limits."""
        self._axes = figure.add_subplot()
        self._axes.set_xlabel(_X_LABEL)
        self._axes.set_ylabel(_Y_LABEL)
        self._axes.minorticks_on()
        self._axes.grid(True, alpha=0.25)
        self._backgrounds: dict[str, NonUniformBackground] = {}
        self._erased: dict[str, NonUniformBackground] = {}
        self._points: dict[str, tuple[PathCollection, PathCollection]] = {}
        self._cursor = Ellipse((0, 0), 0, 0, visible=False, zorder=7)
        self._cursor.set_in_layout(False)
        self._axes.add_patch(self._cursor)
        self.update_inputs(inputs)
        figure.subplots_adjust(left=0.12, right=0.97, bottom=0.13, top=0.97)

    @property
    def dynamic_artists(self) -> tuple[Artist, ...]:
        """Return the moving points and cursor, in addition to static image layers."""
        return (
            *(artist for pair in self._points.values() for artist in pair),
            self._cursor,
        )

    def update_inputs(self, inputs: CrossSelectionInputs) -> None:
        """Replace the raw region grids and reset axes to their padded bounds."""
        self._region_grids = {
            s.name: (s.grid_fluxs(), s.freqs) for s in inputs.spectrums
        }
        for name in self._points.keys() - self._region_grids.keys():
            for artist in self._points.pop(name):
                artist.remove()
        for name in self._region_grids:
            if name not in self._points:
                self._points[name] = (
                    self._axes.scatter([], [], s=15, color=KEPT_COLOR, zorder=4),
                    self._axes.scatter(
                        [], [], s=12, color=DROPPED_COLOR, alpha=0.65, zorder=3
                    ),
                )
        self._axes.set_xlim(_padded(inputs.flux_bound))
        self._axes.set_ylim(_padded(inputs.freq_bound))

    def show_points(
        self, result: CrossSelectionResult, *, kept: bool, erased: bool
    ) -> None:
        """Update markers using a result in the current input spectra and point order.

        Each spectrum has separate orange kept and gray erased marks. The
        visibility flags toggle each group across the displayed spectra.
        """
        points = np.column_stack((result.fluxs, result.freqs))
        start = 0
        for name, selected in zip(self._region_grids, result.selected, strict=True):
            end = start + selected.size
            spectrum_points = points[start:end]
            good, bad = self._points[name]
            good.set_offsets(spectrum_points[selected])
            bad.set_offsets(spectrum_points[~selected])
            good.set_visible(kept)
            bad.set_visible(erased)
            start = end

    def show_backgrounds(
        self,
        backgrounds: tuple[CrossSelectionBackground, ...],
        limits: Mapping[str, tuple[float, float]],
    ) -> None:
        """Draw available images in spectrum order using per-name gray bounds.

        Pass an empty tuple to leave the axes blank. Each image must have a
        limits entry (KeyError if missing). Missing IQ is transparent. Use
        a full canvas draw after changing this static layer.
        """
        for layer in self._backgrounds.values():
            if layer.im is not None:
                layer.im.remove()
        self._backgrounds.clear()
        for background in backgrounds:
            low, high = limits[background.name]
            layer = NonUniformBackground(_X_LABEL, _Y_LABEL, vmin=low, vmax=high)
            layer.init_ax(self._axes, cmap=_GRAY)
            layer.update(
                self._axes, background.fluxs, background.freqs, background.real_signals
            )
            self._clip_image(layer)
            self._backgrounds[background.name] = layer

    def show_erased_area(
        self, regions: Mapping[str, NDArray[np.bool_]], *, visible: bool
    ) -> None:
        """Tint each original grid's False cells; an absent mask is all kept."""
        for layer in self._erased.values():
            if layer.im is not None:
                layer.im.remove()
        self._erased.clear()
        if not visible:
            return
        for name, (fluxs, freqs) in self._region_grids.items():
            region = regions.get(name)
            if region is None or region.all():
                continue
            layer = NonUniformBackground(_X_LABEL, _Y_LABEL, vmin=0.0, vmax=1.0)
            layer.init_ax(self._axes, cmap=_ERASED)
            layer.update(self._axes, fluxs, freqs, np.where(region, np.nan, 1.0))
            if layer.im is not None:
                layer.im.set_zorder(2)
            self._clip_image(layer)
            self._erased[name] = layer

    def _clip_image(self, layer: NonUniformBackground) -> None:
        image = layer.im
        if image is None:
            raise RuntimeError("The spectrum image has not been initialized")
        x0, x1, y0, y1 = image.get_extent()
        # NonUniformImage repeats its edge samples across the axes view.
        # Restrict each layer to its own scan even where another scan is wider.
        rectangle = Path([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
        image.set_clip_path(rectangle, self._axes.transData)

    def show_cursor(
        self, point: BrushPoint | None, radius: tuple[float, float], mode: BrushMode
    ) -> None:
        """Draw the current flux/GHz footprint or hide it when point is None."""
        show_brush_cursor(self._cursor, point, radius, mode)


def _padded(bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = bounds
    margin = 0.02 * (high - low)
    return low - margin, high + margin
