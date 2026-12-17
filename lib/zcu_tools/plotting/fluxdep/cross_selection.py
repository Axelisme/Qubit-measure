"""Render cross-spectrum backgrounds and live selection overlays."""

from collections.abc import Collection, Mapping

import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import PathCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle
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
        self._hidden: set[str] = set()
        self._highlighted: str | None = None
        self._show_kept = self._show_erased = False
        self._frame = Rectangle(
            (0, 0),
            0,
            0,
            edgecolor="#1766c5",
            facecolor=(0.09, 0.4, 0.77, 0.08),
            linewidth=1.8,
            visible=False,
            zorder=2.5,
        )
        self._frame.set_in_layout(False)
        self._axes.add_patch(self._frame)
        self._cursor = Ellipse((0, 0), 0, 0, visible=False, zorder=7)
        self._cursor.set_in_layout(False)
        self._axes.add_patch(self._cursor)
        self.update_inputs(inputs)
        figure.subplots_adjust(left=0.12, right=0.97, bottom=0.13, top=0.97)

    @property
    def dynamic_artists(self) -> tuple[Artist, ...]:
        """Return the frame, points and cursor; static images are not included."""
        return (
            self._frame,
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
        self._hidden.intersection_update(self._region_grids)
        if self._highlighted not in self._region_grids:
            self._highlighted = None
        self.highlight(self._highlighted)
        self._axes.set_xlim(_padded(inputs.flux_bound))
        self._axes.set_ylim(_padded(inputs.freq_bound))

    def show_points(
        self, result: CrossSelectionResult, *, kept: bool, erased: bool
    ) -> None:
        """Update markers using a result in the current input spectra and point order.

        Each spectrum has separate orange kept and gray erased marks. The
        visibility flags toggle each group across the displayed spectra.
        """
        self._show_kept, self._show_erased = kept, erased
        points = np.column_stack((result.fluxs, result.freqs))
        start = 0
        for name, selected in zip(self._region_grids, result.selected, strict=True):
            end = start + selected.size
            spectrum_points = points[start:end]
            good, bad = self._points[name]
            good.set_offsets(spectrum_points[selected])
            bad.set_offsets(spectrum_points[~selected])
            start = end
        self._style_points()

    def show_spectra(self, names: Collection[str]) -> None:
        """Show only the named input spectra; an empty collection hides all.

        Unknown input names raise ValueError. Redraw the full frame after
        changing visibility; highlight can reveal hidden markers, not images.
        """
        if unknown := set(names) - self._region_grids.keys():
            raise ValueError(f"Unknown spectra: {sorted(unknown)}")
        self._hidden = self._region_grids.keys() - names
        for layers in (self._backgrounds, self._erased):
            for name, layer in layers.items():
                if layer.im is not None:
                    layer.im.set_visible(name not in self._hidden)
        self._style_points()

    def highlight(self, name: str | None) -> None:
        """Frame a named input grid and emphasize its enabled marker groups.

        None restores regular visibility and styling. An unknown name raises
        ValueError. Background and erased cell images remain unchanged. Refresh
        only dynamic_artists after this operation.
        """
        if name is not None:
            if name not in self._region_grids:
                raise ValueError(f"Unknown spectrum: {name}")
            flux, freq = self._region_grids[name]
            self._frame.set_bounds(flux.min(), freq.min(), np.ptp(flux), np.ptp(freq))
        self._highlighted = name
        self._frame.set_visible(name is not None)
        self._style_points()

    def _style_points(self) -> None:
        for name, (good, bad) in self._points.items():
            highlighted = name == self._highlighted
            dimmed = self._highlighted is not None and not highlighted
            visible = name not in self._hidden or highlighted
            good.set_visible(visible and self._show_kept)
            bad.set_visible(visible and self._show_erased)
            good.set_alpha(0.18 if dimmed else 1.0)
            bad.set_alpha(0.12 if dimmed else 0.65)
            good.set_zorder(6 if highlighted else 4)
            bad.set_zorder(5 if highlighted else 3)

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
            self._clip_image(layer, visible=background.name not in self._hidden)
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
            self._clip_image(layer, visible=name not in self._hidden)
            self._erased[name] = layer

    def _clip_image(self, layer: NonUniformBackground, *, visible: bool) -> None:
        image = layer.im
        if image is None:
            raise RuntimeError("The spectrum image has not been initialized")
        x0, x1, y0, y1 = image.get_extent()
        # NonUniformImage repeats its edge samples across the axes view.
        # Restrict each layer to its own scan even where another scan is wider.
        rectangle = Path([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
        image.set_clip_path(rectangle, self._axes.transData)
        image.set_visible(visible)

    def show_cursor(
        self, point: BrushPoint | None, radius: tuple[float, float], mode: BrushMode
    ) -> None:
        """Draw the current flux/GHz footprint or hide it when point is None."""
        show_brush_cursor(self._cursor, point, radius, mode)


def _padded(bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = bounds
    margin = 0.02 * (high - low)
    return low - margin, high + margin
