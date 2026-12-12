"""Draggable histogram controls shared by all four Detection tabs."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from qtpy import QtWidgets

from zcu_tools.gui.lifetime import LifetimeScope

from .base import picker_object_name

GrayBound = Literal[0, 1]
_Cut = Literal[0, 1, "threshold"]
_HIT_PIXELS = 12
_OVERLAP_PIXELS = 2


class TwoToneHistogram(FigureCanvasQTAgg):
    """Show cell counts and drag gray limits live, or a source threshold on release."""

    def __init__(
        self,
        scope: LifetimeScope,
        name: str,
        edit_gray: Callable[[GrayBound, float], None],
        edit_threshold: Callable[[float], None] | None = None,
        *,
        threshold_color: str = "black",
    ) -> None:
        """Register gestures in scope and use name as the picker objectName suffix.

        Call edit_gray with bound index (0 lower, 1 upper) and the new value
        during motion. Call edit_threshold with the new value only on release.
        Callbacks receive values in the histogram's x-axis units. Omit the
        threshold callback on tabs without a source cutoff. Use a Matplotlib
        color for the threshold line and handle.
        """
        figure = Figure(figsize=(2.4, 1.5))
        figure.subplots_adjust(left=0.16, right=0.96, top=0.86, bottom=0.27)
        super().__init__(figure)
        self.setObjectName(picker_object_name(name))
        self.setMinimumHeight(150)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self._edit_gray = edit_gray
        self._edit_threshold = edit_threshold
        self._axes = figure.add_subplot()
        self._axes.set_title(
            "Drag gray limits or threshold" if edit_threshold else "Drag gray limits",
            fontsize=8,
        )
        self._axes.set_ylabel("Cells", fontsize=8)
        self._axes.set_yscale("log")
        self._axes.set_ylim(0.8, 10)
        self._axes.tick_params(labelsize=7)
        self._distribution = self._axes.stairs(
            [], [0], color="#808080", fill=True, alpha=0.8
        )
        self._band = self._axes.axvspan(0, 0, color="#e0e0e0", zorder=0)
        self._gray = tuple(
            self._axes.axvline(
                ymin=0.055, color="black", linewidth=1.2, marker="^", markevery=[0]
            )
            for _ in range(2)
        )
        self._threshold_line = self._axes.axvline(
            ymax=0.945,
            linewidth=2.2,
            marker="v",
            markevery=[1],
            color=threshold_color,
            zorder=3,
        )
        self._noise_line = self._axes.axvline(
            color="#404040", linestyle=":", linewidth=0.8
        )
        self._span = (0.0, 1.0)
        self._limits: tuple[float, float] | None = None
        self._threshold = math.nan
        self._noise = math.nan
        self._drag: _Cut | None = None
        self._press_x = 0
        # ADR-0067: The editor scope disables and disconnects histogram callbacks.
        for connection in (
            self.mpl_connect("button_press_event", scope.callback(self._press)),
            self.mpl_connect("motion_notify_event", scope.callback(self._move)),
            self.mpl_connect("button_release_event", scope.callback(self._release)),
        ):
            scope.add_cleanup(
                lambda connection=connection: self.mpl_disconnect(connection)
            )
        self.set_limits(None)
        self._show_source_lines(math.nan, math.nan)

    def set_distribution(
        self,
        values: NDArray[np.float32],
        *,
        label: str,
        threshold: float = math.nan,
        noise: float = math.nan,
    ) -> None:
        """Bin finite values through the 99.5th percentile or twice the source threshold.

        Supply the x-axis label and optional source lines in the values' units.
        Leave threshold and noise as NaN on tabs showing only gray limits.
        Refreshing the distribution cancels any in-progress drag.
        """
        self._drag = None
        self._show_source_lines(threshold, noise)
        finite = values[np.isfinite(values)].astype(np.float64)
        span = (0.0, 1.0)
        if finite.size:
            low, high = float(finite.min()), float(np.percentile(finite, 99.5))
            if math.isfinite(threshold):
                high = max(high, 2 * threshold)
            span = (low, high)
        counts, edges = np.histogram(finite, bins=80, range=span)
        self._distribution.set_data(values=counts, edges=edges, baseline=0.8)
        self._axes.set_ylim(0.8, max(10.0, int(counts.max()) * 1.2))
        self._span = float(edges[0]), float(edges[-1])
        self._axes.set_xlabel(label, fontsize=8)
        self._fit()
        self.draw_idle()

    def set_limits(self, limits: tuple[float, float] | None) -> None:
        """Show the ordered lower and upper gray limits, or hide them if unavailable."""
        self._limits = limits
        self._band.set_visible(limits is not None)
        for line in self._gray:
            line.set_visible(limits is not None)
        if limits is not None:
            for line, value in zip(self._gray, limits, strict=True):
                line.set_xdata([value, value])
            self._band.set_x(limits[0])
            self._band.set_width(limits[1] - limits[0])
        self._fit()
        self.draw_idle()

    def _show_source_lines(self, threshold: float, noise: float) -> None:
        self._threshold, self._noise = threshold, noise
        for line, value in (
            (self._threshold_line, threshold),
            (self._noise_line, noise),
        ):
            line.set_visible(math.isfinite(value))
            line.set_xdata([value, value])

    def _fit(self) -> None:
        # Keep pixels mapped to the same values during a gesture.
        if self._drag is not None:
            return
        low, high = self._span
        markers = [*(self._limits or ())]
        markers.extend(
            value for value in (self._threshold, self._noise) if math.isfinite(value)
        )
        padding = 0.02 * (high - low)
        self._axes.set_xlim(
            min([low, *(value - padding for value in markers)]),
            max([high, *(value + padding for value in markers)]),
        )

    def _press(self, event: MouseEvent) -> None:
        if event.button == MouseButton.LEFT and event.inaxes is self._axes:
            self._drag = self._hit(event)
            self._press_x = event.x

    def _hit(self, event: MouseEvent) -> _Cut | None:
        transform = self._axes.get_xaxis_transform()
        lower, upper = self._limits or (math.nan, math.nan)
        xs = [
            float(transform.transform((value, 0))[0])
            for value in (lower, upper, self._threshold)
        ]
        gray: GrayBound = 0 if event.x < (xs[0] + xs[1]) / 2 else 1
        gray_distance = abs(event.x - xs[gray]) if self._limits else math.inf
        threshold_distance = (
            abs(event.x - xs[2])
            if self._edit_threshold is not None and math.isfinite(self._threshold)
            else math.inf
        )
        nearest = min(gray_distance, threshold_distance)
        if nearest > _HIT_PIXELS:
            return None
        if math.isfinite(self._noise):
            noise_x = float(transform.transform((self._noise, 0))[0])
            noise_distance = abs(event.x - noise_x)
            if noise_distance <= _OVERLAP_PIXELS and noise_distance < nearest:
                return None
        if abs(xs[gray] - xs[2]) <= _OVERLAP_PIXELS:
            above_middle = event.y >= (self._axes.bbox.y0 + self._axes.bbox.y1) / 2
            return "threshold" if above_middle else gray
        return "threshold" if threshold_distance < gray_distance else gray

    def _move(self, event: MouseEvent) -> None:
        if self._drag is None or event.inaxes is not self._axes or event.xdata is None:
            return
        if self._drag == "threshold":
            value = max(0.0, event.xdata)
            self._threshold_line.set_xdata([value, value])
            self.draw_idle()
        elif self._limits is not None:
            lower, upper = self._limits
            value = (
                min(event.xdata, upper) if self._drag == 0 else max(event.xdata, lower)
            )
            self._edit_gray(self._drag, value)

    def _release(self, event: MouseEvent) -> None:
        if event.button != MouseButton.LEFT or self._drag is None:
            return
        if self._drag != "threshold":
            if event.x != self._press_x:
                self._move(event)
            self._drag = None
            return
        self._drag = None
        self._threshold_line.set_xdata([self._threshold, self._threshold])
        self.draw_idle()
        if (
            self._edit_threshold is not None
            and event.inaxes is self._axes
            and event.xdata is not None
            and event.x != self._press_x
        ):
            self._edit_threshold(max(0.0, event.xdata))
