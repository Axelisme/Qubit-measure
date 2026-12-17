"""Tentative grid edits between mouse press and release."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.analysis.fluxdep.stroke import (
    BrushMode,
    BrushPoint,
    BrushStroke,
    apply_grid_stroke,
    points_in_normalized_stroke,
)


class StrokeGesture:
    """Accumulate a pressed brush's geometry and paint only its newest segment.

    Pass a single-vertex press and a callback that updates detached preview
    data, never the Session. Non-singleton presses raise ValueError. Radius
    and mode stay fixed until finish returns the full release payload.
    """

    def __init__(
        self, press: BrushStroke, paint: Callable[[BrushStroke], None]
    ) -> None:
        if len(press.vertices) != 1:
            raise ValueError("press must have one vertex")
        self.radius = press.radius
        self.mode: BrushMode = press.mode
        self._vertices = list(press.vertices)
        self._paint = paint
        self._paint(press)

    def extend(self, point: BrushPoint | None) -> bool:
        """Paint up to a new in-axes vertex; return whether the stroke grew."""
        if point is None or point == self._vertices[-1]:
            return False
        self._paint(BrushStroke((self._vertices[-1], point), self.radius, self.mode))
        self._vertices.append(point)
        return True

    def finish(self, point: BrushPoint | None) -> BrushStroke:
        """Return the full payload, ending at the last valid vertex if outside."""
        vertices = tuple(self._vertices)
        if point is not None and point != vertices[-1]:
            vertices += (point,)
        return BrushStroke(vertices, self.radius, self.mode)


class BrushGesture(StrokeGesture):
    """Preview one Sample stroke against a detached grid mask and restored points.

    The native device/GHz spectrum defines mask cells. mask is edited in place
    and remains tentative; restored file points may be None. Use finish to
    submit the complete geometry instead of either preview.
    """

    def __init__(
        self,
        spectrum: FluxPickInputs,
        mask: NDArray[np.bool_],
        press: BrushStroke,
        saved_points: NativePoints | None,
    ) -> None:
        self._spectrum = spectrum
        self.mask = mask
        self._saved: NativePoints | None = saved_points
        super().__init__(press, self._paint_sample)

    def saved_points(self) -> NativePoints | None:
        """Return the visible file points, if a file selection was supplied."""
        return self._saved

    def _paint_sample(self, stroke: BrushStroke) -> None:
        try:
            apply_grid_stroke(
                self._spectrum.dev_values, self._spectrum.freqs, self.mask, stroke
            )
            self._erase_saved(stroke)
        except ValueError:
            # Release validates the whole stroke; a bad segment is not committed.
            return

    def _erase_saved(self, stroke: BrushStroke) -> None:
        points = self._saved
        if points is None or stroke.mode != "erase":
            return
        # File points have no detector cell indices; test their native coordinates.
        rx, ry = stroke.radius
        hit = points_in_normalized_stroke(
            points["dev_values"],
            points["freqs"],
            stroke=stroke.vertices,
            width=1.0,
            x_bound=(0.0, rx),
            y_bound=(0.0, ry),
        )
        self._saved = {
            "dev_values": points["dev_values"][~hit],
            "freqs": points["freqs"][~hit],
        }
