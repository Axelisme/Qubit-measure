"""Tentative Sample edits between mouse press and release."""

from __future__ import annotations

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


class BrushGesture:
    """Preview one stroke without committing the picker Session.

    Pass the spectrum, a detached bool mask to edit in place, a single-vertex
    stroke for the press, and any restored file points. radius and mode stay
    fixed from the press through release. mask is the current preview only;
    use finish to submit the geometry rather than this mask. A press with
    anything other than one vertex raises ValueError.
    """

    def __init__(
        self,
        spectrum: FluxPickInputs,
        mask: NDArray[np.bool_],
        press: BrushStroke,
        saved_points: NativePoints | None,
    ) -> None:
        if len(press.vertices) != 1:
            raise ValueError("press must have one vertex")
        self._spectrum = spectrum
        self.mask = mask
        self.radius = press.radius
        self.mode: BrushMode = press.mode
        self._vertices = list(press.vertices)
        self._saved: NativePoints | None = saved_points
        self._paint(press.vertices)

    def extend(self, point: BrushPoint | None) -> bool:
        """Paint up to a new in-axes vertex; return whether the stroke grew."""
        if point is None or point == self._vertices[-1]:
            return False
        self._paint((self._vertices[-1], point))
        self._vertices.append(point)
        return True

    def finish(self, point: BrushPoint | None) -> BrushStroke:
        """Return the full payload, ending at the last valid vertex if outside."""
        vertices = tuple(self._vertices)
        if point is not None and point != vertices[-1]:
            vertices += (point,)
        return BrushStroke(vertices, self.radius, self.mode)

    def saved_points(self) -> NativePoints | None:
        """Return the visible file points, if a file selection was supplied."""
        return self._saved

    def _paint(self, vertices: tuple[BrushPoint, ...]) -> None:
        stroke = BrushStroke(vertices, self.radius, self.mode)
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
