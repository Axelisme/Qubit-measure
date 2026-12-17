"""Polyline brushes in native axis units, with normalized support for Filter."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class BrushPoint:
    """One finite stroke vertex in the caller's native data-axis units.

    x is a device/flux coordinate; y is a frequency coordinate. Their units
    match the supplied axes or point arrays, without conversion.
    """

    x: float
    y: float


BRUSH_WIDTH_MIN = 0.0

BrushMode = Literal["select", "erase"]


@dataclass(frozen=True)
class BrushTool:
    """Partial brush tool update in the caller's native coordinate system.

    width is a finite nonnegative normalized radius; mode is select or erase.
    None retains the committed value; transitions require at least one field.
    Used by joint-cloud filtering.
    """

    width: float | None = None
    mode: BrushMode | None = None


@dataclass(frozen=True)
class BrushStroke:
    """One complete gesture in native device-or-flux/GHz coordinates.

    vertices is a nonempty finite tuple in the caller's native axes.
    radius gives the two finite, positive semiaxes in x/y units. Mode is
    select (keep) or erase (drop).
    """

    vertices: tuple[BrushPoint, ...]
    radius: tuple[float, float]
    mode: BrushMode


@dataclass(frozen=True)
class NormalizedBrushStroke:
    """Filter gesture with a radius relative to joint plot bounds.

    Vertices are finite flux/GHz pairs, width is a finite nonnegative fraction
    of each axis span, and mode is select or erase.
    """

    vertices: tuple[BrushPoint, ...]
    width: float
    mode: BrushMode


def apply_grid_stroke(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    mask: NDArray[np.bool_],
    stroke: BrushStroke,
) -> None:
    """Paint an x-major bool grid using the stroke's native-axis semiaxes.

    Each axis is a finite 1-D vector with distinct endpoints. Vertices may
    lie outside the grid. Include cell centers in the swept ellipse, including
    its boundary. Invalid masks, strokes or unrepresentable geometry raise
    ValueError without modifying the mask.
    """
    _axis_span(xs, "xs")
    _axis_span(ys, "ys")
    if len(stroke.radius) != 2 or not all(
        not isinstance(value, bool) and isfinite(value) and value > 0
        for value in stroke.radius
    ):
        raise ValueError("radius must have finite positive semiaxes")
    _paint_grid(
        xs,
        ys,
        mask,
        NormalizedBrushStroke(stroke.vertices, 1.0, stroke.mode),
        stroke.radius,
    )


def apply_normalized_grid_stroke(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    mask: NDArray[np.bool_],
    stroke: NormalizedBrushStroke,
    *,
    bounds: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    """Paint a Filter grid; joint bounds set scale, not clipping.

    The axes and mask follow apply_grid_stroke's grid contract. A zero width
    touches only centers on the stroke. Invalid grids, bounds or geometry
    raise ValueError before mutation.
    """
    _axis_span(xs, "xs")
    _axis_span(ys, "ys")
    spans = (_bound_span(bounds[0], "x_bound"), _bound_span(bounds[1], "y_bound"))
    _paint_grid(xs, ys, mask, stroke, spans)


def _paint_grid(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    mask: NDArray[np.bool_],
    stroke: NormalizedBrushStroke,
    spans: tuple[float, float],
) -> None:
    if mask.dtype != np.bool_ or mask.shape != (xs.size, ys.size):
        raise ValueError(
            "mask must be boolean and its shape must match (len(xs), len(ys))"
        )
    if stroke.mode not in ("select", "erase"):
        raise ValueError("mode must be select or erase")
    _validate_stroke(stroke.vertices, stroke.width)
    membership = np.zeros(mask.shape, dtype=np.bool_)
    for start, end, direction in _segments(stroke.vertices, spans):
        start_offsets = _offsets(xs, ys, start, spans)
        end_offsets = _offsets(xs, ys, end, spans)
        _include_grid_segment(
            membership, start_offsets, end_offsets, direction, stroke.width
        )
    mask[membership] = stroke.mode == "select"


def points_in_normalized_stroke(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    *,
    stroke: Sequence[BrushPoint],
    width: float,
    x_bound: tuple[float, float],
    y_bound: tuple[float, float],
) -> NDArray[np.bool_]:
    """Return which points lie within a normalized radius of a polyline.

    xs and ys are same-shaped finite 1D arrays in native axis units. stroke is
    a nonempty finite sequence in those units. Each bound pair has distinct
    finite endpoints (either order) and sets scale, not clipping. width is a
    finite nonnegative normalized radius. A single vertex is a disk; a zero
    radius affects only points on the stroke. No input is mutated. ValueError
    rejects invalid shapes, bounds, strokes, widths or unrepresentable normalized
    coordinates or segment lengths. An empty cloud returns an empty bool array.
    """
    if xs.shape != ys.shape:
        raise ValueError("xs and ys must have the same shape")
    if xs.ndim != 1:
        raise ValueError("xs and ys must be 1D arrays")
    if not np.isfinite(xs).all() or not np.isfinite(ys).all():
        raise ValueError("xs and ys must be finite")
    spans = (_bound_span(x_bound, "x_bound"), _bound_span(y_bound, "y_bound"))
    _validate_stroke(stroke, width)
    membership = np.zeros(xs.shape, dtype=np.bool_)
    for start, end, direction in _segments(stroke, spans):
        membership |= (
            _segment_distances(
                _offsets(xs, ys, start, spans), _offsets(xs, ys, end, spans), direction
            )
            <= width
        )
    return membership


def _bound_span(bound: tuple[float, float], name: str) -> float:
    """Validate finite distinct endpoints and return their absolute span."""
    if not all(isfinite(value) for value in bound):
        raise ValueError(f"{name} endpoints must be finite")
    span = abs(bound[1] - bound[0])
    if span == 0 or not isfinite(span):
        raise ValueError(f"{name} span must be finite and non-zero")
    return span


def _axis_span(axis: NDArray[np.float64], name: str) -> float:
    """Validate a finite 1D grid axis and return its absolute endpoint span."""
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(f"{name} axis must be 1D with at least two entries")
    if not np.isfinite(axis).all():
        raise ValueError(f"{name} axis must be finite")
    return _bound_span((float(axis[0]), float(axis[-1])), name)


def _validate_stroke(stroke: Sequence[BrushPoint], width: float) -> None:
    if not isfinite(width) or width < BRUSH_WIDTH_MIN:
        raise ValueError("width must be finite and non-negative")
    if not stroke:
        raise ValueError("stroke must be nonempty")
    for point in stroke:
        if not isfinite(point.x) or not isfinite(point.y):
            raise ValueError("stroke vertices must be finite")


def _segments(
    stroke: Sequence[BrushPoint], spans: tuple[float, float]
) -> Iterator[tuple[BrushPoint, BrushPoint, tuple[float, float]]]:
    if len(stroke) == 1:
        yield stroke[0], stroke[0], (0.0, 0.0)
    for start, end in zip(stroke[:-1], stroke[1:], strict=True):
        dx = (end.x - start.x) / spans[0]
        dy = (end.y - start.y) / spans[1]
        length = hypot(dx, dy)
        if not isfinite(length):
            raise ValueError("normalized stroke segment length must be finite")
        direction = (dx / length, dy / length) if length else (0.0, 0.0)
        yield start, end, direction


_Offsets = tuple[NDArray[np.float64], NDArray[np.float64]]


def _offsets(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    point: BrushPoint,
    spans: tuple[float, float],
) -> _Offsets:
    with np.errstate(over="ignore"):
        dx, dy = (xs - point.x) / spans[0], (ys - point.y) / spans[1]
    if not np.isfinite(dx).all() or not np.isfinite(dy).all():
        raise ValueError("normalized stroke coordinates must be finite")
    return dx, dy


def _segment_distances(
    start: _Offsets, end: _Offsets, direction: tuple[float, float]
) -> NDArray[np.float64]:
    sx, sy = start
    ex, ey = end
    ux, uy = direction
    # Dot products locate the closest part of the segment. The absolute cross
    # product with the unit direction is the perpendicular distance inside it.
    # An overflowing distance exceeds every valid (finite) radius.
    with np.errstate(over="ignore"):
        if direction == (0.0, 0.0):
            return np.hypot(sx, sy)
        return np.where(
            sx * ux + sy * uy <= 0,
            np.hypot(sx, sy),
            np.where(
                ex * ux + ey * uy >= 0, np.hypot(ex, ey), np.abs(sx * uy - sy * ux)
            ),
        )


def _include_grid_segment(
    membership: NDArray[np.bool_],
    start: _Offsets,
    end: _Offsets,
    direction: tuple[float, float],
    width: float,
) -> None:
    # Exclude axes outside the segment's radius-expanded bounding box before
    # broadcasting. The crop is conservative even on a nonuniform grid.
    sx, sy = start
    ex, ey = end
    xs_in_box = (np.minimum(sx, ex) <= width) & (np.maximum(sx, ex) >= -width)
    ys_in_box = (np.minimum(sy, ey) <= width) & (np.maximum(sy, ey) >= -width)
    grid = np.ix_(xs_in_box, ys_in_box)
    membership[grid] |= (
        _segment_distances(
            (sx[xs_in_box, None], sy[None, ys_in_box]),
            (ex[xs_in_box, None], ey[None, ys_in_box]),
            direction,
        )
        <= width
    )
