"""Normalized polyline brushes shared by grid-mask and point-cloud callers."""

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
    Both grid picking and joint-cloud filtering use this payload.
    """

    width: float | None = None
    mode: BrushMode | None = None


@dataclass(frozen=True)
class BrushStroke:
    """One complete gesture in native device-or-flux/GHz coordinates.

    vertices is a nonempty finite tuple in the caller's native axes.
    width is a finite nonnegative normalized radius; mode is select or erase.
    Both brush plugins use this payload.
    """

    vertices: tuple[BrushPoint, ...]
    width: float
    mode: BrushMode


def apply_mask_stroke(
    dev_values: NDArray[np.float64],
    freqs: NDArray[np.float64],
    mask: NDArray[np.bool_],
    stroke: Sequence[BrushPoint],
    width: float,
    *,
    select: bool,
) -> None:
    """Select or erase grid cells within a normalized radius of a polyline.

    Axes are finite 1D arrays with at least two entries and distinct endpoints.
    mask has shape (len(dev_values), len(freqs)). stroke is nonempty and finite,
    in native axis units. Each axis is scaled by its absolute endpoint span;
    width is a finite nonnegative radius in those units. A single vertex is a
    disk; zero radius affects only points on the stroke. Out-of-bounds vertices
    are allowed. select=True adds and False erases in place. ValueError rejects
    invalid shapes, strokes, widths or unrepresentable normalized coordinates
    or segment lengths before modifying mask. Axes and stroke are not modified.
    """
    spans = (_axis_span(dev_values, "dev_values"), _axis_span(freqs, "freqs"))
    if mask.shape != (dev_values.size, freqs.size):
        raise ValueError("mask shape must match (len(dev_values), len(freqs))")
    _validate_stroke(stroke, width)
    membership = np.zeros(mask.shape, dtype=np.bool_)
    for start, end, direction in _segments(stroke, spans):
        start_offsets = _offsets(dev_values, freqs, start, spans)
        end_offsets = _offsets(dev_values, freqs, end, spans)
        _include_grid_segment(membership, start_offsets, end_offsets, direction, width)
    mask[membership] = select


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
