"""Multi-spectrum region editing and point selection in calibrated flux/GHz."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ._cross_selection_inputs import (
    CrossSelectionBackground as CrossSelectionBackground,
)
from ._cross_selection_inputs import (
    CrossSelectionInputs as CrossSelectionInputs,
)
from ._cross_selection_inputs import (
    CrossSelectionSpectrum as CrossSelectionSpectrum,
)
from ._cross_selection_inputs import validate_finite_number
from .processing import downsample_points
from .stroke import (
    BRUSH_WIDTH_MIN,
    BrushMode,
    BrushPoint,
    BrushTool,
    NormalizedBrushStroke,
    apply_normalized_grid_stroke,
)

MIN_DISTANCE_MIN = 0.0


@dataclass(frozen=True, slots=True)
class CrossSelectionChange:
    """One before-image, not an undo stack.

    regions is the prior per-spectrum region mapping; min_distance is its
    normalized downsample distance. vertices is the latest calibrated flux/GHz
    stroke (empty for distance/fill mutations). width is its normalized radius
    or zero.
    """

    regions: Mapping[str, NDArray[np.bool_]]
    min_distance: float
    vertices: tuple[BrushPoint, ...] = ()
    width: float = 0.0


@dataclass(frozen=True, slots=True)
class CrossSelectionState:
    """Committed region masks, downsample distance and brush tool.

    regions maps spectrum names to bool masks on their raw device × GHz grids.
    A missing name is all selected. A spectrum that currently has no points
    may retain its stored mask. min_distance and width are finite nonnegative
    normalized values; width is the radius. mode is select or erase.
    last_change is the prior selection and gesture for Show changes, or None.
    """

    regions: Mapping[str, NDArray[np.bool_]]
    min_distance: float = 0.0
    width: float = 0.05
    mode: BrushMode = "erase"
    last_change: CrossSelectionChange | None = None


@dataclass(frozen=True, slots=True)
class CrossSelectionResult:
    """Detached calibrated coordinates and kept masks in spectrum/point order.

    fluxs/freqs are the concatenated *full* cloud, including coincident points.
    selected has one boolean point mask for each input spectrum. min_distance
    is the applied normalized distance. All-false or empty results are valid.
    """

    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    selected: tuple[NDArray[np.bool_], ...]
    min_distance: float

    @property
    def point_mask(self) -> NDArray[np.bool_]:
        """Return the masks concatenated in full-cloud order for display."""
        return (
            np.concatenate(self.selected)
            if self.selected
            else np.empty(0, dtype=np.bool_)
        )


@dataclass(frozen=True, slots=True)
class CrossSelectionView:
    """Detached state, kept points and point changes for a render.

    state is the committed snapshot; result is the current point projection.
    added_points/removed_points are (N, 2) flux/GHz arrays comparing kept indices
    on the same current cloud, preserving coincident identities. stroke_vertices
    and stroke_width describe the relevant gesture (empty/zero without one).
    """

    state: CrossSelectionState
    result: CrossSelectionResult
    added_points: NDArray[np.float64]
    removed_points: NDArray[np.float64]
    stroke_vertices: tuple[BrushPoint, ...] = ()
    stroke_width: float = 0.0


def make_cross_selection_state(
    inputs: CrossSelectionInputs,
    *,
    regions: Mapping[str, NDArray[np.bool_]] | None = None,
    min_distance: float = 0.0,
    width: float = 0.05,
    mode: BrushMode = "erase",
) -> CrossSelectionState:
    """Make a detached seed from regions, defaulting missing masks to all selected.

    Seed masks are indexed by name and shaped like the raw grid. Distance and
    radius must be finite and nonnegative; invalid values, modes and masks raise
    ValueError. The seed has no previous change.
    """
    supplied = {} if regions is None else regions
    state = CrossSelectionState(supplied, min_distance, width, mode)
    _validate_state(inputs, state)
    return replace(state, regions=_copy_regions(supplied))


def set_cross_selection_distance(
    inputs: CrossSelectionInputs, state: CrossSelectionState, min_distance: float
) -> CrossSelectionState:
    """Set a finite nonnegative distance, retaining regions/tool and recording change.

    Reject bool numbers and invalid state with ValueError without mutation.
    """
    _validate_state(inputs, state)
    validate_min_distance(min_distance)
    return replace(
        state,
        regions=_copy_regions(state.regions),
        min_distance=min_distance,
        last_change=_before_image(state),
    )


def set_cross_selection_tool(
    inputs: CrossSelectionInputs, state: CrossSelectionState, tool: BrushTool
) -> CrossSelectionState:
    """Apply a nonempty partial width/mode update, retaining regions/last_change.

    None retains the field; radius width is finite and nonnegative; mode is
    select/erase. Empty/invalid update or state raises ValueError atomically.
    """
    _validate_state(inputs, state)
    if tool.width is None and tool.mode is None:
        raise ValueError("tool update must include width or mode")
    width = state.width if tool.width is None else tool.width
    mode = state.mode if tool.mode is None else tool.mode
    _number(width, "width")
    _validate_mode(mode)
    return replace(_detach_state(state), width=width, mode=mode)


def stroke_cross_selection_state(
    inputs: CrossSelectionInputs,
    state: CrossSelectionState,
    stroke: NormalizedBrushStroke,
) -> CrossSelectionState:
    """Brush each grid's calibrated cell centers within the joint normalized radius.

    The grid indices stay in native order, even with a negative period. Set
    the gesture tool and record before-image/geometry. Invalid inputs, state,
    vertices or tool raise ValueError without mutation.
    """
    _validate_state(inputs, state)
    _number(stroke.width, "width")
    _validate_mode(stroke.mode)
    _validate_vertices(stroke.vertices)
    regions = _copy_regions(state.regions)
    for spectrum in inputs.spectrums:
        region = regions.get(spectrum.name)
        if region is None:
            region = np.ones(
                (spectrum.dev_values.size, spectrum.freqs.size), dtype=np.bool_
            )
        apply_normalized_grid_stroke(
            spectrum.grid_fluxs(),
            spectrum.freqs,
            region,
            stroke,
            bounds=(inputs.flux_bound, inputs.freq_bound),
        )
        regions[spectrum.name] = region
    return replace(
        state,
        regions=regions,
        width=stroke.width,
        mode=stroke.mode,
        last_change=replace(
            _before_image(state), vertices=stroke.vertices, width=stroke.width
        ),
    )


def fill_cross_selection_state(
    inputs: CrossSelectionInputs, state: CrossSelectionState, *, select: bool
) -> CrossSelectionState:
    """Select/erase every cell of the current spectra, retaining distance/tool.

    Record one previous selection. select must be bool; invalid state or
    select raises ValueError without mutation.
    """
    _validate_state(inputs, state)
    _validate_boolean(select, "select")
    regions = _copy_regions(state.regions)
    for spectrum in inputs.spectrums:
        regions[spectrum.name] = np.full(
            (spectrum.dev_values.size, spectrum.freqs.size), select, dtype=np.bool_
        )
    return replace(state, regions=regions, last_change=_before_image(state))


def select_points(
    inputs: CrossSelectionInputs,
    regions: Mapping[str, NDArray[np.bool_]],
    min_distance: float,
) -> tuple[NDArray[np.bool_], ...]:
    """Return kept-point masks in inputs.spectrums order, without mutation.

    Find the nearest cell center independently in native device and GHz units.
    Ties choose the lower coordinate. Missing names use all cells; names not in
    inputs have no effect. Downsample eligible points jointly in normalized
    flux/GHz if distance is positive. Thinning uses spectrum names, so reordering
    the spectra does not change which points are kept. Invalid masks or distance
    raise ValueError.
    """
    _validate_regions(inputs, regions)
    validate_min_distance(min_distance)
    selected = tuple(
        _points_in_region(spectrum, regions.get(spectrum.name))
        for spectrum in inputs.spectrums
    )
    if min_distance > 0 and any(kept.any() for kept in selected):
        _downsample_regions(inputs, selected, min_distance)
    return selected


def analyze_cross_selection(
    inputs: CrossSelectionInputs, state: CrossSelectionState
) -> CrossSelectionResult:
    """Project the current cloud with region lookup followed by joint downsampling.

    Validates state (including tool and before-image) and returns detached
    coordinates and masks. Invalid state raises ValueError without mutation.
    """
    _validate_state(inputs, state)
    return CrossSelectionResult(
        _join_vectors(tuple(s.point_fluxs() for s in inputs.spectrums)),
        _join_vectors(tuple(s.points["freqs"] for s in inputs.spectrums)),
        select_points(inputs, state.regions, state.min_distance),
        state.min_distance,
    )


def project_cross_selection(
    inputs: CrossSelectionInputs,
    state: CrossSelectionState,
    *,
    previous: CrossSelectionState | None = None,
) -> CrossSelectionView:
    """Project detached state/result and kept-index changes without mutation.

    Explicit previous overrides last_change, including gesture display, for Undo
    inverse. No before-image means empty changes. Invalid states raise ValueError.
    """
    result = analyze_cross_selection(inputs, state)
    change = state.last_change
    if previous is not None:
        _validate_state(inputs, previous)
        trace = previous.last_change
        change = CrossSelectionChange(
            previous.regions,
            previous.min_distance,
            trace.vertices if trace is not None else (),
            trace.width if trace is not None else 0.0,
        )
    if change is None:
        empty = np.empty((0, 2), dtype=np.float64)
        return CrossSelectionView(_detach_state(state), result, empty, empty.copy())
    prior = select_points(inputs, change.regions, change.min_distance)
    before = np.concatenate(prior) if prior else np.empty(0, dtype=np.bool_)
    kept = result.point_mask
    points = np.column_stack((result.fluxs, result.freqs))
    return CrossSelectionView(
        _detach_state(state),
        result,
        points[kept & ~before],
        points[before & ~kept],
        change.vertices,
        change.width,
    )


def validate_region_mask(mask: NDArray[np.bool_], shape: tuple[int, ...]) -> None:
    """Check for an unmasked bool array with the supplied raw grid shape.

    Raise ValueError before any mutation if dtype or shape does not match.
    """
    if mask.dtype != np.bool_ or mask.shape != shape or np.ma.isMaskedArray(mask):
        raise ValueError(f"region mask must be a bool array of grid shape {shape}")


def validate_min_distance(min_distance: float) -> None:
    """Reject bool, nonfinite or negative normalized distances with ValueError."""
    _number(min_distance, "min_distance", MIN_DISTANCE_MIN)


def _points_in_region(
    spectrum: CrossSelectionSpectrum, region: NDArray[np.bool_] | None
) -> NDArray[np.bool_]:
    if region is None:
        return np.ones(spectrum.points["freqs"].size, dtype=np.bool_)
    x = _nearest_cells(spectrum.dev_values, spectrum.points["dev_values"])
    y = _nearest_cells(spectrum.freqs, spectrum.points["freqs"])
    return region[x, y]


def _nearest_cells(
    axis: NDArray[np.float64], points: NDArray[np.float64]
) -> NDArray[np.intp]:
    descending = axis[0] > axis[-1]
    ascending = axis[::-1] if descending else axis
    right = np.searchsorted(ascending, points).clip(1, axis.size - 1)
    left = right - 1
    nearest = np.where(
        points - ascending[left] <= ascending[right] - points, left, right
    )
    return axis.size - 1 - nearest if descending else nearest


def _join_vectors(parts: tuple[NDArray[np.float64], ...]) -> NDArray[np.float64]:
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def _downsample_regions(
    inputs: CrossSelectionInputs,
    selected: tuple[NDArray[np.bool_], ...],
    distance: float,
) -> None:
    # The seeded thinning permutes indices, so make those indices independent
    # of the editable collection order without rearranging the returned masks.
    pairs = sorted(
        zip(inputs.spectrums, selected, strict=True), key=lambda p: p[0].name
    )
    xs = _join_vectors(tuple(s.point_fluxs()[kept] for s, kept in pairs))
    ys = _join_vectors(tuple(s.points["freqs"][kept] for s, kept in pairs))
    x0, x1 = inputs.flux_bound
    y0, y1 = inputs.freq_bound
    sparse = downsample_points((xs - x0) / (x1 - x0), (ys - y0) / (y1 - y0), distance)
    offset = 0
    for _, kept in pairs:
        end = offset + int(np.count_nonzero(kept))
        kept[kept] = sparse[offset:end]
        offset = end


def _validate_boolean(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool")


def _number(value: float, name: str, lower: float = BRUSH_WIDTH_MIN) -> None:
    validate_finite_number(value, name)
    if value < lower:
        raise ValueError(f"{name} must be non-negative")


def _validate_mode(mode: BrushMode) -> None:
    if mode not in ("select", "erase"):
        raise ValueError("mode must be select or erase")


def _validate_vertices(vertices: tuple[BrushPoint, ...]) -> None:
    if not vertices:
        raise ValueError("stroke vertices must be a nonempty tuple")
    for point in vertices:
        validate_finite_number(point.x, "stroke x")
        validate_finite_number(point.y, "stroke y")


def _validate_regions(
    inputs: CrossSelectionInputs, regions: Mapping[str, NDArray[np.bool_]]
) -> None:
    for spectrum in inputs.spectrums:
        if spectrum.name in regions:
            validate_region_mask(
                regions[spectrum.name], (spectrum.dev_values.size, spectrum.freqs.size)
            )


def _validate_state(inputs: CrossSelectionInputs, state: CrossSelectionState) -> None:
    _validate_regions(inputs, state.regions)
    validate_min_distance(state.min_distance)
    _number(state.width, "width")
    _validate_mode(state.mode)
    change = state.last_change
    if change is not None:
        _validate_regions(inputs, change.regions)
        validate_min_distance(change.min_distance)
        _number(change.width, "stroke width")
        if change.vertices:
            _validate_vertices(change.vertices)
        elif change.width != 0:
            raise ValueError("stroke width without vertices must be zero")


def _copy_regions(
    regions: Mapping[str, NDArray[np.bool_]],
) -> dict[str, NDArray[np.bool_]]:
    return {name: mask.copy() for name, mask in regions.items()}


def _before_image(state: CrossSelectionState) -> CrossSelectionChange:
    return CrossSelectionChange(_copy_regions(state.regions), state.min_distance)


def _detach_state(state: CrossSelectionState) -> CrossSelectionState:
    change = state.last_change
    if change is not None:
        change = replace(change, regions=_copy_regions(change.regions))
    return replace(state, regions=_copy_regions(state.regions), last_change=change)
