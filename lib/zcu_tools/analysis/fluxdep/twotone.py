"""Captured TwoTone brush state, transitions and deterministic point projections."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, replace
from sys import float_info

import numpy as np
from numpy.typing import NDArray

from .stroke import (
    BRUSH_WIDTH_MAX,
    BRUSH_WIDTH_MIN,
    BrushMode,
    BrushPoint,
    BrushStroke,
    BrushTool,
    apply_mask_stroke,
)
from .twotone_detect import (
    SourcePoints,
    TwoToneDetection,
    TwoToneDetectorParams,
    TwoToneInputs,
    detect_twotone,
    validate_twotone_params,
)

_DEFAULT_PARAMS = TwoToneDetectorParams()


@dataclass(frozen=True)
class TwoTonePickChange:
    """Bounded before-image and brush geometry for the latest analysis mutation.

    mask is the prior boolean device-major selection; params holds the prior
    detector settings. vertices is empty for
    settings/fill mutations, otherwise the most recent native-axis stroke.
    width is that stroke's normalized radius, or zero without stroke geometry.
    """

    mask: NDArray[np.bool_]
    params: TwoToneDetectorParams
    vertices: tuple[BrushPoint, ...] = ()
    width: float = 0.0


@dataclass(frozen=True)
class TwoTonePickState:
    """Complete detached selection and tools for one captured TwoTone spectrum.

    mask has shape (N_device,N_frequency), dtype bool; True keeps a point.
    params controls full-spectrum detection. width is a normalized radius in
    [0,0.1], mode is select/erase. last_change is the bounded before-image for
    rendering the latest analysis mutation, or None before the first mutation.
    """

    mask: NDArray[np.bool_]
    params: TwoToneDetectorParams = _DEFAULT_PARAMS
    width: float = 0.05
    mode: BrushMode = "erase"
    last_change: TwoTonePickChange | None = None


@dataclass(frozen=True)
class TwoTonePickResult:
    """Selected points, as paired 1D float arrays ascending by device.

    dev_values uses native device units; freqs uses GHz. Empty arrays are a
    successful empty selection.
    """

    dev_values: NDArray[np.float64]
    freqs: NDArray[np.float64]


@dataclass(frozen=True)
class TwoTonePickView:
    """Detached projection of one exact captured state and its latest change.

    state is the projected snapshot; result is its visible points. detection
    holds the unmasked detector output, including both backgrounds and applied
    criteria. hidden_points counts merged points outside the selection;
    erased_cells counts all cells outside it.
    added_points/removed_points are float (N,2) arrays with device/GHz columns.
    mask_added/mask_removed count cells changed against the comparison mask.
    stroke_vertices/stroke_width describe the applicable latest gesture in
    native axes/normalized radius, or empty/zero without a matching stroke.
    Without last_change or explicit previous state, changes are empty/zero.
    """

    state: TwoTonePickState
    result: TwoTonePickResult
    detection: TwoToneDetection
    hidden_points: int
    erased_cells: int
    added_points: NDArray[np.float64]
    removed_points: NDArray[np.float64]
    mask_added: int
    mask_removed: int
    stroke_vertices: tuple[BrushPoint, ...] = ()
    stroke_width: float = 0.0


def nfa_to_exponent(nfa: float) -> float:
    """Return x for NFA = 10**(-x); nonpositive or nonfinite NFA raises ValueError."""
    if not 0 < nfa < math.inf:
        raise ValueError("NFA must be finite and positive")
    return 0.0 - math.log10(nfa)


def nfa_exponent_bounds(tests: float) -> tuple[float, float]:
    """Return inclusive x limits for a source's nonnegative test count.

    With no tests, only the representable positive float range limits NFA.
    """
    return nfa_to_exponent(tests or float_info.max), nfa_to_exponent(math.ulp(0.0))


def exponent_to_nfa(exponent: float, tests: float) -> float:
    """Convert x to NFA = 10**(-x), using the source's nonnegative test count.

    Raise ValueError with the allowed x range if exponent is outside the
    bounds for this test count (zero means there are no tests).
    """
    minimum, maximum = nfa_exponent_bounds(tests)
    if not minimum <= exponent <= maximum:
        raise ValueError(f"Enter x in [{minimum}, {maximum}]")
    upper_nfa = tests or float_info.max
    if exponent == minimum:
        return upper_nfa
    # Logarithms and exponentiation need not round in opposite directions.
    return min(upper_nfa, 10.0**-exponent)


def make_twotone_state(
    inputs: TwoToneInputs,
    params: TwoToneDetectorParams = _DEFAULT_PARAMS,
    width: float = 0.05,
    mode: BrushMode = "erase",
) -> TwoTonePickState:
    """Select all input cells with the supplied detector params and brush tools.

    Width is a normalized radius. Invalid tools or detector parameters raise
    ValueError. No detection runs.
    """
    validate_twotone_params(inputs, params)
    state = TwoTonePickState(
        np.ones(inputs.spectrum.signals.shape, dtype=np.bool_), params, width, mode
    )
    _validate_state(inputs, state)
    return state


def set_twotone_settings(
    inputs: TwoToneInputs, state: TwoTonePickState, params: TwoToneDetectorParams
) -> TwoTonePickState:
    """Replace all detector params without changing the selection or tools.

    Return detached state with a bounded before-image. ValueError rejects an
    invalid mask, brush or detector parameters. No detection runs.
    """
    _validate_state(inputs, state)
    validate_twotone_params(inputs, params)
    return replace(
        state, mask=state.mask.copy(), params=params, last_change=_before_image(state)
    )


def set_twotone_tool(
    inputs: TwoToneInputs, state: TwoTonePickState, params: BrushTool
) -> TwoTonePickState:
    """Return detached tools while retaining last_change; ValueError rejects invalid input."""
    _validate_state(inputs, state)
    if params.width is None and params.mode is None:
        raise ValueError("tool must provide width or mode")
    candidate = replace(
        deepcopy(state),
        width=state.width if params.width is None else params.width,
        mode=state.mode if params.mode is None else params.mode,
    )
    _validate_state(inputs, candidate)
    return candidate


def stroke_twotone_state(
    inputs: TwoToneInputs, state: TwoTonePickState, params: BrushStroke
) -> TwoTonePickState:
    """Paint once via apply_mask_stroke, update tools and record the before-image.

    Validate the complete sampling budget before painting. Return detached
    state; ValueError leaves state/inputs unchanged for every invalid gesture.
    """
    _number(params.width, "width", BRUSH_WIDTH_MIN, BRUSH_WIDTH_MAX)
    if params.mode not in ("select", "erase"):
        raise ValueError("mode must be select or erase")
    candidate = set_twotone_tool(inputs, state, BrushTool(params.width, params.mode))
    _validate_vertices(params.vertices)
    spectrum = inputs.spectrum
    apply_mask_stroke(
        spectrum.dev_values,
        spectrum.freqs,
        candidate.mask,
        params.vertices,
        params.width,
        select=params.mode == "select",
    )
    return replace(
        candidate,
        last_change=replace(
            _before_image(state), vertices=tuple(params.vertices), width=params.width
        ),
    )


def fill_twotone_state(
    inputs: TwoToneInputs, state: TwoTonePickState, *, select: bool
) -> TwoTonePickState:
    """Return filled/cleared mask with prior selection recorded, retaining tools.

    select=True fills, False clears. ValueError rejects invalid state or a
    non-bool select value; caller-owned state and arrays are unchanged.
    """
    _validate_state(inputs, state)
    if type(select) is not bool:
        raise ValueError("select must be a bool")
    candidate = deepcopy(state)
    candidate.mask.fill(select)
    return replace(candidate, last_change=_before_image(state))


def analyze_twotone_pick(
    inputs: TwoToneInputs, state: TwoTonePickState
) -> TwoTonePickResult:
    """Return sorted detector points in the selection, including an empty mask.

    Apply the mask after full-spectrum detection and merging. Reuse detector
    stages on inputs, not GUI previews. ValueError rejects invalid inputs/state.
    """
    _validate_state(inputs, state)
    return _selected_points(detect_twotone(inputs, state.params), state.mask)


def filter_twotone_source_points(
    points: SourcePoints, mask: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return native device values and GHz in source order within a selection.

    The boolean mask must cover the spectrum from which points were detected.
    True keeps that cell's point. The returned arrays are detached.
    """
    keep = mask[points.trace, points.freq_index]
    return points.dev_values[keep], points.freqs[keep]


def _selected_points(
    detection: TwoToneDetection, mask: NDArray[np.bool_]
) -> TwoTonePickResult:
    if mask.all():
        devs, freqs = detection.points
        return TwoTonePickResult(devs.copy(), freqs.copy())
    devs = []
    freqs_by_source = []
    for source in (detection.source1, detection.source2):
        device, frequency = filter_twotone_source_points(source.points, mask)
        devs.append(device)
        freqs_by_source.append(frequency)
    devices = np.concatenate(devs)
    frequencies = np.concatenate(freqs_by_source)
    order = np.argsort(devices, kind="stable")
    return TwoTonePickResult(devices[order], frequencies[order])


def project_twotone_pick(
    inputs: TwoToneInputs,
    state: TwoTonePickState,
    *,
    previous: TwoTonePickState | None = None,
) -> TwoTonePickView:
    """Compute exact result and positional/mask changes from previous or last_change.

    An explicit previous snapshot overrides the stored before-image, including
    for Undo feedback. Keep gesture geometry only if last_change matches that
    before-image. Preserve added/removed counts separately and exact state.
    ValueError rejects invalid snapshots. This query never creates history.
    The current settings run last so a subsequent Finish can reuse the stages.
    """
    _validate_state(inputs, state)
    change = state.last_change
    if previous is None and change is not None:
        previous = replace(
            state,
            mask=change.mask,
            params=change.params,
            last_change=None,
        )
    prior = None
    if previous is not None:
        _validate_state(inputs, previous)
        if previous.params != state.params:
            prior = analyze_twotone_pick(inputs, previous)
    detection = detect_twotone(inputs, state.params)
    result = _selected_points(detection, state.mask)
    added = np.empty((0, 2), dtype=np.float64)
    removed = np.empty((0, 2), dtype=np.float64)
    mask_added = mask_removed = 0
    vertices: tuple[BrushPoint, ...] = ()
    width = 0.0
    if previous is not None:
        if prior is None:
            prior = _selected_points(detection, previous.mask)
        current_points = list(
            zip(result.dev_values.tolist(), result.freqs.tolist(), strict=True)
        )
        prior_points = list(
            zip(prior.dev_values.tolist(), prior.freqs.tolist(), strict=True)
        )
        current_set, prior_set = set(current_points), set(prior_points)
        added = np.array(
            [p for p in current_points if p not in prior_set], dtype=np.float64
        ).reshape(-1, 2)
        removed = np.array(
            [p for p in prior_points if p not in current_set], dtype=np.float64
        ).reshape(-1, 2)
        mask_added = int(np.count_nonzero(state.mask & ~previous.mask))
        mask_removed = int(np.count_nonzero(previous.mask & ~state.mask))
        if change is not None and (
            np.array_equal(change.mask, previous.mask)
            and change.params == previous.params
        ):
            vertices, width = change.vertices, change.width
    return TwoTonePickView(
        state=deepcopy(state),
        result=result,
        detection=detection,
        hidden_points=int(detection.points[0].size - result.dev_values.size),
        erased_cells=int(state.mask.size - np.count_nonzero(state.mask)),
        added_points=added,
        removed_points=removed,
        mask_added=mask_added,
        mask_removed=mask_removed,
        stroke_vertices=vertices,
        stroke_width=width,
    )


def _number(value: object, name: str, lower: float, upper: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [{lower}, {upper}]")
    # Compare bounds before conversion so arbitrarily large ints fail without overflow.
    if not lower <= value <= upper:
        raise ValueError(f"{name} must be a finite number in [{lower}, {upper}]")


def _validate_vertices(vertices: tuple[BrushPoint, ...]) -> None:
    if not vertices:
        raise ValueError("vertices must be nonempty")
    for point in vertices:
        _finite_coordinate(point.x, "vertices.x")
        _finite_coordinate(point.y, "vertices.y")


def _finite_coordinate(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite numeric coordinates")
    try:
        finite = np.isfinite(float(value))
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite numeric coordinates") from exc
    if not finite:
        raise ValueError(f"{name} must be finite numeric coordinates")


def _validate_state(inputs: TwoToneInputs, state: TwoTonePickState) -> None:
    def validate_mask(mask: NDArray[np.bool_]) -> None:
        if mask.dtype != np.bool_ or mask.shape != inputs.spectrum.signals.shape:
            raise ValueError("mask must be boolean and match signals shape")

    validate_mask(state.mask)
    _number(state.width, "width", BRUSH_WIDTH_MIN, BRUSH_WIDTH_MAX)
    if state.mode not in ("select", "erase"):
        raise ValueError("mode must be select or erase")
    if state.last_change is not None:
        change = state.last_change
        validate_mask(change.mask)
        _number(change.width, "width", BRUSH_WIDTH_MIN, BRUSH_WIDTH_MAX)
        if change.vertices:
            _validate_vertices(change.vertices)


def _before_image(state: TwoTonePickState) -> TwoTonePickChange:
    return TwoTonePickChange(state.mask.copy(), state.params)
