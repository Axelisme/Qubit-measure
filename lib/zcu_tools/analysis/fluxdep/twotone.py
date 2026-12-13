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
class TwoTonePickState:
    """Complete detached selection and tools for one captured TwoTone spectrum.

    mask has shape (N_device,N_frequency), dtype bool; True keeps a point.
    params controls full-spectrum detection. width is a normalized radius in
    [0,0.1], mode is select/erase.
    """

    mask: NDArray[np.bool_]
    params: TwoToneDetectorParams = _DEFAULT_PARAMS
    width: float = 0.05
    mode: BrushMode = "erase"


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
    """Detached projection of one exact captured state.

    state is the projected snapshot; result is its visible points. detection
    holds the unmasked detector output, including both backgrounds and applied
    criteria. hidden_points counts merged points outside the selection;
    erased_cells counts all cells outside it.
    """

    state: TwoTonePickState
    result: TwoTonePickResult
    detection: TwoToneDetection
    hidden_points: int
    erased_cells: int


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

    Return detached state. ValueError rejects an invalid mask, brush or
    detector parameters. No detection runs.
    """
    _validate_state(inputs, state)
    validate_twotone_params(inputs, params)
    return replace(state, mask=state.mask.copy(), params=params)


def set_twotone_tool(
    inputs: TwoToneInputs, state: TwoTonePickState, params: BrushTool
) -> TwoTonePickState:
    """Return a detached state with updated tools; invalid input raises ValueError."""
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
    """Paint the selection once and update the tools used for the stroke.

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
    return candidate


def fill_twotone_state(
    inputs: TwoToneInputs, state: TwoTonePickState, *, select: bool
) -> TwoTonePickState:
    """Return a detached state with a filled or cleared mask, retaining tools.

    select=True fills, False clears. ValueError rejects invalid state or a
    non-bool select value; caller-owned state and arrays are unchanged.
    """
    _validate_state(inputs, state)
    if type(select) is not bool:
        raise ValueError("select must be a bool")
    candidate = deepcopy(state)
    candidate.mask.fill(select)
    return candidate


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
    inputs: TwoToneInputs, state: TwoTonePickState
) -> TwoTonePickView:
    """Detect on the full spectrum and project the selection in the given state.

    Return the detached snapshot, detection, visible points, and counts of
    hidden points and erased cells. Invalid inputs or state raise ValueError.
    """
    _validate_state(inputs, state)
    return project_twotone_detection(detect_twotone(inputs, state.params), state)


def project_twotone_detection(
    detection: TwoToneDetection, state: TwoTonePickState
) -> TwoTonePickView:
    """Filter an existing full-spectrum detection without recomputing it.

    Pass the output of detect_twotone for the same spectrum and settings as
    state. State supplies the selection: a device-by-frequency boolean mask
    where True keeps a cell. Differing parameters, mask shape or mask dtype
    raise ValueError. Return a view with a copy of state, the given detection,
    selected points in ascending native device order, and the counts of hidden
    points and erased cells. An empty selection returns empty point arrays.
    """
    if detection.params != state.params:
        raise ValueError("detection must use the committed picker parameters")
    if (
        state.mask.shape != detection.signal.z_magnitude.shape
        or state.mask.dtype != np.bool_
    ):
        raise ValueError("mask must match the detection's boolean selection shape")
    result = _selected_points(detection, state.mask)
    return TwoTonePickView(
        state=deepcopy(state),
        result=result,
        detection=detection,
        hidden_points=int(detection.points[0].size - result.dev_values.size),
        erased_cells=int(state.mask.size - np.count_nonzero(state.mask)),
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
    if (
        state.mask.dtype != np.bool_
        or state.mask.shape != inputs.spectrum.signals.shape
    ):
        raise ValueError("mask must be boolean and match signals shape")
    _number(state.width, "width", BRUSH_WIDTH_MIN, BRUSH_WIDTH_MAX)
    if state.mode not in ("select", "erase"):
        raise ValueError("mode must be select or erase")
