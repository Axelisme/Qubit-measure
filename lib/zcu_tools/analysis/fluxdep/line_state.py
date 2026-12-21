"""Flux-line state and candidate calculation shared by interactive frontends.

Positions are in device-axis units. Selection and preview belong to each frontend;
this state contains only values that can affect the committed analysis result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import ceil, floor, isfinite
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.processing import diff_mirror, mirror_pairing

FluxLineRole: TypeAlias = Literal["half", "integer"]


@dataclass(frozen=True, slots=True, kw_only=True)
class FluxPickState:
    """Finite line positions in device-axis units, and the picker settings.

    conjugate moves both lines together. magnitude_only selects the displayed
    spectrum and never affects the alignment.
    """

    flux_half: float
    flux_int: float
    conjugate: bool = False
    magnitude_only: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.flux_half):
            raise ValueError("flux_half must be finite")
        if not isfinite(self.flux_int):
            raise ValueError("flux_int must be finite")


@dataclass(frozen=True, slots=True)
class FluxPickInputs:
    """Owned, read-only spectrum and axes for one picker.

    signals has shape (device, frequency). The axes each need at least two
    values. dev_values uses native device units; freqs uses GHz.
    """

    signals: NDArray[np.complex128]
    dev_values: NDArray[np.float64]
    freqs: NDArray[np.float64]

    def __post_init__(self) -> None:
        signals = np.array(self.signals, dtype=np.complex128, copy=True)
        dev_values = np.array(self.dev_values, dtype=np.float64, copy=True)
        freqs = np.array(self.freqs, dtype=np.float64, copy=True)
        if dev_values.ndim != 1 or dev_values.size < 2:
            raise ValueError("dev_values must be a 1D axis with at least two values")
        if freqs.ndim != 1 or freqs.size < 2:
            raise ValueError("freqs must be a 1D axis with at least two values")
        if (
            signals.ndim != 2
            or signals.shape[0] != dev_values.size
            or not signals.shape[1]
        ):
            raise ValueError("signals shape must have device rows and frequency data")
        if not np.isfinite(dev_values).all() or dev_values[0] == dev_values[-1]:
            raise ValueError("dev_values must span finite distinct endpoints")
        if not np.isfinite(freqs).all() or freqs[0] == freqs[-1]:
            raise ValueError("freqs must span finite distinct endpoints")
        for name, values in (
            ("signals", signals),
            ("dev_values", dev_values),
            ("freqs", freqs),
        ):
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    @property
    def min_distance(self) -> float:
        """Pointer drag separation in device-axis units (1% of axis span)."""
        return 0.01 * abs(float(self.dev_values[-1] - self.dev_values[0]))


@dataclass(frozen=True)
class FluxPickAnalysis:
    """Accepted line positions and period, in device-axis units."""

    flux_half: float
    flux_int: float
    flux_period: float


def require_distinct_lines(flux_half: float, flux_int: float) -> None:
    """Raise ValueError unless both device-axis positions are finite and distinct."""
    if not isfinite(flux_half):
        raise ValueError("flux_half must be finite")
    if not isfinite(flux_int):
        raise ValueError("flux_int must be finite")
    if flux_half == flux_int:
        raise ValueError("flux lines must remain separated")


def analyze_flux_pick(inputs: FluxPickInputs, state: FluxPickState) -> FluxPickAnalysis:
    """Return the terminal device-axis positions and twice their distance as period.

    Raise ValueError for nonfinite or coincident lines. The captured inputs do
    not constrain the separation. Neither argument is mutated.
    """
    del inputs
    require_distinct_lines(state.flux_half, state.flux_int)
    return FluxPickAnalysis(
        flux_half=state.flux_half,
        flux_int=state.flux_int,
        flux_period=2 * abs(state.flux_int - state.flux_half),
    )


def fold_initial_lines(
    dev_values: NDArray[np.float64],
    flux_half: float | None,
    flux_int: float | None,
) -> tuple[float, float]:
    """Fold supplied lines near the center of a 1D device axis of at least two values.

    Missing half uses the midpoint of the endpoints. Missing integer uses the
    fifth value from the end, or an endpoint when that trace is absent or
    coincides with half. Raise ValueError for an axis of the wrong rank or size.
    """
    if dev_values.ndim != 1:
        raise ValueError("dev_values must be a 1D axis")
    if dev_values.size < 2:
        raise ValueError("dev_values must contain at least two values")

    flux_center = (dev_values[0] + dev_values[-1]) / 2
    half = flux_center if flux_half is None else flux_half
    if flux_int is None:
        intg = dev_values[-5] if dev_values.size >= 5 else dev_values[-1]
        if intg == half:
            intg = dev_values[-1] if dev_values[-1] != half else dev_values[0]
    else:
        intg = flux_int
    if flux_half is not None and flux_int is not None:
        fix_period = 2 * abs(intg - half)
        if fix_period != 0.0:
            half = half - round((half - flux_center) / fix_period) * fix_period
            intg = intg - round((intg - flux_center) / fix_period) * fix_period
    return float(half), float(intg)


def find_best_mirror_position(
    dev_values: NDArray[np.float64],
    signals: NDArray[np.inexact[Any]],
    current_pos: float,
    search_width: float,
) -> float:
    """Position with minimal mean mirror loss within ``current_pos +/- width/2``.

    signals is real or complex, compared as given; see mirror_loss_at.
    """
    if dev_values.ndim != 1:
        raise ValueError("dev_values must be a 1D axis")
    if signals.shape[0] != dev_values.size:
        raise ValueError("signals first dimension must match len(dev_values)")
    if search_width < 0:
        raise ValueError("search_width must be non-negative")

    lo = float(dev_values.min())
    hi = float(dev_values.max())
    precision = 0.25 * (hi - lo) / len(dev_values)
    if precision <= 0.0:
        return current_pos
    left_bound = max(lo, current_pos - search_width / 2)
    right_bound = min(hi, current_pos + search_width / 2)
    left_steps = int(np.floor((left_bound - lo) / precision))
    right_steps = int(np.ceil((right_bound - lo) / precision))
    candidates = [
        lo + i * precision
        for i in range(left_steps, right_steps + 1)
        if lo <= lo + i * precision <= hi
    ]
    if not candidates:
        return current_pos

    best_pos = current_pos
    min_loss = float("inf")
    for candidate in candidates:
        _image, mean_loss = mirror_loss_at(dev_values, signals, candidate)
        if not np.isnan(mean_loss) and mean_loss < min_loss:
            min_loss = mean_loss
            best_pos = candidate
    return best_pos


# With fewer rows per side, spectra next to a symmetric point look alike anywhere.
_MIN_MIRRORED_ROWS = 3
# Twenty noise-only errors span some 4 standard errors.
_MIN_MIRROR_CONTRAST = 5.0


def find_common_mirror_position(
    dev_values: NDArray[np.float64],
    images: Sequence[NDArray[np.float64]],
    current_pos: float,
    search_width: float,
) -> float | None:
    """Find the one position about which several maps are all mirrored, or None.

    images are real maps of equal shape with one row per dev_values entry.
    dev_values must be evenly spaced, in either direction. The search takes every
    row and every midpoint between rows within current_pos +/- search_width/2.

    At each position, a map's mirror error is the mean absolute difference between
    mirrored rows, divided by the mean difference between any two rows equally far
    apart. It is near 1 where nothing is mirrored and does not favour the scan
    edge, where only close rows can be compared. The result has the smallest
    average error over the maps. NaN pixels are skipped, and a constant map counts
    as 1 everywhere. Two mirrored rows that share no measured pixel in some map are
    not compared.

    Return None in these cases:

    - No position has three comparable rows on each side.
    - The error does not rise clearly on both sides of its minimum, by five
      standard errors of the pixel noise. The maps may be more alike beyond the
      search, or show no line at all.

    Unevenly spaced dev_values, invalid shapes or a negative width raise ValueError.
    """
    stack = np.stack(images)
    if dev_values.ndim != 1 or stack.ndim != 3 or stack.shape[1] != dev_values.size:
        raise ValueError("each image needs one row per device value")
    if search_width < 0:
        raise ValueError("search_width must be non-negative")
    rows = dev_values.size
    if rows < 2 * _MIN_MIRRORED_ROWS:
        return None
    step = (dev_values[-1] - dev_values[0]) / (rows - 1)
    if np.any(np.abs(np.diff(dev_values) - step) > 1e-3 * abs(step)):
        raise ValueError("dev_values must be evenly spaced")
    if step == 0:
        return None

    # Which two rows share a measured pixel in every map.
    finite = np.isfinite(stack).astype(np.float64)
    comparable = np.all(finite @ finite.transpose(0, 2, 1) > 0, axis=0)
    # Mean difference of each map between any two rows this far apart.
    typical = {
        distance: np.nanmean(
            np.abs(stack[:, distance:] - stack[:, :-distance]), axis=(1, 2)
        )
        for distance in range(1, rows)
        if np.diagonal(comparable, distance).any()
    }

    # Row i mirrors row pair_sum - i about row pair_sum / 2.
    center = (current_pos - dev_values[0]) / step
    half_width = search_width / 2 / abs(step)
    first = max(1, ceil(2 * (center - half_width)))
    last = min(2 * rows - 3, floor(2 * (center + half_width)))
    positions, errors, noises = [], [], []
    for pair_sum in range(first, last + 1):
        below = np.arange(max(0, pair_sum - rows + 1), ceil(pair_sum / 2))
        below = below[comparable[below, pair_sum - below]]
        above = pair_sum - below
        if below.size < _MIN_MIRRORED_ROWS:
            continue
        scale = np.mean([typical[distance] for distance in above - below], axis=0)
        scale[scale == 0] = np.inf  # A constant map carries no position.
        difference = np.abs(stack[:, below] - stack[:, above])
        error = np.where(
            np.isinf(scale), 1.0, np.nanmean(difference, axis=(1, 2)) / scale
        )
        counts = np.isfinite(difference).sum(axis=(1, 2))
        variance = np.nanvar(difference, axis=(1, 2)) / counts / scale**2
        positions.append(dev_values[0] + pair_sum / 2 * step)
        errors.append(error.mean())
        noises.append(np.sqrt(variance.sum()) / len(stack))
    if len(positions) < 3:
        return None

    best = int(np.argmin(errors))
    if best in (0, len(errors) - 1):
        return None
    rise = min(max(errors[:best]), max(errors[best + 1 :])) - errors[best]
    if rise <= _MIN_MIRROR_CONTRAST * noises[best]:
        return None
    return float(positions[best])


def mirror_loss_at(
    dev_values: NDArray[np.float64],
    signals: NDArray[np.inexact[Any]],
    center: float,
) -> tuple[NDArray[np.float64], float]:
    """Return physical mirror differences and their mean over paired rows.

    dev_values is a 1D device axis matching the rows of 2D signals. Complex
    signals give the magnitude of the complex difference. Pairing
    follows processing.mirror_pairing. Unpaired image rows are NaN and excluded
    from the mean; no paired rows gives a NaN mean. Signal NaNs propagate even
    in paired rows. Raise ValueError for invalid shapes, axis, or center.
    """
    if dev_values.ndim != 1 or dev_values.size < 2:
        raise ValueError("dev_values must be a 1D axis")
    if signals.ndim != 2 or signals.shape[0] != dev_values.size:
        raise ValueError("signals must match the device axis")
    if not isfinite(center) or dev_values[0] == dev_values[-1]:
        raise ValueError("center and device axis span must be finite")
    image = diff_mirror(dev_values, signals, center)
    inbounds = mirror_pairing(dev_values, center).valid
    mean_loss = float(np.mean(image[inbounds])) if inbounds.any() else float("nan")
    return image, mean_loss


def align_lines(
    state: FluxPickState,
    dev_values: NDArray[np.float64],
    signals: NDArray[np.complex128],
) -> FluxPickState:
    """Return independently mirror-aligned line positions without mutating state.

    signals is the complex spectrum shaped (device, frequency), compared without
    background subtraction, smoothing or scaling. state.magnitude_only is ignored.
    """
    search_width = abs(float(dev_values[-1] - dev_values[0])) / 20
    half = find_best_mirror_position(dev_values, signals, state.flux_half, search_width)
    integer = find_best_mirror_position(
        dev_values, signals, state.flux_int, search_width
    )
    return replace(state, flux_half=half, flux_int=integer)


def swap_lines(state: FluxPickState) -> FluxPickState:
    """Exchange half/integer positions without changing state or settings."""
    return replace(state, flux_half=state.flux_int, flux_int=state.flux_half)


def move_line(
    state: FluxPickState,
    role: FluxLineRole,
    position: float,
    *,
    min_distance: float,
) -> FluxPickState:
    """Return a candidate at ``position`` without changing ``state``.

    Push placements near, but not exactly on, the other line to the specified
    separation. A zero minimum leaves the requested position unclamped.
    Conjugate moves translate both lines by the same effective displacement.
    Invalid roles, non-finite coordinates and invalid distances raise ValueError.
    Callers validate the resulting pair before committing it.
    """
    if role not in ("half", "integer"):
        raise ValueError(f"unknown flux-line role: {role!r}")
    if not isfinite(position):
        raise ValueError("position must be finite")
    if not isfinite(min_distance) or min_distance < 0:
        raise ValueError("min_distance must be finite and non-negative")

    picked = state.flux_half if role == "half" else state.flux_int
    other = state.flux_int if role == "half" else state.flux_half
    if position > other and position - other < min_distance:
        position = other + min_distance
    elif position < other and other - position < min_distance:
        position = other - min_distance

    if state.conjugate:
        delta = position - picked
        return replace(
            state,
            flux_half=state.flux_half + delta,
            flux_int=state.flux_int + delta,
        )
    if role == "half":
        return replace(state, flux_half=position)
    return replace(state, flux_int=position)
