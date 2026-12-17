"""Prepare spectrum points and score candidate transition lines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .models import SpectrumResult

FREQ_TOLERANCE = 0.050  # GHz


@dataclass(frozen=True)
class SpectrumPoints:
    """Selected points from a single spectrum.

    fluxs, freqs: Paired finite 1-D arrays in unfolded Φ/Φ0 and GHz, respectively.
    trace_spacing: Positive finite median trace spacing in Φ/Φ0; weights each point.
    freq_range: Finite (low, high) scan limits in GHz, with low < high.
    Raises ValueError for invalid arrays, spacing, or limits.
    """

    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    trace_spacing: float
    freq_range: tuple[float, float]

    def __post_init__(self) -> None:
        if self.fluxs.ndim != 1 or self.fluxs.shape != self.freqs.shape:
            raise ValueError("fluxs and freqs must be paired one-dimensional arrays")
        if not np.isfinite(self.fluxs).all() or not np.isfinite(self.freqs).all():
            raise ValueError("fluxs and freqs must be finite")
        if not isfinite(self.trace_spacing) or self.trace_spacing <= 0:
            raise ValueError("trace_spacing must be finite and positive")
        low, high = self.freq_range
        if not isfinite(low) or not isfinite(high) or low >= high:
            raise ValueError("freq_range must be finite and increasing")


def spectrum_points(
    spectrums: Mapping[str, SpectrumResult], selected: NDArray[np.bool_] | None = None
) -> tuple[SpectrumPoints, ...]:
    """Group picked points in mapping order without folding or sorting their fluxes.

    spectrums provides each calibrated spectrum and its picked points. selected is a
    1-D boolean mask over the concatenated points in that order; None keeps all.
    Omit spectra with no kept points. Derive the spacing and frequency window from
    the full scan axes, not the picked points. Invalid masks or axes raise ValueError.
    """
    if selected is not None and (
        selected.dtype != np.bool_
        or selected.shape
        != (sum(s["points"]["fluxs"].size for s in spectrums.values()),)
    ):
        raise ValueError(
            "selected must be a one-dimensional boolean mask over all points"
        )

    groups = []
    start = 0
    for result in spectrums.values():
        picked = result["points"]
        fluxs, freqs = picked["fluxs"], picked["freqs"]
        if fluxs.ndim != 1 or fluxs.shape != freqs.shape:
            raise ValueError(
                "picked fluxs and freqs must be paired one-dimensional arrays"
            )
        stop = start + fluxs.size
        if selected is not None:
            keep = selected[start:stop]
            fluxs, freqs = fluxs[keep], freqs[keep]
        start = stop
        if not fluxs.size:
            continue

        scan = result["spectrum"]
        trace_fluxs, scan_freqs = scan["fluxs"], scan["freqs"]
        if (
            trace_fluxs.ndim != 1
            or trace_fluxs.size < 2
            or not np.isfinite(trace_fluxs).all()
        ):
            raise ValueError(
                "a nonempty spectrum needs at least two finite trace fluxes"
            )
        if scan_freqs.ndim != 1 or scan_freqs.size < 2:
            raise ValueError("a nonempty spectrum needs at least two scan frequencies")
        groups.append(
            SpectrumPoints(
                fluxs,
                freqs,
                float(np.median(np.abs(np.diff(trace_fluxs)))),
                (float(np.min(scan_freqs)), float(np.max(scan_freqs))),
            )
        )
    return tuple(groups)


@dataclass(frozen=True)
class PreparedPoints:
    """Candidate-independent, point-aligned arrays, shared read-only by scorers.

    fluxs, freqs: Input coordinates, unfolded Φ/Φ0 and GHz, in group/point order.
    slopes: Local GHz/Φ0 slopes, or NaN when there is no coherent direction.
    weights: Trace-spacing weights in Φ/Φ0.
    freq_lows, freq_highs: The scan window for each point, in GHz.
    chance_mean, chance_variance: Per-point chance moments for a line in the window.
        When subsampling, multiply these by the weight multiplier and its square.
    """

    fluxs: NDArray[np.float64]
    freqs: NDArray[np.float64]
    slopes: NDArray[np.float64]
    weights: NDArray[np.float64]
    freq_lows: NDArray[np.float64]
    freq_highs: NDArray[np.float64]
    chance_mean: NDArray[np.float64]
    chance_variance: NDArray[np.float64]


@njit(cache=True, nogil=True)
def _local_slopes(fluxs, freqs, spacing):
    order = np.argsort(fluxs)
    x, y = fluxs[order], freqs[order]
    slopes = np.full(fluxs.size, np.nan)
    # The compact input carries only the median spacing, not the full trace grid.
    reach = 4 * spacing * 1.01
    for i in range(x.size):
        lo = np.searchsorted(x, x[i] - reach, side="left")
        hi = np.searchsorted(x, x[i] + reach, side="right")
        dx, dy = x[lo:hi] - x[i], y[lo:hi] - y[i]
        nearby = np.abs(dx) > 0.5 * spacing
        dx, dy = dx[nearby], dy[nearby]
        best_support = 3
        for slope in dy / dx:
            inliers = np.abs(dy - slope * dx) < 0.004
            support = np.count_nonzero(inliers)
            if support > best_support:
                best_support = support
                u, v = dx[inliers], dy[inliers]
                slopes[order[i]] = np.sum(u * v) / np.sum(u * u)
    return slopes


def prepare_points(points: Sequence[SpectrumPoints]) -> PreparedPoints:
    """Compute slopes within each selected spectrum, then concatenate in input order.

    The result can be reused for many models and shared across scoring workers.
    An empty input yields empty arrays.
    """
    if not points:
        empty = np.empty(0, dtype=np.float64)
        return PreparedPoints(empty, empty, empty, empty, empty, empty, empty, empty)
    groups = points
    fluxs = np.concatenate([group.fluxs for group in groups])
    freqs = np.concatenate([group.freqs for group in groups])
    slopes = np.concatenate(
        [
            _local_slopes(group.fluxs, group.freqs, group.trace_spacing)
            for group in groups
        ]
    )
    weights = np.concatenate(
        [np.full(group.fluxs.size, group.trace_spacing) for group in groups]
    )
    lows = np.concatenate(
        [np.full(group.fluxs.size, group.freq_range[0]) for group in groups]
    )
    highs = np.concatenate(
        [np.full(group.fluxs.size, group.freq_range[1]) for group in groups]
    )
    chance = FREQ_TOLERANCE / (highs - lows)
    return PreparedPoints(
        fluxs,
        freqs,
        slopes,
        weights,
        lows,
        highs,
        weights * chance,
        weights**2 * (2 / 3) * chance,
    )


@njit(cache=True, nogil=True, inline="always")
def direction_matches(observed_slope: float, predicted_slope: float) -> bool:
    """Return whether GHz/Φ0 slopes agree; NaN observation accepts any direction."""
    return np.isnan(observed_slope) or abs(predicted_slope - observed_slope) <= (
        2.0 + 0.15 * abs(observed_slope)
    )


@njit(cache=True, nogil=True, inline="always")
def point_gain(weight: float, distance: float) -> float:
    """Return weighted triangular gain for a point within the frequency tolerance."""
    return weight * (1.0 - distance / FREQ_TOLERANCE)


@njit(cache=True, nogil=True, inline="always")
def line_net_score(
    gain: float, count: int, chance_mean: float, chance_variance: float
) -> float:
    """Return the nonnegative excess flux length for one assigned line.

    gain is its weighted triangular gain, count its assigned point count, and
    chance_mean and chance_variance are totals over points whose windows cover it.
    """
    if count == 0:
        return 0.0
    # A sweep's prefix sums can leave a tiny negative variance at cancellation.
    return max(
        0.0,
        gain
        - chance_mean
        - 2 * np.sqrt(max(chance_variance, 0.0) + (gain / count) ** 2),
    )


@njit(cache=True, nogil=True)
def _score_lines(observed, weights, windows, chance, predicted_freqs, predicted_slopes):
    freqs, slopes = observed
    lows, highs = windows
    means, variances = chance
    gains = np.zeros(predicted_freqs.shape[1])
    counts = np.zeros(gains.size, dtype=np.int64)
    chance_mean, chance_variance = np.zeros_like(gains), np.zeros_like(gains)
    assigned = np.full(freqs.size, -1, dtype=np.int64)

    for i in range(freqs.size):
        best_dist = FREQ_TOLERANCE
        best_line = -1
        for k in range(gains.size):
            predicted = predicted_freqs[i, k]
            if lows[i] <= predicted <= highs[i]:
                chance_mean[k] += means[i]
                chance_variance[k] += variances[i]
            distance = abs(predicted - freqs[i])
            if distance < best_dist and direction_matches(
                slopes[i], predicted_slopes[i, k]
            ):
                best_dist, best_line = distance, k
        if best_line >= 0:
            assigned[i] = best_line
            counts[best_line] += 1
            gains[best_line] += point_gain(weights[i], best_dist)

    net = np.empty_like(gains)
    for k in range(gains.size):
        net[k] = line_net_score(gains[k], counts[k], chance_mean[k], chance_variance[k])
    for i in range(assigned.size):
        if assigned[i] >= 0 and net[assigned[i]] == 0:
            assigned[i] = -1
    return net.sum(), assigned


def score_lines(
    points: PreparedPoints,
    predicted_freqs: NDArray[np.float64],
    predicted_slopes: NDArray[np.float64],
) -> tuple[float, NDArray[np.int64]]:
    """Return (score in Φ/Φ0, explained line index per point; -1 if unexplained).

    Predictions have shape (prepared points, lines) in GHz and GHz/Φ0, with
    matching columns. Use the nearest eligible line, breaking ties by column order,
    then discard assignments to lines whose total gain does not exceed chance.
    """
    if (
        predicted_freqs.ndim != 2
        or predicted_freqs.shape[0] != points.freqs.size
        or predicted_slopes.shape != predicted_freqs.shape
    ):
        raise ValueError("predictions must have matching (points, lines) shapes")
    return _score_lines(
        (points.freqs, points.slopes),
        points.weights,
        (points.freq_lows, points.freq_highs),
        (points.chance_mean, points.chance_variance),
        predicted_freqs,
        predicted_slopes,
    )
