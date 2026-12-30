"""Five-read tuning statistics and sweep analysis (ADR-0072)."""

from dataclasses import dataclass
from math import atan2, cos, sin

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.polynomial import Polynomial
from numpy.typing import NDArray

_READS = 5
_LEFT, _RIGHT = np.triu_indices(_READS, k=1)
# Column labels follow the component and pair order of readout_tuning_sums.
FIVE_READ_STATISTICS = (
    "Block count",
    *(f"{component}{i}" for i in range(1, _READS + 1) for component in ("I", "Q")),
    *(
        label
        for i in range(1, _READS + 1)
        for label in (f"I{i}²", f"I{i} Q{i}", f"Q{i}²")
    ),
    *(
        label
        for left, right in zip(_LEFT + 1, _RIGHT + 1, strict=True)
        for label in (
            f"I{left} I{right}",
            f"(I{left} Q{right} + Q{left} I{right})/2",
            f"Q{left} Q{right}",
        )
    ),
)
_MEAN_END = 1 + 2 * _READS
_OWN_END = _MEAN_END + 3 * _READS
_DECAY_POWER = _RIGHT - _LEFT - 1
_DECAY_NORM_SQUARED = Polynomial(np.bincount(2 * _DECAY_POWER))
_SMOOTH_WEIGHTS = np.array([1, 4, 6, 4, 1])


def readout_tuning_sums(iq: NDArray[np.floating]) -> NDArray[np.float64]:
    """Accumulate floating-point IQ of shape (..., blocks, 5, 2).

    Read order is chronological and the last axis is (I, Q). Return float64
    (..., 56) in the caller's IQ units: count; (I, Q) sums per read; (I², IQ, Q²)
    sums per read; (I_i I_j, (I_i Q_j + Q_i I_j)/2, Q_i Q_j) sums per pair
    i < j, in lexicographic order. Add vectors elementwise to pool rounds;
    zero blocks give all zeros. Wrong shape raises ValueError and
    non-floating IQ raises TypeError.
    """
    if iq.ndim < 3 or iq.shape[-2:] != (_READS, 2):
        raise ValueError(f"Expected IQ shape (..., blocks, 5, 2), got {iq.shape}")
    if not np.issubdtype(iq.dtype, np.floating):
        raise TypeError(f"Expected floating-point IQ, got {iq.dtype}")

    blocks = iq.astype(np.float64, copy=False)
    batch = iq.shape[:-3]
    sums = np.empty((*batch, len(FIVE_READ_STATISTICS)), dtype=np.float64)
    sums[..., 0] = iq.shape[-3]
    sums[..., 1:_MEAN_END] = blocks.sum(axis=-3).reshape(*batch, 2 * _READS)
    own = _symmetric_products(blocks, blocks).sum(axis=-3)
    sums[..., _MEAN_END:_OWN_END] = own.reshape(*batch, 3 * _READS)
    cross = _symmetric_products(blocks[..., _LEFT, :], blocks[..., _RIGHT, :])
    sums[..., _OWN_END:] = cross.sum(axis=-3).reshape(*batch, 3 * len(_LEFT))
    return sums


@dataclass(frozen=True)
class ReadoutTuningScores:
    """Dimensionless estimates, with the batch shape of the input sums.

    r2 is the squared fitted adjacent-read correlation, or zero if invalid.
    lambda_ is the per-read state retention in (0, 1), or NaN if invalid.
    reliability is the fitted adjacent-read correlation divided by lambda_,
    or NaN if invalid. It is not clipped.
    valid is true exactly at cells with a positive r2.
    """

    r2: NDArray[np.float64]
    lambda_: NDArray[np.float64]
    reliability: NDArray[np.float64]
    valid: NDArray[np.bool_]


def score_readout_tuning(sums: NDArray[np.float64]) -> ReadoutTuningScores:
    """Estimate each cell's r², retention and reliability from float64 sums.

    Pass (..., 56) totals in readout_tuning_sums order, pooled over the
    desired blocks or rounds. A single cell produces zero-dimensional arrays.
    The estimator centers each read independently. It projects along the
    eigenvector of the largest eigenvalue of the first pair's symmetric cross
    covariance and fits all ten projected covariances with equal weight.

    Fewer than two blocks, nonfinite moments, nonpositive projected variance
    or fitted amplitude, a retention at either endpoint, and r² outside
    (0, 1] give an invalid score. Wrong shape raises ValueError.
    """
    if sums.shape[-1:] != (len(FIVE_READ_STATISTICS),):
        raise ValueError(f"Expected (..., 56) tuning sums, got {sums.shape}")

    batch = sums.shape[:-1]
    r2 = np.zeros(batch)
    retention = np.full(batch, np.nan)
    reliability = np.full(batch, np.nan)
    for cell in np.ndindex(batch):
        estimate = _score_cell(sums[cell])
        if estimate is not None:
            r2[cell], retention[cell], reliability[cell] = estimate
    return ReadoutTuningScores(r2, retention, reliability, r2 > 0)


@dataclass(frozen=True)
class ReadoutTuningAnalysis:
    """The score curves and the result of smoothing one sweep.

    scores contains the unsmoothed cell estimates in sweep order.
    selected_index is the zero-based maximum of the smoothed curve, or None
    if no cell is valid. smoothed_log_r2 holds the smoothed natural log of r²
    in sweep order, with -inf at invalid cells.
    """

    scores: ReadoutTuningScores
    selected_index: int | None
    smoothed_log_r2: NDArray[np.float64]


def analyze_readout_tuning(sums: NDArray[np.float64]) -> ReadoutTuningAnalysis:
    """Score a float64 (cells, 56) sweep, and select on smoothed log r².

    Pass one pooled totals row per cell in scan order, in readout_tuning_sums
    order. Smooth with relative weights [1, 4, 6, 4, 1] and reflection that
    repeats the edge cell. Ignore invalid neighbors and renormalize the
    remaining weights. Invalid cells have r² = 0 and smoothed log r² = -inf;
    they cannot be selected. Choose the maximum, taking the earlier cell on a
    tie. If no cell is valid (including an empty scan), selected_index is
    None. Wrong shape raises ValueError.
    """
    if sums.ndim != 2:
        raise ValueError(f"Expected (cells, 56) tuning sums, got {sums.shape}")
    scores = score_readout_tuning(sums)
    valid = scores.valid
    smooth = np.full_like(scores.r2, -np.inf)
    if not valid.any():
        return ReadoutTuningAnalysis(scores, None, smooth)

    log_r2 = np.zeros_like(scores.r2)
    np.log(scores.r2, out=log_r2, where=valid)
    windows = _reflected_windows(log_r2)[valid]
    weights = _reflected_windows(valid)[valid] * _SMOOTH_WEIGHTS
    # Center the average at the cell's score so a flat window stays exactly flat.
    centers = log_r2[valid]
    offsets = windows - centers[:, None]
    smooth[valid] = centers + (offsets * weights).sum(axis=1) / weights.sum(axis=1)
    return ReadoutTuningAnalysis(scores, int(np.argmax(smooth)), smooth)


@dataclass(frozen=True)
class ReadoutTuningMapAnalysis:
    """Unsmoothed cell scores of shape (freqs, gains) and selected cell.

    selected holds zero-based (frequency, gain) indices in scan order, or
    None if no cell is valid.
    """

    scores: ReadoutTuningScores
    selected: tuple[int, int] | None


def analyze_readout_tuning_map(sums: NDArray[np.float64]) -> ReadoutTuningMapAnalysis:
    """Score float64 (freqs, gains, 56) sums and select on gain-smoothed log r².

    Smooth each frequency as in analyze_readout_tuning, then take the
    highest cell, breaking ties in scan order. Frequencies are never
    averaged together. Wrong shape raises ValueError.
    """
    if sums.ndim != 3 or sums.shape[-1] != len(FIVE_READ_STATISTICS):
        raise ValueError(f"Expected (freqs, gains, 56) tuning sums, got {sums.shape}")

    r2 = np.empty(sums.shape[:2])
    retention = np.empty_like(r2)
    reliability = np.empty_like(r2)
    selected = None
    best_score = -np.inf
    for freq_index, row in enumerate(sums):
        analysis = analyze_readout_tuning(row)
        r2[freq_index] = analysis.scores.r2
        retention[freq_index] = analysis.scores.lambda_
        reliability[freq_index] = analysis.scores.reliability
        if (gain_index := analysis.selected_index) is not None:
            score = analysis.smoothed_log_r2[gain_index]
            if score > best_score:
                best_score = score
                selected = (freq_index, gain_index)

    scores = ReadoutTuningScores(r2, retention, reliability, r2 > 0)
    return ReadoutTuningMapAnalysis(scores, selected)


def _reflected_windows(
    values: NDArray[np.float64 | np.bool_],
) -> NDArray[np.float64 | np.bool_]:
    """Return one edge-repeating mirrored window per cell."""
    return sliding_window_view(
        np.pad(values, 2, mode="symmetric"), len(_SMOOTH_WEIGHTS)
    )


def _score_cell(sums: NDArray[np.float64]) -> tuple[float, float, float] | None:
    if sums[0] < 2 or not np.isfinite(sums).all():
        return None

    covariances, variance = _project_covariances(sums)
    if not np.isfinite(variance) or variance <= 0 or not np.isfinite(covariances).all():
        return None
    amplitude, retention = _fit_decay(covariances)
    if not (0 < retention < 1 and 0 < amplitude <= variance):
        return None

    correlation = amplitude / variance
    r2 = correlation**2
    return (r2, retention, correlation / retention) if r2 > 0 else None


def _project_covariances(
    sums: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Return the ten paired covariances and mean single-read variance on one axis."""
    means = sums[1:_MEAN_END].reshape(_READS, 2) / sums[0]
    own = sums[_MEAN_END:_OWN_END].reshape(_READS, 3) / sums[0]
    cross = sums[_OWN_END:].reshape(len(_LEFT), 3) / sums[0]
    own -= _symmetric_products(means, means)
    cross -= _symmetric_products(means[_LEFT], means[_RIGHT])

    # The larger eigenvalue of [[a, b], [b, d]] lies along this axis.
    a, b, d = cross[0]
    angle = atan2(2 * b, a - d) / 2
    u, v = cos(angle), sin(angle)
    projection = np.array([u * u, 2 * u * v, v * v])
    return cross @ projection, float(own.mean(axis=0) @ projection)


def _fit_decay(covariances: NDArray[np.float64]) -> tuple[float, float]:
    """Return amplitude and retention minimizing the unweighted squared residual."""
    scale = float(np.max(np.abs(covariances)))
    if scale == 0:
        return 0.0, 0.0

    # For ell[i,j] = lambda**(j-i-1), LS gives C = P/Q, where P is
    # dot(ell, observations) and Q is dot(ell, ell). Each lag contributes
    # once per pair, not once per distinct lag.
    inner = Polynomial(np.bincount(_DECAY_POWER, weights=covariances / scale))
    norm2 = _DECAY_NORM_SQUARED

    # Minimizing the residual is equivalent to maximizing P²/Q. Zeros of
    # P cannot improve that objective. The other stationary points solve
    # 2 P' Q - P Q' = 0. Check the interior real roots and both endpoints.
    stationary = (2 * inner.deriv() * norm2 - inner * norm2.deriv()).roots()
    real = stationary.real
    interior = real[(stationary.imag == 0) & (real > 0) & (real < 1)]
    candidates = np.r_[0.0, 1.0, interior]
    explained = inner(candidates) ** 2 / norm2(candidates)
    retention = float(candidates[np.argmax(explained)])
    return float(inner(retention) / norm2(retention)) * scale, retention


def _symmetric_products(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compact (II, IQ, QQ) entries of the symmetrized IQ outer product."""
    i, q = np.moveaxis(left, -1, 0)
    j, r = np.moveaxis(right, -1, 0)
    return np.stack((i * j, (i * r + q * j) / 2, q * r), axis=-1)
