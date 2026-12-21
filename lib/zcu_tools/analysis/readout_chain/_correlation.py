"""Fit-independent correlation and its linear IQ moment projection."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .stats import ReadoutChainSums, complex_statistic


@dataclass(frozen=True)
class ReadoutChainCorrelation:
    """Measured adjacent read-pair correlation on one axis for the sweep."""

    r: NDArray[np.float64]
    """Shape (points,). NaN where there are no pairs or no projected variance."""

    axis_angle: float
    """Angle in radians, modulo π, of the IQ axis used for the projection."""


def readout_chain_correlation(
    sums: ReadoutChainSums, *, axis_angle: float | None = None
) -> ReadoutChainCorrelation:
    """Project the measured adjacent read-pair correlation using only the sums.

    Pass one or more rounds pooled at each sweep point. With no explicit angle, use
    the principal axis of the within-pair covariance pooled by block count.
    A zero pooled covariance gives angle zero. No population or fit model is
    used. Points without adjacent pairs or resolved projected variance give NaN.
    """
    # Statistics-only callers should not load the model and its Numba kernels.
    from ._model import pair_moments

    measured = sums.block_counts > 0
    rows = sums.sums[measured]
    blocks = sums.block_counts[measured]
    pairs = sums.pair_counts[measured]
    first = complex_statistic(rows, 36) / blocks
    second = complex_statistic(rows, 40) / blocks
    within = complex_statistic(rows, 22)

    if axis_angle is None:
        pooled = (within - blocks * first * second).sum()
        axis_angle = 0.5 * float(np.angle(pooled))
    counts = np.where(pair_moments(), pairs[:, None], blocks[:, None])
    means = np.divide(rows, counts, out=np.zeros_like(rows), where=counts > 0)
    projection = projection_weights(axis_angle)
    r = np.full(sums.block_counts.shape, np.nan)
    r[measured] = project_correlation(means, projection, blocks, pairs > 0)
    return ReadoutChainCorrelation(r, axis_angle)


def projection_weights(angle: float) -> NDArray[np.float64]:
    """Linear weights for the projected pair mean, lag product and square."""
    mean = np.zeros(49)
    mean[36:38] = mean[40:42] = np.array([np.cos(angle), np.sin(angle)]) / 2
    cos2, sin2 = np.cos(2 * angle), np.sin(2 * angle)
    lag = np.zeros(49)
    lag[[4, 6, 7]] = np.array([1, cos2, sin2]) / 2
    square = np.zeros(49)
    square[[44, 20]] = [1 / 8, 1 / 2]
    square[[22, 23]] = np.array([cos2, sin2]) / 4
    square[38:40] = square[42:44] = np.array([cos2, sin2]) / 8
    return np.stack((mean, lag, square))


def project_correlation(
    means: NDArray[np.float64],
    weights: NDArray[np.float64],
    blocks: NDArray[np.int64],
    paired: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Return r per point from moment means, projection weights and block counts.

    Use the weights from projection_weights for the chosen IQ axis. paired
    marks points with adjacent pairs. Return NaN where paired is false or
    projected variance cannot be resolved above numerical roundoff.
    """
    used = np.any(weights != 0, axis=0)
    mean, lag, square = (means[:, used] @ weights[:, used].T).T
    variance = square - mean**2
    # Centering subtracts raw moments; suppress ratios of roundoff for constant IQ.
    raw_power = (means[:, 44] + 4 * means[:, 20]) / 4
    roundoff = np.finfo(np.float64).eps * (blocks + 32.0) * raw_power / 2
    return np.divide(
        lag - mean**2,
        variance,
        out=np.full_like(mean, np.nan),
        where=paired & (variance > roundoff),
    )
