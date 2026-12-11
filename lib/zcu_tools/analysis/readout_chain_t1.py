"""Readout-chain T1 analysis."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .readout_chain_stats import ReadoutChainSums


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

    Pass one or more rounds pooled at each wait. With no explicit angle, use
    the principal axis of the within-pair covariance pooled by block count.
    A zero pooled covariance gives angle zero. No population or fit model is
    used. Points without adjacent pairs or resolved projected variance give NaN.
    """
    measured = sums.block_counts > 0
    rows = sums.sums[measured]
    blocks = sums.block_counts[measured]
    pairs = sums.pair_counts[measured]
    first = _complex_sum(rows, 37) / blocks
    second = _complex_sum(rows, 41) / blocks
    within = _complex_sum(rows, 23)

    if axis_angle is None:
        pooled = (within - blocks * first * second).sum()
        axis_angle = 0.5 * float(np.angle(pooled))
    twice_rotation = np.exp(-2j * axis_angle)

    mean = (first + second) * 0.5
    mean_power = np.abs(mean) ** 2
    mean_square = mean * mean
    raw_power = (rows[:, 44] + 4 * rows[:, 20]) / (4 * blocks)
    raw_square = (_complex_sum(rows, 39) + _complex_sum(rows, 43) + 2 * within) / (
        4 * blocks
    )
    # The factor 1/2 in both projected moments cancels in the ratio.
    variance = (
        raw_power - mean_power + ((raw_square - mean_square) * twice_rotation).real
    )

    paired = pairs > 0
    lag_rows = rows[paired]
    conjugate_lag = _complex_sum(lag_rows, 5) / pairs[paired]
    plain_lag = _complex_sum(lag_rows, 7) / pairs[paired]
    covariance = (conjugate_lag.real - mean_power[paired]) + (
        (plain_lag - mean_square[paired]) * twice_rotation
    ).real

    # Centering subtracts raw moments; suppress ratios of roundoff for constant IQ.
    roundoff = np.finfo(np.float64).eps * (blocks[paired] + 32.0) * raw_power[paired]
    r = np.full(sums.block_counts.shape, np.nan)
    r[measured & (sums.pair_counts > 0)] = np.divide(
        covariance,
        variance[paired],
        out=np.full_like(covariance, np.nan),
        where=variance[paired] > roundoff,
    )
    return ReadoutChainCorrelation(r, axis_angle)


def _complex_sum(rows: NDArray[np.float64], dimension: int) -> NDArray[np.complex128]:
    """Take consecutive real and imaginary sums starting at a one-based dimension."""
    return rows[:, dimension - 1] + 1j * rows[:, dimension]
