"""Projected IQ correlation across a wait in the N90 readout chain."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_iq import across_wait_projection, pair_iq_moments


@dataclass(frozen=True)
class ReadoutChainCorrelation:
    """Projection of paired reads across the wait.

    axis is the unit IQ direction (I, Q), or NaN if no point was acquired.
    covariance is the projected across-wait covariance in squared IQ units.
    values is the covariance divided by projected single-read variance.
    Both arrays have one element per delay, with NaN for undefined points.
    """

    axis: NDArray[np.float64]
    covariance: NDArray[np.float64]
    values: NDArray[np.float64]


def readout_chain_correlation(
    sums: NDArray[np.float64], cycle_counts: NDArray[np.int64]
) -> ReadoutChainCorrelation:
    """Normalize point-by-point N90 sums by counts and project across-wait IQ.

    sums has shape (points, 90), and cycle_counts is a (points,) integer
    array of completed cycle counts. A zero count marks an unmeasured point.
    Choose the IQ direction from the strongest within-pair covariance axis
    at the last measured delay. Return the axis, across-wait covariance,
    and dimensionless correlation; a point with no variance distinguishable
    from floating-point roundoff has no ratio.
    Malformed shapes, negative counts, or nonfinite measured moments raise
    ValueError. Unmeasured sums are ignored.
    """
    if sums.ndim != 2 or sums.shape[1] != 90 or cycle_counts.shape != sums.shape[:1]:
        raise ValueError("Expected N90 sums (points, 90) and cycle counts (points,)")
    if np.any(cycle_counts < 0):
        raise ValueError("Cycle counts must be nonnegative")

    measured = cycle_counts > 0
    covariance = np.full(len(sums), np.nan)
    values = np.full(len(sums), np.nan)
    if not measured.any():
        return ReadoutChainCorrelation(np.full(2, np.nan), covariance, values)
    means = sums[measured] / cycle_counts[measured, None]
    if not np.isfinite(means).all():
        raise ValueError("Measured N90 sums must be finite")

    moments = pair_iq_moments(means)
    axis, cov_along_axis = across_wait_projection(moments)
    var_along_axis = axis @ moments.variance @ axis
    # Centering subtracts moments at the scale of raw IQ power. Do not turn
    # cancellation roundoff into a finite ratio for a constant IQ trace.
    raw_power = np.trace(moments.raw_variance, axis1=-2, axis2=-1)
    roundoff = np.finfo(np.float64).eps * (cycle_counts[measured] + 32.0)
    covariance[measured] = cov_along_axis
    values[measured] = np.divide(
        cov_along_axis,
        var_along_axis,
        out=np.full_like(cov_along_axis, np.nan),
        where=var_along_axis > roundoff * raw_power,
    )
    return ReadoutChainCorrelation(axis, covariance, values)
