"""Projected IQ correlation across a wait in the N90 readout chain."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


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

    # The N90 RR basis uses M = (first + second)/2 and D = second - first.
    # Reconstruct the symmetrized pair moments in the research observable.
    mean, difference = means[:, 5:7], means[:, 7:9]
    mean_outer = mean[:, :, None] * mean[:, None, :]
    difference_outer = difference[:, :, None] * difference[:, None, :]
    cross_center = mean_outer - difference_outer / 4
    rr_mean_sq = _symmetric_iq(means, (9, 10, 13))
    rr_diff_sq = _symmetric_iq(means, (16, 17, 18))
    single_read_sq = rr_mean_sq + rr_diff_sq / 4
    variance = single_read_sq - mean_outer - difference_outer / 4
    within_wait = rr_mean_sq - rr_diff_sq / 4 - cross_center

    # The RDR basis averages (previous second + next first)/2 over waits.
    rdr_mean_sq = _symmetric_iq(means, (21, 22, 25))
    across_wait = 2 * rdr_mean_sq - single_read_sq - cross_center
    axis = np.linalg.eigh(within_wait[-1]).eigenvectors[:, -1]
    cov_along_axis = axis @ across_wait @ axis
    var_along_axis = axis @ variance @ axis
    # Centering subtracts moments at the scale of raw IQ power. Do not turn
    # cancellation roundoff into a finite ratio for a constant IQ trace.
    raw_power = np.trace(single_read_sq, axis1=-2, axis2=-1)
    roundoff = np.finfo(np.float64).eps * (cycle_counts[measured] + 32.0)
    covariance[measured] = cov_along_axis
    values[measured] = np.divide(
        cov_along_axis,
        var_along_axis,
        out=np.full_like(cov_along_axis, np.nan),
        where=var_along_axis > roundoff * raw_power,
    )
    return ReadoutChainCorrelation(axis, covariance, values)


def _symmetric_iq(
    means: NDArray[np.float64], indices: tuple[int, int, int]
) -> NDArray[np.float64]:
    ii, iq, qq = means[:, indices].T
    return np.stack((np.stack((ii, iq), axis=-1), np.stack((iq, qq), axis=-1)), axis=-2)
