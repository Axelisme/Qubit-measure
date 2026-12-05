"""Low-order IQ moment reconstruction shared by N90 analysis routines."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PairIQMoments:
    """Per-wait mean IQ, average single-read variance and paired covariances."""

    mean: NDArray[np.float64]
    raw_variance: NDArray[np.float64]
    variance: NDArray[np.float64]
    within: NDArray[np.float64]
    across: NDArray[np.float64]


def pair_iq_moments(means: NDArray[np.float64]) -> PairIQMoments:
    """Reconstruct symmetric IQ matrices from per-wait N90 means."""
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
    return PairIQMoments(mean, single_read_sq, variance, within_wait, across_wait)


def across_wait_projection(
    moments: PairIQMoments,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Choose the last-point within-pair axis and project across-wait covariance."""
    axis = np.linalg.eigh(moments.within[-1]).eigenvectors[:, -1]
    return axis, axis @ moments.across @ axis


def _symmetric_iq(
    means: NDArray[np.float64], indices: tuple[int, int, int]
) -> NDArray[np.float64]:
    ii, iq, qq = means[:, indices].T
    return np.stack((np.stack((ii, iq), axis=-1), np.stack((iq, qq), axis=-1)), axis=-2)
