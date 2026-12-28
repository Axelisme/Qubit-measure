"""Mean IQ for scans that may retain shot sums at only some points."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.program.v2.read_axes import IQStats


def average_without_sums(
    sums: NDArray[np.float64] | None, mean: NDArray[np.complex128]
) -> NDArray[np.complex128] | None:
    """Keep mean-only points on the same grid, or None if none are needed.

    A measured zero-count row is not missing. Reject a different grid.
    """
    if sums is None:
        return mean
    count = IQStats(sums).count
    if count.shape != mean.shape:
        raise ValueError("Average IQ must match the scan grid")
    use_average = np.isnan(count) & np.isfinite(mean)
    if not np.any(use_average):
        return None
    return np.where(use_average, mean, np.nan + 1j * np.nan)


def mean_iq(
    iq: IQStats | None, average: NDArray[np.complex128] | None
) -> NDArray[np.complex128]:
    """Read current IQ means. Reject absent sources and overlapping scan points."""
    if iq is None:
        if average is None:
            raise ValueError("Expected IQ sums or average IQ")
        return average
    if average is None:
        return iq.mean
    missing = np.isnan(iq.count)
    if average.shape != missing.shape or np.any(~missing & ~np.isnan(average)):
        raise ValueError(
            "Average IQ must match the scan grid and only fill missing sums"
        )
    return np.where(missing, average, iq.mean)
