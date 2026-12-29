"""Named statistics and the mean-IQ view used by reset diagnostics."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import Axis, Variable
from zcu_tools.program.v2.read_axes import IQ, ProductSums

from zcu_lab.v2.support import iq_mean


class ResetStats(ProductSums):
    """Offset-corrected shot sums from the final reset-diagnostic readout."""

    readout = IQ("readout")


def reset_labber_signal(
    signals: NDArray[np.complex128], *axes: Axis
) -> dict[str, Variable]:
    """Export complex means on the supplied outer-to-inner reset axes."""
    return {"data": Variable(signals, axes, "a.u.")}


def validate_flux_switches(
    before_pi: tuple[int, ...], after_pi: tuple[int, ...]
) -> None:
    """Reject any order other than off, on for either flux-reset pi switch."""
    if before_pi != (0, 1):
        raise ValueError("Unexpected Before reset pi coordinates")
    if after_pi != (0, 1):
        raise ValueError("Unexpected After reset pi coordinates")


def reset_mean(
    stats: ResetStats | None, average: NDArray[np.complex128] | None
) -> NDArray[np.complex128]:
    """Return IQ means; average-only data cannot overlap a measured sum row."""
    return iq_mean.mean_iq(None if stats is None else stats.readout, average)


def average_without_sums(
    stats: ResetStats, mean: NDArray[np.complex128]
) -> NDArray[np.complex128] | None:
    """Keep observed averages only at points without shot sums, if any."""
    return iq_mean.average_without_sums(stats.sums, mean)
