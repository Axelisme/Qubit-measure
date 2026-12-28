"""Named statistics and the mean-IQ view used by reset diagnostics."""

from dataclasses import replace
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import Variable
from zcu_tools.experiment import VariableSpec
from zcu_tools.program.v2.read_axes import IQ, ProductSums

from zcu_lab.v2.support import iq_mean


class ResetStats(ProductSums):
    """Offset-corrected shot sums from the final reset-diagnostic readout."""

    readout = IQ("readout")


class _HasResetSignals(Protocol):
    @property
    def signals(self) -> NDArray[np.complex128]: ...


def reset_labber_signal(
    variable: VariableSpec, result: _HasResetSignals
) -> dict[str, Variable]:
    """Export the derived mean IQ using the historical variable's labels and axes."""
    mean = replace(variable, z=replace(variable.z, field_name="signals"))
    return {"data": mean.variable_from_result(result, context="Reset mean IQ")}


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
