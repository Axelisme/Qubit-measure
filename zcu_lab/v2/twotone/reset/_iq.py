"""Named statistics and the mean-IQ view used by reset diagnostics."""

from dataclasses import replace
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import Variable
from zcu_tools.experiment import VariableSpec
from zcu_tools.program.v2.read_axes import IQ, ProductSums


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


def reset_mean(
    stats: ResetStats | None, average: NDArray[np.complex128] | None
) -> NDArray[np.complex128]:
    """Return IQ means; average-only data cannot overlap a measured sum row."""
    if stats is None:
        if average is None:
            raise ValueError("Reset Result requires IQ sums or average IQ")
        return average
    mean = stats.readout.mean
    if average is None:
        return mean
    missing = np.isnan(stats.readout.count)
    if average.shape != mean.shape or np.any(~missing & ~np.isnan(average)):
        raise ValueError(
            "Average IQ must match the scan grid and only fill missing sums"
        )
    return np.where(missing, average, mean)


def average_without_sums(
    stats: ResetStats, mean: NDArray[np.complex128]
) -> NDArray[np.complex128] | None:
    """Keep observed averages only at points without shot sums, if any."""
    use_average = np.isnan(stats.readout.count) & np.isfinite(mean)
    if not np.any(use_average):
        return None
    return np.where(use_average, mean, np.nan + 1j * np.nan)
