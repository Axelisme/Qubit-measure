"""Offline one-tone narrow sweeps: mean-only logs and recorded IQ totals."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import Variable
from zcu_tools.datafile.container_models import Container

from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
    LoadedVariableData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_lab.v2.onetone.freq.core import FreqCfg, FreqResult, FreqStats


@dataclass(frozen=True)
class MeanSpectrum:
    """Paired 1-D frequency samples in MHz and mean complex IQ, without shot statistics."""

    freqs: NDArray[np.float64]
    signals: NDArray[np.complex128]


def _restore_mean(data: GroupedLoadData[FreqCfg]) -> MeanSpectrum:
    saved = data.variable("data")
    return MeanSpectrum(saved.axes[0], saved.z)


MEAN_SPEC = GroupedAxesSpec(
    variables=(
        VariableSpec(
            "data",
            (VariableAxisSpec("Frequency", "Hz", field_name="freqs", scale=1e6),),
            VariableZSpec("signals", "Signal", "a.u.", dtype=np.complex128),
        ),
    ),
    result_type=MeanSpectrum,
    cfg_type=FreqCfg,
    cfg_schema_version="3.0",
    tag="onetone/freq",
    result_builder=_restore_mean,
)


class _MomentVariable(VariableSpec):
    """Reject lossy disk types before the normal memory-unit conversions."""

    def loaded_from_variable(
        self, variable: Variable, *, context: str
    ) -> LoadedVariableData:
        """Restore totals and axes; unlike ordinary spectra require exact disk dtypes."""
        if variable.values.dtype != self.z.dtype:
            raise ValueError(f"{context}: incorrect IQ sums dtype")
        # VariableSpec checks the axis count and reports the experiment and path.
        for axis, expected in zip(reversed(variable.axes), self.axes, strict=False):
            if axis.values.dtype != expected.dtype:
                raise ValueError(f"{context}: incorrect {axis.name} dtype")
        return super().loaded_from_variable(variable, context=context)


def _restore_sums(data: GroupedLoadData[FreqCfg]) -> FreqResult:
    saved = data.variable("sums")
    result = FreqResult(freqs=saved.axes[-1], stats=FreqStats(saved.z))
    # Apply the same sweep-direction and moment checks as a measured sweep.
    result.validate()
    return result


SUMS_SPEC = GroupedAxesSpec(
    variables=(
        _MomentVariable(
            variable="sums",
            axes=(
                VariableAxisSpec.generated_arange(label="Moment", unit=""),
                VariableAxisSpec(
                    field_name="freqs", label="Frequency", unit="Hz", scale=1e6
                ),
            ),
            z=VariableZSpec("sums", label="IQ sums", unit="", dtype=np.float64),
        ),
    ),
    result_type=FreqResult,
    cfg_type=FreqCfg,
    cfg_schema_version="3.0",
    tag="onetone/freq",
    result_builder=_restore_sums,
)


def reject_mean_projection(_payload: Container) -> Container:
    """Reject a validated historical Labber mean as a source of shot totals.

    Always raise ValueError so storage migration records pending evidence
    before assigning a Native Run ID. Leave the original payload untouched.
    """
    raise ValueError("onetone/freq: mean IQ cannot recover per-point shot sums")
