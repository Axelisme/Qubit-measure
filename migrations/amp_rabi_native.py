"""Major-3 Amp Rabi import mapping, independent of new acquisitions."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)

from zcu_lab.v2.twotone.rabi.amp_rabi.core import AmpRabiCfg


@dataclass(frozen=True)
class _HistoricalResult:
    amps: NDArray[np.float64]
    signals: NDArray[np.complex128]
    iq_moments: NDArray[np.float64] | None


def _restore(data: GroupedLoadData[AmpRabiCfg]) -> _HistoricalResult:
    signal = data.variable("data")
    gains = signal.axes[0]
    moments = data.variables.get(DataVariable("iq_moments"))
    if moments is None:
        return _HistoricalResult(gains, signal.z, None)
    columns, moment_gains = moments.axes
    if not np.array_equal(gains, moment_gains):
        raise ValueError("/vars/iq_moments: Gain axis must equal /vars/data Gain axis")
    if not np.array_equal(columns, np.arange(6)):
        raise ValueError(
            "/vars/iq_moments: Moment axis must contain columns 0 through 5"
        )
    return _HistoricalResult(gains, signal.z, moments.z)


# Historical import validates the original mean and optional moments. It does
# not choose either as a replacement for the other or construct modern shots.
AMP_RABI_V3 = GroupedAxesSpec(
    variables=(
        VariableSpec(
            "data",
            (VariableAxisSpec(field_name="amps", label="Gain", unit=""),),
            VariableZSpec("signals", label="Signal", unit="a.u.", dtype=np.complex128),
        ),
        VariableSpec(
            "iq_moments",
            (
                VariableAxisSpec(label="Moment", unit="", values=tuple(range(6))),
                VariableAxisSpec(field_name="amps", label="Gain", unit=""),
            ),
            VariableZSpec("iq_moments", label="IQ moments", unit=""),
            required=False,
        ),
    ),
    result_type=_HistoricalResult,
    cfg_type=AmpRabiCfg,
    cfg_schema_version="3.0",
    tag="twotone/ge/rabi_gain",
    result_builder=_restore,
)
