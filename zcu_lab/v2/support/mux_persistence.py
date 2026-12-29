"""Named mux results with independent per-tone coordinates and mean IQ."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import Axis, DataArray, Variable
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    RunSpec,
)

from .mux import MuxRabiResult, MuxSweepResult, validate_mux_result


@dataclass(frozen=True)
class MuxFreqResult(MuxSweepResult, BaseResult):
    """Keep original tone indices plus independent MHz grids and mean IQ (K,P)."""

    tone_indices: Annotated[NDArray[np.int64], DataMeta("Tone")]
    coordinates: Annotated[
        NDArray[np.float64],
        DataMeta("Drive frequency", dims=("Tone", "Frequency point"), unit="MHz"),
    ]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Tone", "Frequency point"), unit="a.u."),
    ]

    def save(self) -> dict[str, DataArray]:
        validate_mux_result(self)
        return super().save()

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        result = super().load(data, **custom_fields)
        validate_mux_result(result)
        return result


def _labber_sweep(
    result: MuxSweepResult | MuxRabiResult, unit: str, scale: float
) -> dict[str, Variable]:
    axes = (
        Axis("Tone", "", result.tone_indices),
        Axis("Point", "", np.arange(result.coordinates.shape[1])),
    )
    return {
        "coordinates": Variable(result.coordinates * scale, axes, unit),
        "signals": Variable(result.signals, axes, "a.u."),
    }


def mux_frequency_run_spec[T: ConfigBase](
    cfg_type: type[T],
) -> RunSpec[MuxFreqResult, T]:
    """Use the leaf cfg and export the measured frequency grid in Hz beside mean IQ."""
    return RunSpec(
        tag="mux/twotone_spectrum",
        result_type=MuxFreqResult,
        cfg_type=cfg_type,
        cfg_schema_version="5.0",
        labber_builder=lambda result: _labber_sweep(result, "Hz", 1e6),
    )


def mux_rabi_run_spec[R: MuxRabiResult, C: ConfigBase](
    result_type: type[R],
    cfg_type: type[C],
    *,
    tag: str,
    unit: Literal["", "s"],
) -> RunSpec[R, C]:
    """Export gain or length in seconds beside per-tone mean IQ.

    Supply the experiment's tag and typed cfg and Result. The Result declares
    its Native coordinate. Labber stores a separate coordinates channel.
    """
    return RunSpec(
        tag=tag,
        result_type=result_type,
        cfg_type=cfg_type,
        cfg_schema_version="5.0",
        labber_builder=lambda result: _labber_sweep(
            result, unit, 1e-6 if unit == "s" else 1.0
        ),
    )
