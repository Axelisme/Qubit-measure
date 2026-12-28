"""Native grouped mapping for independent zipped coordinates and averaged IQ."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import DataArray, DataVariable, Variable
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    GroupedAxesSpec,
    GroupedLoadData,
    RunSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)

from zcu_lab.v2.mux._moments import (
    MuxIQStats,
    iq_moments_variable,
    restore_iq_moments,
)
from zcu_lab.v2.support.iq_mean import average_without_sums

from .mux import MuxRabiResult, MuxSweepResult, validate_mux_result

_ZIP_AXES = (
    VariableAxisSpec.generated_arange(label="Point", unit="", dtype=np.int64),
    VariableAxisSpec(label="Tone", unit="", field_name="tone_indices", dtype=np.int64),
)


def _sweep_variables(label: str, unit: str, scale: float) -> tuple[VariableSpec, ...]:
    return (
        VariableSpec(
            "coordinates",
            _ZIP_AXES,
            VariableZSpec("coordinates", label=label, unit=unit, scale=scale),
        ),
        VariableSpec(
            "signals",
            _ZIP_AXES,
            VariableZSpec("signals", label="Signal", unit="a.u.", dtype=np.complex128),
        ),
    )


def _sweep_result[T: ConfigBase](data: GroupedLoadData[T]) -> MuxSweepResult:
    coordinates = data.variable("coordinates")
    signals = data.variable("signals")
    if any(
        not np.array_equal(a, b)
        for a, b in zip(coordinates.axes, signals.axes, strict=True)
    ):
        raise ValueError("Mux coordinate and signal axes must match")
    expected = np.arange(coordinates.z.shape[1], dtype=np.int64)
    if not np.array_equal(coordinates.axes[0], expected):
        raise ValueError("Mux Point axis must preserve original zip indices")
    return MuxSweepResult(
        coordinates.axes[1].astype(np.int64),
        coordinates.z.astype(np.float64),
        signals.z.astype(np.complex128),
    )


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


def mux_frequency_run_spec[T: ConfigBase](
    cfg_type: type[T],
) -> RunSpec[MuxFreqResult, T]:
    """Declare two-tone spectrum cfg 5.0, historical reads and zipped Labber logs.

    cfg_type is the leaf's typed cfg. The paired Labber variables share original
    Tone and Point axes; physical frequencies (Hz) are the coordinate channel.
    No I/O occurs. Invalid declarations or incompatible data raise ValueError.
    """
    tag = "mux/twotone_spectrum"
    variables = _sweep_variables("Drive frequency", "Hz", 1e6)

    def build(data: GroupedLoadData[T]) -> MuxFreqResult:
        result = _sweep_result(data)
        return MuxFreqResult(result.tone_indices, result.coordinates, result.signals)

    def labber_spectra(result: MuxFreqResult) -> dict[str, Variable]:
        return {
            str(var.data_variable): var.variable_from_result(result, context=tag)
            for var in variables
        }

    return RunSpec(
        tag=tag,
        result_type=MuxFreqResult,
        cfg_type=cfg_type,
        cfg_schema_version="5.0",
        labber_builder=labber_spectra,
        native_v3=GroupedAxesSpec(
            variables=variables,
            result_type=MuxFreqResult,
            cfg_type=cfg_type,
            tag=tag,
            result_builder=build,
            result_validator=validate_mux_result,
            cfg_schema_version="5.0",
        ),
    )


def mux_rabi_run_spec[R: MuxRabiResult, C: ConfigBase](
    result_type: type[R],
    cfg_type: type[C],
    *,
    tag: str,
    coordinate_label: str,
    unit: Literal["", "s"],
) -> RunSpec[R, C]:
    """Declare mux Rabi cfg 5.0 with v3 Load and the historical Labber grid.

    unit is empty for gain and s for length; length is in µs in memory.
    Labber exports coordinates then mean IQ. Historical mean-only files
    restore without statistics. A v3 moments array must match the mean grid.
    """
    coordinates, signal = _sweep_variables(
        coordinate_label, unit, 1e-6 if unit == "s" else 1.0
    )

    def build(data: GroupedLoadData[C]) -> R:
        mean = _sweep_result(data)
        moments = restore_iq_moments(
            data.variables.get(DataVariable("iq_moments")), data.variable("signals")
        )
        return result_type(
            mean.tone_indices,
            mean.coordinates,
            average=average_without_sums(moments, mean.signals),
            stats=None if moments is None else MuxIQStats(moments),
        )

    def labber_rabi(result: R) -> dict[str, Variable]:
        return {
            str(var.data_variable): var.variable_from_result(result, context=tag)
            for var in (coordinates, signal)
        }

    return RunSpec(
        tag=tag,
        result_type=result_type,
        cfg_type=cfg_type,
        cfg_schema_version="5.0",
        labber_builder=labber_rabi,
        native_v3=GroupedAxesSpec(
            variables=(
                coordinates,
                replace(signal, z=replace(signal.z, field_name="average")),
                iq_moments_variable(_ZIP_AXES),
            ),
            result_type=result_type,
            cfg_type=cfg_type,
            tag=tag,
            result_builder=build,
            cfg_schema_version="5.0",
            labber_variables=("coordinates", "signals"),
        ),
    )
