"""Tone-major mux flux results and native data mapping."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Self

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import DataArray, Variable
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


@dataclass(frozen=True)
class MuxFluxResult(BaseResult):
    """Original indices and tone-major maps, including stopped scans.

    tone_indices is int64 (K,) in participant order. flux_values is float64
    (K,F), in native driver units. frequencies is float64 (K,P), absolute MHz.
    signals is complex128 (K,F,P); only completed flux points are published.
    Unfinished flux points remain NaN, including a cancelled inner spectrum.
    """

    tone_indices: Annotated[NDArray[np.int64], DataMeta("Tone")]
    flux_values: Annotated[
        NDArray[np.float64],
        DataMeta("DC value", dims=("Tone", "Flux point"), unit="native"),
    ]
    frequencies: Annotated[
        NDArray[np.float64],
        DataMeta("Frequency", dims=("Tone", "Frequency point"), unit="MHz"),
    ]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Tone", "Flux point", "Frequency point"), unit="a.u."),
    ]

    def save(self) -> dict[str, DataArray]:
        validate_flux_result(self)
        return super().save()

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        result = super().load(data, **custom_fields)
        validate_flux_result(result)
        return result


@dataclass(frozen=True)
class ToneFluxMap:
    """The completed spectra of one tone.

    biases is float64 (F,) in native driver units, frequencies float64 (P,) in
    MHz and signals complex128 (F, P). Biases that Stop left unfinished are absent.
    """

    biases: NDArray[np.float64]
    frequencies: NDArray[np.float64]
    signals: NDArray[np.complex128]


def completed_tone_map(result: MuxFluxResult, tone: int) -> ToneFluxMap:
    """Return the completed spectra of the tone with this original index.

    Raise ValueError for a malformed result, a tone that was not acquired, or
    fewer than two completed biases.
    """
    validate_flux_result(result)
    rows = np.flatnonzero(result.tone_indices == tone)
    if not rows.size:
        acquired = result.tone_indices.tolist()
        raise ValueError(f"Tone {tone} was not acquired; choose one of {acquired}")
    row = rows[0]
    complete = np.isfinite(result.signals[row]).all(axis=1)
    if np.count_nonzero(complete) < 2:
        raise ValueError(f"Tone {tone} has fewer than two completed bias points")
    return ToneFluxMap(
        result.flux_values[row, complete],
        result.frequencies[row],
        result.signals[row, complete],
    )


def mux_flux_run_spec[C: ConfigBase](
    cfg_type: type[C], *, tag: str
) -> RunSpec[MuxFluxResult, C]:
    """Declare a flux variant with cfg 6.0, historical reads and independent logs.

    cfg_type and tag identify the variant. Both Native readers restore the
    planned tone, bias and frequency grids and keep NaN gaps after Stop.
    Labber preserves the separate coordinate logs and tone-sliced signal logs.
    Invalid declarations raise ValueError. No library or alias is read.
    """
    tone = VariableAxisSpec(
        label="Tone", unit="", field_name="tone_indices", dtype=np.int64
    )
    point = VariableAxisSpec.generated_arange(label="Point", unit="", dtype=np.int64)
    flux = VariableAxisSpec.generated_arange(
        label="Flux point", unit="", dtype=np.int64
    )

    def build(data: GroupedLoadData[C]) -> MuxFluxResult:
        values = data.variable("flux_values")
        frequencies = data.variable("frequencies")
        signals = data.variable("signals")
        if not np.array_equal(values.axes[-1], signals.axes[-1]) or not np.array_equal(
            frequencies.axes[-1], signals.axes[-1]
        ):
            raise ValueError("mux flux variables must share original tone indices")
        result = MuxFluxResult(
            signals.axes[-1].astype(np.int64),
            values.z.astype(np.float64),
            frequencies.z.astype(np.float64),
            signals.z.astype(np.complex128),
        )
        validate_flux_result(result)
        return result

    variables = (
        VariableSpec(
            variable="flux_values",
            axes=(flux, tone),
            z=VariableZSpec(
                field_name="flux_values",
                label="DC value",
                unit="native",
                dtype=np.float64,
            ),
        ),
        VariableSpec(
            variable="frequencies",
            axes=(point, tone),
            z=VariableZSpec(
                field_name="frequencies",
                label="Frequency",
                unit="Hz",
                scale=1e6,
                dtype=np.float64,
            ),
        ),
        VariableSpec(
            variable="signals",
            axes=(point, flux, tone),
            z=VariableZSpec(
                field_name="signals",
                label="Signal",
                unit="a.u.",
                dtype=np.complex128,
            ),
        ),
    )

    def labber_maps(result: MuxFluxResult) -> dict[str, Variable]:
        # Keep the indexed logs; physical coordinates may differ between tones.
        return {
            str(var.data_variable): var.variable_from_result(result, context=tag)
            for var in variables
        }

    return RunSpec(
        tag=tag,
        result_type=MuxFluxResult,
        cfg_type=cfg_type,
        cfg_schema_version="6.0",
        labber_layout="independent",
        labber_builder=labber_maps,
        native_v3=GroupedAxesSpec(
            variables=variables,
            result_type=MuxFluxResult,
            cfg_type=cfg_type,
            tag=tag,
            result_builder=build,
            result_validator=validate_flux_result,
            cfg_schema_version="6.0",
            labber_layout="independent",
        ),
    )


def validate_flux_result(result: MuxFluxResult) -> None:
    """Reject malformed tone-major map shapes and nonfinite planned axes.

    NaN signals are allowed for incomplete flux points. Indices must be unique
    nonnegative integers. Coordinate axes must have at least one point.
    """
    indices = result.tone_indices
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or len(indices) == 0
        or len(set(indices)) != len(indices)
        or np.any(indices < 0)
    ):
        raise ValueError("tone_indices must be unique nonnegative original indices")
    k = len(indices)
    if (
        result.flux_values.ndim != 2
        or result.frequencies.ndim != 2
        or result.flux_values.shape[0] != k
        or result.frequencies.shape[0] != k
    ):
        raise ValueError("flux_values and frequencies must be tone-major matrices")
    f, p = result.flux_values.shape[1], result.frequencies.shape[1]
    if (
        not f
        or not p
        or result.signals.shape != (k, f, p)
        or not np.isfinite(result.flux_values).all()
        or not np.isfinite(result.frequencies).all()
    ):
        raise ValueError("signals must match finite planned tone/flux/frequency axes")
