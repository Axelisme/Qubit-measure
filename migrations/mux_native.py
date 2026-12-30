"""Native 3 mux grids: measured per-tone coordinates or a shared delay."""

import numpy as np
from zcu_tools.datafile import DataVariable

from migrations.iq_native import moments_variable, restore_iq
from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from migrations.run_values import RunValueAxis, RunValueSpec
from zcu_lab.v2.mux._moments import MuxIQStats
from zcu_lab.v2.mux.t1.core import MuxT1Result
from zcu_lab.v2.support.mux import (
    MuxAmpRabiResult,
    MuxLenRabiResult,
    MuxRabiResult,
    MuxSweepResult,
)
from zcu_lab.v2.support.mux_coherence import (
    MuxCoherenceResult,
)
from zcu_lab.v2.support.mux_flux import MuxFluxResult
from zcu_lab.v2.support.mux_persistence import MuxFreqResult


def _tone() -> VariableAxisSpec:
    return VariableAxisSpec(
        label="Tone", unit="", field_name="tone_indices", dtype=np.int64
    )


def _mean(
    key: str, axes: tuple[VariableAxisSpec, ...], field: str = "average"
) -> VariableSpec:
    return VariableSpec(
        key,
        axes,
        VariableZSpec(field, label="Signal", unit="a.u.", dtype=np.complex128),
    )


def _zipped(
    coordinate: VariableZSpec, mean_field: str
) -> tuple[VariableSpec, VariableSpec]:
    axes = (VariableAxisSpec.generated_arange(label="Point", unit=""), _tone())
    return VariableSpec("coordinates", axes, coordinate), _mean(
        "signals", axes, mean_field
    )


def _sweep(data: GroupedLoadData) -> MuxSweepResult:
    coordinates = data.variable("coordinates")
    signals = data.variable("signals")
    if any(
        not np.array_equal(a, b)
        for a, b in zip(coordinates.axes, signals.axes, strict=True)
    ):
        raise ValueError("Mux coordinate and signal axes must match")
    return MuxSweepResult(coordinates.axes[1], coordinates.z, signals.z)


def _spectrum(data: GroupedLoadData) -> MuxFreqResult:
    measured = _sweep(data)
    return MuxFreqResult(measured.tone_indices, measured.coordinates, measured.signals)


SPECTRUM = GroupedAxesSpec(
    variables=_zipped(
        VariableZSpec("coordinates", label="Drive frequency", unit="Hz", scale=1e6),
        "signals",
    ),
    result_type=MuxFreqResult,
    tag="mux/twotone_spectrum",
    result_builder=_spectrum,
    result_validator=MuxFreqResult.validate,
)


def _rabi[
    R: MuxRabiResult,
](
    tag: str,
    result_type: type[R],
    axis: VariableZSpec,
) -> GroupedAxesSpec[R]:
    coordinates, signal = _zipped(axis, "average")

    def restore(data: GroupedLoadData) -> R:
        measured = _sweep(data)
        average, stats = restore_iq(
            data.variable("signals"),
            data.variables.get(DataVariable("iq_moments")),
            MuxIQStats,
        )
        return result_type(
            measured.tone_indices, measured.coordinates, average=average, stats=stats
        )

    return GroupedAxesSpec(
        variables=(coordinates, signal, moments_variable(signal.axes)),
        result_type=result_type,
        tag=tag,
        result_builder=restore,
        result_validator=result_type.validate,
    )


AMP_RABI = _rabi(
    "mux/rabi/amp",
    MuxAmpRabiResult,
    VariableZSpec("coordinates", label="Pulse gain", unit=""),
)
LEN_RABI = _rabi(
    "mux/rabi/len",
    MuxLenRabiResult,
    VariableZSpec("coordinates", label="Pulse length", unit="s", scale=1e-6),
)


def _delay_grid(name: str, label: str) -> tuple[VariableSpec, VariableSpec]:
    axes = (
        VariableAxisSpec(label=label, unit="s", field_name="times", scale=1e-6),
        _tone(),
    )
    return _mean(name, axes), moments_variable(axes)


def _restore_t1(data: GroupedLoadData) -> MuxT1Result:
    mean = data.variable("data")
    times, indices = mean.axes
    average, stats = restore_iq(
        mean, data.variables.get(DataVariable("iq_moments")), MuxIQStats
    )
    return MuxT1Result(times, indices, average=average, stats=stats)


T1 = GroupedAxesSpec(
    variables=_delay_grid("data", "Delay"),
    result_type=MuxT1Result,
    tag="mux/t1",
    result_builder=_restore_t1,
    result_validator=MuxT1Result.validate,
)


def _coherence(
    tag: str,
) -> GroupedAxesSpec[MuxCoherenceResult]:
    def restore(data: GroupedLoadData) -> MuxCoherenceResult:
        mean = data.variable("signals")
        times, indices = mean.axes
        average, stats = restore_iq(
            mean, data.variables.get(DataVariable("iq_moments")), MuxIQStats
        )
        return MuxCoherenceResult(
            indices,
            times,
            average,
            data.run_values.vector("actual_detunes", dtype=np.float64),
            stats=stats,
        )

    return GroupedAxesSpec(
        variables=_delay_grid("signals", "Requested delay"),
        result_type=MuxCoherenceResult,
        tag=tag,
        result_builder=restore,
        result_validator=MuxCoherenceResult.validate,
        run_values=(
            RunValueSpec(
                field_name="actual_detunes",
                wire_name="actual_detunes",
                unit="Hz",
                scale=1e6,
                dtype=np.float64,
                allow_unknown=True,
                axis=RunValueAxis(variable=DataVariable("signals"), label="Tone"),
            ),
        ),
    )


ECHO = _coherence(
    "mux/time_domain/t2echo",
)
RAMSEY = _coherence(
    "mux/time_domain/t2ramsey",
)


def _flux_map(
    tag: str,
) -> GroupedAxesSpec[MuxFluxResult]:
    point = VariableAxisSpec.generated_arange(label="Point", unit="")
    flux = VariableAxisSpec.generated_arange(label="Flux point", unit="")

    def restore(data: GroupedLoadData) -> MuxFluxResult:
        flux_values = data.variable("flux_values")
        frequencies = data.variable("frequencies")
        signals = data.variable("signals")
        tones = signals.axes[-1]
        if any(
            not np.array_equal(saved.axes[-1], tones)
            for saved in (flux_values, frequencies)
        ):
            raise ValueError("Mux flux variables must share the original tone indices")
        return MuxFluxResult(tones, flux_values.z, frequencies.z, signals.z)

    return GroupedAxesSpec(
        variables=(
            VariableSpec(
                "flux_values",
                (flux, _tone()),
                VariableZSpec("flux_values", label="DC value", unit="native"),
            ),
            VariableSpec(
                "frequencies",
                (point, _tone()),
                VariableZSpec("frequencies", label="Frequency", unit="Hz", scale=1e6),
            ),
            _mean("signals", (point, flux, _tone()), "signals"),
        ),
        result_type=MuxFluxResult,
        tag=tag,
        result_builder=restore,
        result_validator=MuxFluxResult.validate,
    )


FLUX_MAPS = (
    _flux_map(
        "mux/onetone_flux_global",
    ),
    _flux_map(
        "mux/onetone_flux_local",
    ),
    _flux_map(
        "mux/twotone_flux_global",
    ),
    _flux_map(
        "mux/twotone_flux_local",
    ),
)
