"""Native 3 mux grids: measured per-tone coordinates or a shared delay."""

import numpy as np
from zcu_tools.cfg_model import ConfigBase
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
from zcu_lab.v2.mux.amp_rabi.core import MuxAmpRabiCfg
from zcu_lab.v2.mux.len_rabi.core import MuxLenRabiCfg
from zcu_lab.v2.mux.onetone_flux_global.core import OnetoneFluxGlobalCfg
from zcu_lab.v2.mux.onetone_flux_local.core import OnetoneFluxLocalCfg
from zcu_lab.v2.mux.t1.core import MuxT1Cfg, MuxT1Result
from zcu_lab.v2.mux.t2echo.core import MuxT2EchoCfg
from zcu_lab.v2.mux.t2ramsey.core import MuxT2RamseyCfg
from zcu_lab.v2.mux.twotone_flux_global.core import TwotoneFluxGlobalCfg
from zcu_lab.v2.mux.twotone_flux_local.core import TwotoneFluxLocalCfg
from zcu_lab.v2.mux.twotone_spectrum.core import MuxFreqCfg
from zcu_lab.v2.support.mux import (
    MuxAmpRabiResult,
    MuxLenRabiResult,
    MuxRabiResult,
    MuxSweepResult,
    validate_mux_result,
)
from zcu_lab.v2.support.mux_coherence import (
    MuxCoherenceResult,
    validate_coherence_result,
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


def _sweep[C: ConfigBase](data: GroupedLoadData[C]) -> MuxSweepResult:
    coordinates = data.variable("coordinates")
    signals = data.variable("signals")
    if any(
        not np.array_equal(a, b)
        for a, b in zip(coordinates.axes, signals.axes, strict=True)
    ):
        raise ValueError("Mux coordinate and signal axes must match")
    return MuxSweepResult(coordinates.axes[1], coordinates.z, signals.z)


def _spectrum(data: GroupedLoadData[MuxFreqCfg]) -> MuxFreqResult:
    measured = _sweep(data)
    return MuxFreqResult(measured.tone_indices, measured.coordinates, measured.signals)


SPECTRUM = GroupedAxesSpec(
    variables=_zipped(
        VariableZSpec("coordinates", label="Drive frequency", unit="Hz", scale=1e6),
        "signals",
    ),
    result_type=MuxFreqResult,
    cfg_type=MuxFreqCfg,
    tag="mux/twotone_spectrum",
    cfg_schema_version="5.0",
    result_builder=_spectrum,
    result_validator=validate_mux_result,
)


def _rabi[R: MuxRabiResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    result_type: type[R],
    axis: VariableZSpec,
) -> GroupedAxesSpec[R, C]:
    coordinates, signal = _zipped(axis, "average")

    def restore(data: GroupedLoadData[C]) -> R:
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
        cfg_type=cfg_type,
        tag=tag,
        cfg_schema_version="5.0",
        result_builder=restore,
        result_validator=result_type.validate,
    )


AMP_RABI = _rabi(
    "mux/rabi/amp",
    MuxAmpRabiCfg,
    MuxAmpRabiResult,
    VariableZSpec("coordinates", label="Pulse gain", unit=""),
)
LEN_RABI = _rabi(
    "mux/rabi/len",
    MuxLenRabiCfg,
    MuxLenRabiResult,
    VariableZSpec("coordinates", label="Pulse length", unit="s", scale=1e-6),
)


def _delay_grid(name: str, label: str) -> tuple[VariableSpec, VariableSpec]:
    axes = (
        VariableAxisSpec(label=label, unit="s", field_name="times", scale=1e-6),
        _tone(),
    )
    return _mean(name, axes), moments_variable(axes)


def _restore_t1(data: GroupedLoadData[MuxT1Cfg]) -> MuxT1Result:
    mean = data.variable("data")
    times, indices = mean.axes
    average, stats = restore_iq(
        mean, data.variables.get(DataVariable("iq_moments")), MuxIQStats
    )
    return MuxT1Result(times, indices, average=average, stats=stats)


T1 = GroupedAxesSpec(
    variables=_delay_grid("data", "Delay"),
    result_type=MuxT1Result,
    cfg_type=MuxT1Cfg,
    tag="mux/t1",
    cfg_schema_version="5.0",
    result_builder=_restore_t1,
    result_validator=MuxT1Result.validate,
)


def _coherence[C: ConfigBase](
    tag: str, cfg_type: type[C]
) -> GroupedAxesSpec[MuxCoherenceResult, C]:
    def restore(data: GroupedLoadData[C]) -> MuxCoherenceResult:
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
        cfg_type=cfg_type,
        tag=tag,
        cfg_schema_version="4.0",
        result_builder=restore,
        result_validator=validate_coherence_result,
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


ECHO = _coherence("mux/time_domain/t2echo", MuxT2EchoCfg)
RAMSEY = _coherence("mux/time_domain/t2ramsey", MuxT2RamseyCfg)


def _flux_map[C: ConfigBase](
    tag: str, cfg_type: type[C]
) -> GroupedAxesSpec[MuxFluxResult, C]:
    point = VariableAxisSpec.generated_arange(label="Point", unit="")
    flux = VariableAxisSpec.generated_arange(label="Flux point", unit="")

    def restore(data: GroupedLoadData[C]) -> MuxFluxResult:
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
        cfg_type=cfg_type,
        cfg_schema_version="6.0",
        tag=tag,
        result_builder=restore,
        result_validator=MuxFluxResult.validate,
    )


FLUX_MAPS = (
    _flux_map("mux/onetone_flux_global", OnetoneFluxGlobalCfg),
    _flux_map("mux/onetone_flux_local", OnetoneFluxLocalCfg),
    _flux_map("mux/twotone_flux_global", TwotoneFluxGlobalCfg),
    _flux_map("mux/twotone_flux_local", TwotoneFluxLocalCfg),
)
