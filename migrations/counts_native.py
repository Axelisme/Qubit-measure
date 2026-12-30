"""Offline count grids and their recorded or protocol-defined class identities."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import BaseResult
from zcu_tools.program.v2.read_axes import ProductSums

from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
    LoadedVariableData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from migrations.run_values import ReadoutClassesSpec
from zcu_lab.v2.singleshot.ac_stark.core import AcStarkCfg, AcStarkResult, AcStarkStats
from zcu_lab.v2.singleshot.mist.freq.core import FreqCfg, FreqResult
from zcu_lab.v2.singleshot.mist.power.core import PowerCfg, PowerResult
from zcu_lab.v2.singleshot.mist.power_freq.core import FreqPowerCfg, FreqPowerResult
from zcu_lab.v2.singleshot.mist.pre_freq.core import PreFreqCfg, PreFreqResult
from zcu_lab.v2.singleshot.mist.statistics import MISTStats
from zcu_lab.v2.singleshot.reset_check.core import (
    ResetCheckCfg,
    ResetCheckResult,
    ResetCheckStats,
)
from zcu_lab.v2.singleshot.t1.core import T1Cfg, T1Result, T1Stats
from zcu_lab.v2.singleshot.t1_tone.core import (
    T1WithToneCfg,
    T1WithToneResult,
    T1WithToneStats,
)
from zcu_lab.v2.singleshot.t1_tone_sweep.core import T1WithToneSweepStats
from zcu_lab.v2.singleshot.t1_tone_sweep.freq import (
    T1WithToneSweepFreqCfg,
    T1WithToneSweepFreqResult,
)
from zcu_lab.v2.singleshot.t1_tone_sweep.gain import (
    T1WithToneSweepGainCfg,
    T1WithToneSweepGainResult,
)
from zcu_lab.v2.two_qubit._readout import HeraldedPairStats, PairStats
from zcu_lab.v2.two_qubit.chevron.core import ChevronCfg, ChevronResult
from zcu_lab.v2.two_qubit.conditional_phase.core import (
    ConditionalPhaseCfg,
    ConditionalPhaseResult,
)
from zcu_lab.v2.two_qubit.conditional_phase_heralded.config import (
    ConditionalPhaseHeraldedCfg,
)
from zcu_lab.v2.two_qubit.conditional_phase_heralded.core import (
    ConditionalPhaseHeraldedResult,
)
from zcu_lab.v2.two_qubit.conditional_spectroscopy.core import (
    SpectroscopyCfg,
    SpectroscopyResult,
)
from zcu_lab.v2.two_qubit.conditional_spectroscopy_flux_dep.core import (
    SpectroscopyFluxDepCfg,
    SpectroscopyFluxDepResult,
)
from zcu_lab.v2.two_qubit.conditional_spectroscopy_flux_dep_heralded.core import (
    HeraldedSpectroscopyFluxDepCfg,
    HeraldedSpectroscopyFluxDepResult,
)
from zcu_lab.v2.two_qubit.conditional_spectroscopy_heralded.core import (
    HeraldedSpectroscopyCfg,
    HeraldedSpectroscopyResult,
)
from zcu_lab.v2.two_qubit.constructive_phase.core import (
    ConstructivePhaseCfg,
    ConstructivePhaseResult,
)
from zcu_lab.v2.two_qubit.cz_amplitude.core import CZAmplitudeCfg, CZAmplitudeResult
from zcu_lab.v2.two_qubit.idle_zz.core import IdleZZCfg, IdleZZResult
from zcu_lab.v2.two_qubit.idle_zz_flux_dep.core import (
    IdleZZFluxDepCfg,
    IdleZZFluxDepResult,
)
from zcu_lab.v2.two_qubit.local_z.core import LocalZCfg, LocalZResult
from zcu_lab.v2.two_qubit.local_z_heralded.core import (
    LocalZHeraldedCfg,
    LocalZHeraldedResult,
)
from zcu_lab.v2.two_qubit.rb.core import RBCfg, RBResult
from zcu_lab.v2.two_qubit.rb_heralded.core import RBHeraldedCfg, RBHeraldedResult
from zcu_lab.v2.twotone._centroid3_counts import STATE_LABELS, Centroid3Counts
from zcu_lab.v2.twotone.raman_gf.core import RamanGFCfg, RamanGFResult
from zcu_lab.v2.twotone.stirap.amplitude.core import (
    StirapAmplitudeCfg,
    StirapAmplitudeResult,
)
from zcu_lab.v2.twotone.stirap.delay.core import StirapDelayCfg, StirapDelayResult
from zcu_lab.v2.twotone.stirap.detuning.core import (
    StirapDetuningCfg,
    StirapDetuningResult,
)


def _grid_fields(
    variable: VariableSpec, counts: LoadedVariableData
) -> dict[str, np.ndarray | ProductSums]:
    return {
        axis.field_name: values
        for axis, values in zip(variable.axes, counts.axes, strict=True)
        if axis.field_name is not None
    }


def _counts[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    stats_type: type[ProductSums],
    variable: VariableSpec,
) -> GroupedAxesSpec[R, C]:
    """Declare one count grid whose file records its readout classes."""

    def restore(data: GroupedLoadData[C]) -> R:
        counts = data.variable(variable.data_variable)
        classes = data.run_values.readout_classes("stats.classes")
        fields = _grid_fields(variable, counts)
        fields["stats"] = stats_type(counts.z, classes=classes)
        return result_type(**fields)

    return GroupedAxesSpec(
        variables=(variable,),
        result_type=result_type,
        cfg_type=cfg_type,
        cfg_schema_version=version,
        tag=tag,
        result_builder=restore,
        result_validator=result_type.validate,
        run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
    )


def _numbered_counts[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    stats: Callable[[NDArray[np.float64]], ProductSums],
    variable: VariableSpec,
) -> GroupedAxesSpec[R, C]:
    """Declare one count grid whose file only numbers its classes.

    stats names the columns. The calibration stayed in cfg, so the restored
    classes have no confusion matrix.
    """

    def restore(data: GroupedLoadData[C]) -> R:
        counts = data.variable(variable.data_variable)
        fields = _grid_fields(variable, counts)
        fields["stats"] = stats(counts.z)
        return result_type(**fields)

    return GroupedAxesSpec(
        variables=(variable,),
        result_type=result_type,
        cfg_type=cfg_type,
        cfg_schema_version=version,
        tag=tag,
        result_builder=restore,
        result_validator=result_type.validate,
    )


def _mist_stats(sums: NDArray[np.float64]) -> MISTStats:
    return MISTStats(sums, classes=(ReadoutClasses(("g", "e", "other"), None),))


def _tone_sweep_stats(sums: NDArray[np.float64]) -> T1WithToneSweepStats:
    classes = (ReadoutClasses(("g", "e", "other"), None),)
    return T1WithToneSweepStats(sums, classes=classes)


def _centroid3_stats(sums: NDArray[np.float64]) -> Centroid3Counts:
    return Centroid3Counts(sums, classes=(ReadoutClasses(STATE_LABELS, None),))


def _pair[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    label: str,
    *scan_axes: VariableAxisSpec,
) -> GroupedAxesSpec[R, C]:
    sums = VariableSpec(
        "sums",
        (
            VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
            VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
            *scan_axes,
        ),
        VariableZSpec("stats.sums", label=label, unit=""),
    )
    return _counts(tag, cfg_type, version, result_type, PairStats, sums)


PAIR_EXPERIMENTS = (
    _pair(
        "two_qubit/chevron",
        ChevronCfg,
        "7.2",
        ChevronResult,
        "Terminal class counts",
        VariableAxisSpec(
            label="Drive duration", unit="s", field_name="durations", scale=1e-6
        ),
        VariableAxisSpec(
            label="Common drive frequency",
            unit="Hz",
            field_name="coordinates",
            scale=1e6,
        ),
    ),
    _pair(
        "two_qubit/conditional_phase",
        ConditionalPhaseCfg,
        "9.2",
        ConditionalPhaseResult,
        "Joint class counts",
        VariableAxisSpec(
            label="Common CZ frequency", unit="Hz", field_name="frequencies", scale=1e6
        ),
        VariableAxisSpec(
            label="CZ gate count", unit="", field_name="gate_counts", dtype=np.int64
        ),
        VariableAxisSpec(
            label="Projection X or Y", unit="", values=(0, 1), dtype=np.int64
        ),
        VariableAxisSpec(
            label="Spectator I or Xπ", unit="", values=(0, 1), dtype=np.int64
        ),
    ),
    _pair(
        "two_qubit/conditional_spectroscopy",
        SpectroscopyCfg,
        "10.1",
        SpectroscopyResult,
        "Joint class counts",
        VariableAxisSpec(
            label="Probe frequency", unit="Hz", field_name="frequencies", scale=1e6
        ),
        VariableAxisSpec(
            label="Prepared Qubit2", unit="", values=(0, 1), dtype=np.int64
        ),
        VariableAxisSpec(
            label="Prepared Qubit1", unit="", values=(0, 1), dtype=np.int64
        ),
    ),
    _pair(
        "two_qubit/constructive_phase",
        ConstructivePhaseCfg,
        "7.2",
        ConstructivePhaseResult,
        "Terminal class counts",
        VariableAxisSpec(
            label="Drive duration", unit="s", field_name="durations", scale=1e-6
        ),
        VariableAxisSpec(
            label="Qubit2 relative to Qubit1 phase",
            unit="deg",
            field_name="coordinates",
        ),
    ),
    _pair(
        "two_qubit/cz_amplitude",
        CZAmplitudeCfg,
        "8.2",
        CZAmplitudeResult,
        "Joint class counts",
        VariableAxisSpec(label="Common gain scale", unit="", field_name="scales"),
    ),
    _pair(
        "two_qubit/idle_zz",
        IdleZZCfg,
        "9.1",
        IdleZZResult,
        "Class counts",
        VariableAxisSpec(label="Delay", unit="s", field_name="delays", scale=1e-6),
        VariableAxisSpec(
            label="Spectator state (0=I, 1=Xπ)", unit="", values=(0, 1), dtype=np.int64
        ),
    ),
    _pair(
        "two_qubit/local_z",
        LocalZCfg,
        "8.1",
        LocalZResult,
        "Joint class counts",
        VariableAxisSpec(
            label="CZ gate count", unit="", field_name="gate_counts", dtype=np.int64
        ),
        VariableAxisSpec(
            label="Projection X or Y", unit="", values=(0, 1), dtype=np.int64
        ),
        VariableAxisSpec(
            label="Target Qubit1 or Qubit2", unit="", values=(0, 1), dtype=np.int64
        ),
    ),
    _pair(
        "two_qubit/rb",
        RBCfg,
        "9.1",
        RBResult,
        "Joint class counts",
        VariableAxisSpec(
            label="Clifford depth", unit="", field_name="depths", dtype=np.int64
        ),
        VariableAxisSpec(label="Arm", unit="", values=(0, 1), dtype=np.int64),
        VariableAxisSpec(label="Seed", unit="", field_name="seeds", dtype=np.int64),
    ),
)


def _heralded[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    *scan_axes: VariableAxisSpec,
) -> GroupedAxesSpec[R, C]:
    sums = VariableSpec(
        "sums",
        (
            VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
            VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
            VariableAxisSpec.generated_arange(label="herald_qubit2", unit=""),
            VariableAxisSpec.generated_arange(label="herald_qubit1", unit=""),
            VariableAxisSpec(
                label="X mask (0=II, 1=IX, 2=XI, 3=XX)",
                unit="",
                values=(0, 1, 2, 3),
                dtype=np.int64,
            ),
            *scan_axes,
        ),
        VariableZSpec("stats.sums", label="Herald × terminal class counts", unit=""),
    )
    return _counts(tag, cfg_type, version, result_type, HeraldedPairStats, sums)


def _dc_values() -> VariableAxisSpec:
    return VariableAxisSpec(
        label="DC source value", unit="a.u.", field_name="dc_values"
    )


def _probe_frequency() -> VariableAxisSpec:
    return VariableAxisSpec(
        label="Probe frequency", unit="Hz", field_name="frequencies", scale=1e6
    )


FLUX_AND_HERALDED_PAIRS = (
    _pair(
        "two_qubit/conditional_spectroscopy_flux_dep",
        SpectroscopyFluxDepCfg,
        "1.1",
        SpectroscopyFluxDepResult,
        "Joint class counts",
        _probe_frequency(),
        VariableAxisSpec(
            label="Prepared Qubit2", unit="", values=(0, 1), dtype=np.int64
        ),
        VariableAxisSpec(
            label="Prepared Qubit1", unit="", values=(0, 1), dtype=np.int64
        ),
        _dc_values(),
    ),
    _pair(
        "two_qubit/idle_zz_flux_dep",
        IdleZZFluxDepCfg,
        "1.1",
        IdleZZFluxDepResult,
        "Class counts",
        VariableAxisSpec(label="Delay", unit="s", field_name="delays", scale=1e-6),
        VariableAxisSpec(
            label="Spectator state (0=I, 1=Xπ)", unit="", values=(0, 1), dtype=np.int64
        ),
        _dc_values(),
    ),
    _heralded(
        "two_qubit/conditional_phase_heralded",
        ConditionalPhaseHeraldedCfg,
        "7.1",
        ConditionalPhaseHeraldedResult,
        VariableAxisSpec(
            label="Common CZ frequency", unit="Hz", field_name="frequencies", scale=1e6
        ),
        VariableAxisSpec(
            label="CZ gate count", unit="", field_name="gate_counts", dtype=np.int64
        ),
        VariableAxisSpec(
            label="Projection X or Y", unit="", values=(0, 1), dtype=np.int64
        ),
    ),
    _heralded(
        "two_qubit/conditional_spectroscopy_flux_dep_heralded",
        HeraldedSpectroscopyFluxDepCfg,
        "1.1",
        HeraldedSpectroscopyFluxDepResult,
        _probe_frequency(),
        _dc_values(),
    ),
    _heralded(
        "two_qubit/conditional_spectroscopy_heralded",
        HeraldedSpectroscopyCfg,
        "6.1",
        HeraldedSpectroscopyResult,
        _probe_frequency(),
    ),
    _heralded(
        "two_qubit/local_z_heralded",
        LocalZHeraldedCfg,
        "4.1",
        LocalZHeraldedResult,
        VariableAxisSpec(
            label="CZ gate count", unit="", field_name="gate_counts", dtype=np.int64
        ),
        VariableAxisSpec(
            label="Projection X or Y", unit="", values=(0, 1), dtype=np.int64
        ),
        VariableAxisSpec(
            label="Target Qubit1 or Qubit2", unit="", values=(0, 1), dtype=np.int64
        ),
    ),
    _heralded(
        "two_qubit/rb_heralded",
        RBHeraldedCfg,
        "7.1",
        RBHeraldedResult,
        VariableAxisSpec(
            label="Clifford depth", unit="", field_name="depths", dtype=np.int64
        ),
        VariableAxisSpec(label="Arm", unit="", values=(0, 1), dtype=np.int64),
        VariableAxisSpec(label="Seed", unit="", field_name="seeds", dtype=np.int64),
    ),
)


def _population(
    label: str, unit: str, *axes: VariableAxisSpec, fixed: bool = False
) -> VariableSpec:
    population = (
        VariableAxisSpec(
            label="Population", unit="None", values=(0, 1, 2), dtype=np.int64
        )
        if fixed
        else VariableAxisSpec.generated_arange(label="Population", unit="None")
    )
    return VariableSpec(
        "counts",
        (population, *axes),
        VariableZSpec("stats.sums", label=label, unit=unit),
    )


AC_STARK = _counts(
    "singleshot/ac_stark",
    AcStarkCfg,
    "4.0",
    AcStarkResult,
    AcStarkStats,
    _population(
        "Counts",
        "shots",
        VariableAxisSpec(field_name="freqs", label="Frequency", unit="Hz", scale=1e6),
        VariableAxisSpec(field_name="gains", label="Stark Pulse Gain", unit="a.u."),
    ),
)


def _mist[R: BaseResult, C: ConfigBase](
    tag: str, cfg_type: type[C], result_type: type[R], *axes: VariableAxisSpec
) -> GroupedAxesSpec[R, C]:
    return _numbered_counts(
        tag,
        cfg_type,
        "4.0",
        result_type,
        _mist_stats,
        _population("Counts", "shots", *axes, fixed=True),
    )


def _t1_grid() -> VariableSpec:
    return _population(
        "Class counts",
        "count",
        VariableAxisSpec(
            values=(0, 1), label="Initial State", unit="None", dtype=np.int64
        ),
        VariableAxisSpec(field_name="lengths", label="Time", unit="s", scale=1e-6),
    )


SINGLESHOT_COUNTS = (
    _mist(
        "singleshot/mist/freq",
        FreqCfg,
        FreqResult,
        VariableAxisSpec(field_name="freqs", label="Drive Freq", unit="Hz", scale=1e6),
    ),
    _mist(
        "singleshot/mist/power",
        PowerCfg,
        PowerResult,
        VariableAxisSpec(field_name="gains", label="Drive gain", unit="a.u."),
    ),
    _mist(
        "singleshot/mist/power_freq",
        FreqPowerCfg,
        FreqPowerResult,
        VariableAxisSpec(field_name="freqs", label="Drive Freq", unit="Hz", scale=1e6),
        VariableAxisSpec(field_name="gains", label="Drive gain", unit="a.u."),
    ),
    _mist(
        "singleshot/mist/pre_freq",
        PreFreqCfg,
        PreFreqResult,
        VariableAxisSpec(
            field_name="freqs", label="PrePulse frequency", unit="Hz", scale=1e6
        ),
    ),
    _counts(
        "singleshot/reset_check",
        ResetCheckCfg,
        "4.0",
        ResetCheckResult,
        ResetCheckStats,
        _population(
            "Class counts",
            "count",
            VariableAxisSpec(
                values=(0, 1, 2), label="Reset State", unit="None", dtype=np.int64
            ),
            VariableAxisSpec(field_name="gains", label="Gain", unit="a.u."),
        ),
    ),
    _counts("singleshot/t1", T1Cfg, "5.0", T1Result, T1Stats, _t1_grid()),
    _counts(
        "singleshot/t1/t1_with_tone",
        T1WithToneCfg,
        "5.0",
        T1WithToneResult,
        T1WithToneStats,
        _t1_grid(),
    ),
)


def _tone_sweep[R: BaseResult, C: ConfigBase](
    tag: str, cfg_type: type[C], result_type: type[R], outer: VariableAxisSpec
) -> GroupedAxesSpec[R, C]:
    return _numbered_counts(
        tag,
        cfg_type,
        "6.0",
        result_type,
        _tone_sweep_stats,
        _population(
            "Class counts",
            "count",
            VariableAxisSpec(field_name="lengths", label="Time", unit="s", scale=1e-6),
            VariableAxisSpec(
                values=(0, 1), label="Initial State", unit="None", dtype=np.int64
            ),
            outer,
            fixed=True,
        ),
    )


T1_TONE_SWEEPS = (
    _tone_sweep(
        "singleshot/t1_tone_sweep/freq",
        T1WithToneSweepFreqCfg,
        T1WithToneSweepFreqResult,
        VariableAxisSpec(field_name="xs", label="Sweep Value", unit="Hz", scale=1e6),
    ),
    _tone_sweep(
        "singleshot/t1_tone_sweep/gain",
        T1WithToneSweepGainCfg,
        T1WithToneSweepGainResult,
        VariableAxisSpec(field_name="xs", label="Sweep Value", unit="a.u."),
    ),
)


def _restore_raman(data: GroupedLoadData[RamanGFCfg]) -> RamanGFResult:
    return RamanGFResult(
        stats=_centroid3_stats(data.variable("counts").z),
        detunings=data.variable("detuning").z,
        gains=data.variable("gain").z,
    )


def _raman_point(name: str, z: VariableZSpec) -> VariableSpec:
    return VariableSpec(
        name, (VariableAxisSpec.generated_arange(label="Point", unit="None"),), z
    )


def _states() -> VariableAxisSpec:
    return VariableAxisSpec(
        label="State", unit="None", values=(0, 1, 2), dtype=np.int64
    )


RAMAN_GF = GroupedAxesSpec(
    variables=(
        VariableSpec(
            "counts",
            (
                _states(),
                VariableAxisSpec.generated_arange(label="Point", unit="None"),
            ),
            VariableZSpec("counts", label="Shot count", unit="None"),
        ),
        _raman_point(
            "detuning",
            VariableZSpec("detunings", label="Two-photon detuning", unit="MHz"),
        ),
        _raman_point("gain", VariableZSpec("gains", label="Drive gain", unit="a.u.")),
    ),
    result_type=RamanGFResult,
    cfg_type=RamanGFCfg,
    cfg_schema_version="5.0",
    tag="twotone/raman_gf",
    result_builder=_restore_raman,
    result_validator=RamanGFResult.validate,
)


STIRAP = (
    _numbered_counts(
        "twotone/stirap/amplitude",
        StirapAmplitudeCfg,
        "3.0",
        StirapAmplitudeResult,
        _centroid3_stats,
        VariableSpec(
            "counts",
            (
                _states(),
                VariableAxisSpec(
                    label="Stokes gain", unit="a.u.", field_name="stokes_gains"
                ),
                VariableAxisSpec(
                    label="Pump gain", unit="a.u.", field_name="pump_gains"
                ),
            ),
            VariableZSpec("stats.sums", label="Shot count", unit="None"),
        ),
    ),
    _numbered_counts(
        "twotone/stirap/delay",
        StirapDelayCfg,
        "3.0",
        StirapDelayResult,
        _centroid3_stats,
        VariableSpec(
            "data",
            (
                VariableAxisSpec(
                    label="State", unit="", values=(0, 1, 2), dtype=np.int64
                ),
                VariableAxisSpec(
                    label="Stokes lead",
                    unit="s",
                    field_name="stokes_leads",
                    scale=1e-6,
                ),
            ),
            VariableZSpec("stats.sums", label="Counts", unit=""),
        ),
    ),
    _numbered_counts(
        "twotone/stirap/detuning",
        StirapDetuningCfg,
        "3.0",
        StirapDetuningResult,
        _centroid3_stats,
        VariableSpec(
            "counts",
            (
                _states(),
                VariableAxisSpec(
                    label="Pump detuning", unit="Hz", field_name="x_values", scale=1e6
                ),
                VariableAxisSpec(
                    label="Stokes detuning", unit="Hz", field_name="y_values", scale=1e6
                ),
            ),
            VariableZSpec("stats.sums", label="Shot count", unit="None"),
        ),
    ),
)
