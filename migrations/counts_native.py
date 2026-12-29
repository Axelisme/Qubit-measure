"""Offline count grids and their recorded or protocol-defined class identities."""

import numpy as np
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import BaseResult
from zcu_tools.program.v2.read_axes import ProductSums

from migrations.experiment_declaration import (
    MigrationExperiment,
    declare_migration_experiment,
)
from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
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
from zcu_lab.v2.two_qubit._readout import PairStats
from zcu_lab.v2.two_qubit.chevron.core import ChevronCfg, ChevronResult
from zcu_lab.v2.two_qubit.conditional_phase.core import (
    ConditionalPhaseCfg,
    ConditionalPhaseResult,
)
from zcu_lab.v2.two_qubit.conditional_spectroscopy.core import (
    SpectroscopyCfg,
    SpectroscopyResult,
)
from zcu_lab.v2.two_qubit.constructive_phase.core import (
    ConstructivePhaseCfg,
    ConstructivePhaseResult,
)
from zcu_lab.v2.two_qubit.cz_amplitude.core import CZAmplitudeCfg, CZAmplitudeResult
from zcu_lab.v2.two_qubit.idle_zz.core import IdleZZCfg, IdleZZResult
from zcu_lab.v2.two_qubit.local_z.core import LocalZCfg, LocalZResult
from zcu_lab.v2.two_qubit.rb.core import RBCfg, RBResult


def _counts[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    stats_type: type[ProductSums],
    variable: VariableSpec,
) -> MigrationExperiment:
    def restore(data: GroupedLoadData[C]) -> R:
        counts = data.variable(variable.data_variable)
        if stats_type is MISTStats:
            # MIST recorded only the three numeric indices; calibration stayed in cfg.
            if not np.array_equal(counts.axes[0], (0, 1, 2)):
                raise ValueError("Native v3 MIST requires [g,e,other] indices [0,1,2]")
            classes = (ReadoutClasses(("g", "e", "other"), None),)
        else:
            if stats_type in (T1Stats, T1WithToneStats) and not np.array_equal(
                counts.axes[1], (0, 1)
            ):
                raise ValueError(
                    "Native v3 Class counts require preparation indices [0, 1]"
                )
            classes = data.run_values.readout_classes("stats.classes")
        fields: dict[str, np.ndarray | ProductSums] = {
            axis.field_name: values
            for axis, values in zip(variable.axes, counts.axes, strict=True)
            if axis.field_name is not None
        }
        fields["stats"] = stats_type(counts.z, classes=classes)
        return result_type(**fields)

    return declare_migration_experiment(
        GroupedAxesSpec(
            variables=(variable,),
            result_type=result_type,
            cfg_type=cfg_type,
            cfg_schema_version=version,
            tag=tag,
            result_builder=restore,
            result_validator=result_type.validate,
            run_values=()
            if stats_type is MISTStats
            else (ReadoutClassesSpec(field_name="stats.classes"),),
        )
    )


def _pair[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    label: str,
    *scan_axes: VariableAxisSpec,
) -> MigrationExperiment:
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


def _population(
    label: str, unit: str, *axes: VariableAxisSpec, mist: bool = False
) -> VariableSpec:
    population = (
        VariableAxisSpec(
            label="Population", unit="None", values=(0, 1, 2), dtype=np.int64
        )
        if mist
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
) -> MigrationExperiment:
    return _counts(
        tag,
        cfg_type,
        "4.0",
        result_type,
        MISTStats,
        _population("Counts", "shots", *axes, mist=True),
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
