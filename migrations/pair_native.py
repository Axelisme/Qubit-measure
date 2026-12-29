"""Offline import of terminal pair counts, with Qubit2 as the inner class axis."""

import numpy as np
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import (
    GroupedAxesSpec,
    GroupedLoadData,
    ReadoutClassesSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)

from migrations.experiment_declaration import (
    MigrationExperiment,
    declare_migration_experiment,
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


def _pair[R, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    label: str,
    *scan_axes: VariableAxisSpec,
) -> MigrationExperiment:
    def restore(data: GroupedLoadData[C]) -> R:
        counts = data.variable("sums")
        fields: dict[str, object] = {
            axis.field_name: values
            for axis, values in zip(scan_axes, counts.axes[2:], strict=True)
            if axis.field_name is not None
        }
        fields["stats"] = PairStats(
            counts.z, classes=data.run_values.readout_classes("stats.classes")
        )
        return result_type(**fields)

    sums = VariableSpec(
        "sums",
        (
            VariableAxisSpec.generated_arange(label="terminal_qubit2", unit=""),
            VariableAxisSpec.generated_arange(label="terminal_qubit1", unit=""),
            *scan_axes,
        ),
        VariableZSpec("stats.sums", label=label, unit=""),
    )
    return declare_migration_experiment(
        GroupedAxesSpec(
            variables=(sums,),
            result_type=result_type,
            cfg_type=cfg_type,
            cfg_schema_version=version,
            tag=tag,
            result_builder=restore,
            run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
        )
    )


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
