"""Native 3 traces with a mean channel and optional same-shot IQ totals."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import DataVariable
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
from migrations.run_values import RunValueSpec
from zcu_lab.v2.mist.power_dep.single_trace import core as mist_gain_core
from zcu_lab.v2.mist.power_dep.single_trace.core import PowerDepStats
from zcu_lab.v2.support.iq_mean import average_without_sums
from zcu_lab.v2.twotone._control_stats import ControlReadoutStats
from zcu_lab.v2.twotone.allxy import core as allxy_core
from zcu_lab.v2.twotone.rabi.len_rabi import core as len_rabi_core
from zcu_lab.v2.twotone.reset._iq import ResetStats
from zcu_lab.v2.twotone.reset.bath.length import core as bath_length_core
from zcu_lab.v2.twotone.reset.bath.phase import core as bath_phase_core
from zcu_lab.v2.twotone.reset.dual_tone.length import core as dual_tone_length_core
from zcu_lab.v2.twotone.reset.flux.gain import core as flux_gain_core
from zcu_lab.v2.twotone.reset.flux.length import core as flux_length_core
from zcu_lab.v2.twotone.reset.rabi_check import core as rabi_check_core
from zcu_lab.v2.twotone.reset.single_tone.length import core as single_tone_length_core
from zcu_lab.v2.twotone.time_domain.t1 import core as t1_core
from zcu_lab.v2.twotone.time_domain.t2echo import core as echo_core
from zcu_lab.v2.twotone.time_domain.t2ramsey import core as ramsey_core
from zcu_lab.v2.twotone.time_domain.trace import LifetimeStats
from zcu_lab.v2.twotone.zigzag import core as zigzag_core


def moments_variable(axes: tuple[VariableAxisSpec, ...]) -> VariableSpec:
    """Declare the optional six columns inside the mean's inner-first axes."""
    return VariableSpec(
        "iq_moments",
        (VariableAxisSpec(label="Moment", unit="", values=tuple(range(6))), *axes),
        VariableZSpec("stats.sums", label="IQ moments", unit=""),
        required=False,
    )


def restore_iq[S: ProductSums](
    mean: LoadedVariableData,
    moments: LoadedVariableData | None,
    stats_type: type[S],
) -> tuple[NDArray[np.complex128] | None, S | None]:
    """Keep averages only at points without sums. A zero count is a measured row.

    Supply the decoded mean and optional moment variables in memory units.
    Return the residual mean and typed sums, rejecting mismatched grids or
    columns with ValueError. Neither input is modified.
    """
    if moments is None:
        return mean.z, None
    columns, *grid = moments.axes
    if not np.array_equal(columns, np.arange(6)) or any(
        not np.array_equal(a, b) for a, b in zip(grid, mean.axes, strict=True)
    ):
        raise ValueError("/vars/iq_moments: expected columns 0–5 on the mean IQ grid")
    return average_without_sums(moments.z, mean.z), stats_type(moments.z)


def _signal(*axes: VariableAxisSpec, mean_field: str = "average") -> VariableSpec:
    return VariableSpec(
        "data",
        axes,
        VariableZSpec(mean_field, label="Signal", unit="a.u.", dtype=np.complex128),
    )


def _trace[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    result_type: type[R],
    stats_type: type[ProductSums],
    signal: VariableSpec,
    *run_values: RunValueSpec,
    version: str = "3.0",
) -> GroupedAxesSpec[R, C]:
    def restore(data: GroupedLoadData[C]) -> R:
        mean = data.variable("data")
        average, stats = restore_iq(
            mean, data.variables.get(DataVariable("iq_moments")), stats_type
        )
        fields: dict[str, np.ndarray | ProductSums | None] = {
            axis.field_name: values
            for axis, values in zip(signal.axes, mean.axes, strict=True)
            if axis.field_name is not None
        }
        fields[signal.z.field_name] = average
        fields["stats"] = stats
        return result_type(**fields, **data.run_values.result_fields())

    return GroupedAxesSpec(
        variables=(signal, moments_variable(signal.axes)),
        result_type=result_type,
        cfg_type=cfg_type,
        cfg_schema_version=version,
        tag=tag,
        result_builder=restore,
        result_validator=result_type.validate,
        run_values=run_values,
    )


def _detune() -> RunValueSpec:
    return RunValueSpec(
        field_name="true_activate_detune",
        wire_name="true_activate_detune",
        unit="Hz",
        scale=1e6,
        allow_unknown=True,
    )


def _flux_switches() -> tuple[VariableAxisSpec, VariableAxisSpec]:
    return (
        VariableAxisSpec(
            values=(0, 1),
            label="After reset pi (0=off, 1=on)",
            unit="None",
            dtype=np.int64,
        ),
        VariableAxisSpec(
            values=(0, 1),
            label="Before reset pi (0=off, 1=on)",
            unit="None",
            dtype=np.int64,
        ),
    )


MIST_GAIN = _trace(
    "mist/gain",
    mist_gain_core.PowerDepCfg,
    mist_gain_core.PowerDepResult,
    PowerDepStats,
    _signal(
        VariableAxisSpec(field_name="gains", label="Drive Power", unit="a.u."),
        mean_field="mean_iq",
    ),
)
ALLXY = _trace(
    "twotone/ge/allxy",
    allxy_core.AllXYCfg,
    allxy_core.AllXY_Result,
    ControlReadoutStats,
    _signal(
        VariableAxisSpec.generated_arange(label="Gate Pair Index", unit=""),
    ),
)
LEN_RABI = _trace(
    "twotone/ge/rabi_length",
    len_rabi_core.LenRabiCfg,
    len_rabi_core.LenRabiResult,
    ControlReadoutStats,
    _signal(
        VariableAxisSpec(label="Length", unit="s", field_name="lengths", scale=1e-6),
    ),
)
ZIGZAG = _trace(
    "twotone/ge/zigzag",
    zigzag_core.ZigZagCfg,
    zigzag_core.ZigZagResult,
    ControlReadoutStats,
    _signal(
        VariableAxisSpec(
            label="Times", unit="a.u.", field_name="times", dtype=np.int64
        ),
    ),
)
T1 = _trace(
    "twotone/ge/t1",
    t1_core.T1Cfg,
    t1_core.T1Result,
    LifetimeStats,
    _signal(
        VariableAxisSpec(label="Time", unit="s", field_name="times", scale=1e-6),
    ),
    version="4.0",
)
ECHO = _trace(
    "twotone/ge/t2echo",
    echo_core.T2EchoCfg,
    echo_core.T2EchoResult,
    LifetimeStats,
    _signal(
        VariableAxisSpec(label="Time", unit="s", field_name="times", scale=1e-6),
    ),
    _detune(),
    version="4.0",
)
RAMSEY = _trace(
    "twotone/ge/t2ramsey",
    ramsey_core.T2RamseyCfg,
    ramsey_core.T2RamseyResult,
    LifetimeStats,
    _signal(
        VariableAxisSpec(label="Time", unit="s", field_name="times", scale=1e-6),
    ),
    _detune(),
    version="4.0",
)
BATH_LENGTH = _trace(
    "twotone/reset/bath/length",
    bath_length_core.LengthCfg,
    bath_length_core.LengthResult,
    ResetStats,
    _signal(
        VariableAxisSpec(
            label="Pi2 Phase", unit="deg", values=(0.0, 90.0, 180.0, 270.0)
        ),
        VariableAxisSpec(label="Length", unit="s", field_name="lengths", scale=1e-6),
    ),
)
BATH_PHASE = _trace(
    "twotone/reset/bath/phase",
    bath_phase_core.PhaseCfg,
    bath_phase_core.PhaseResult,
    ResetStats,
    _signal(
        VariableAxisSpec(label="Phase", unit="deg", field_name="phases"),
    ),
)
DUAL_TONE_LENGTH = _trace(
    "twotone/reset/dual_tone/length",
    dual_tone_length_core.LengthCfg,
    dual_tone_length_core.LengthResult,
    ResetStats,
    _signal(
        VariableAxisSpec(label="Length", unit="s", field_name="lengths", scale=1e-6),
    ),
)
# The two flux scans have direct offline readers, not storage-import identities.
FLUX_GAIN = _trace(
    "twotone/reset/flux/gain",
    flux_gain_core.GainCfg,
    flux_gain_core.GainResult,
    ResetStats,
    _signal(
        VariableAxisSpec(label="Flux reset gain", unit="a.u.", field_name="gains"),
        *_flux_switches(),
    ),
)
FLUX_LENGTH = _trace(
    "twotone/reset/flux/length",
    flux_length_core.LengthCfg,
    flux_length_core.LengthResult,
    ResetStats,
    _signal(
        VariableAxisSpec(
            label="Flux reset length", unit="s", field_name="lengths", scale=1e-6
        ),
        *_flux_switches(),
    ),
)


def _restore_rabi_check(
    data: GroupedLoadData[rabi_check_core.RabiCheckCfg],
) -> rabi_check_core.RabiCheckResult:
    mean = data.variable("data")
    average, stats = restore_iq(
        mean, data.variables.get(DataVariable("iq_moments")), ResetStats
    )
    gains = mean.axes[0]
    # Older runs measured [without reset, with reset] and had no third branch.
    if stats is None and mean.z.shape == (2, len(gains)):
        average = np.full((3, len(gains)), np.nan + 1j * np.nan)
        average[:2] = mean.z
    return rabi_check_core.RabiCheckResult(gains, stats=stats, average=average)


RESET_RABI_SIGNAL = _signal(
    VariableAxisSpec(label="Amplitude", unit="a.u.", field_name="gains"),
    VariableAxisSpec.generated_arange(label="Reset", unit="None"),
)
RABI_CHECK = GroupedAxesSpec(
    variables=(RESET_RABI_SIGNAL, moments_variable(RESET_RABI_SIGNAL.axes)),
    result_type=rabi_check_core.RabiCheckResult,
    cfg_type=rabi_check_core.RabiCheckCfg,
    cfg_schema_version="3.0",
    tag="twotone/reset/rabi_check",
    result_builder=_restore_rabi_check,
    result_validator=rabi_check_core.RabiCheckResult.validate,
)
SINGLE_TONE_LENGTH = _trace(
    "twotone/reset/single_tone/length",
    single_tone_length_core.LengthCfg,
    single_tone_length_core.LengthResult,
    ResetStats,
    _signal(
        VariableAxisSpec(label="Length", unit="s", field_name="lengths", scale=1e-6),
    ),
)
