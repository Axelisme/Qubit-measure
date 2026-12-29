"""Historical multi-variable scans with their measured coordinate grids."""

import numpy as np

from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_lab.v2.jpa.auto_optimize.core import JPAOptCfg, JPAOptimizeResult
from zcu_lab.v2.twotone.ro_optimize.power.core import PowerCfg, PowerResult, PowerStats
from zcu_lab.v2.twotone.time_domain.cpmg.core import CPMG_Cfg, CPMG_Result


def _jpa_column(name: str, signal: VariableZSpec) -> VariableSpec:
    return VariableSpec(
        name,
        (VariableAxisSpec.generated_arange(label="Iteration", unit="a.u."),),
        signal,
    )


def _restore_jpa(data: GroupedLoadData[JPAOptCfg]) -> JPAOptimizeResult:
    scores = data.variable("snr")
    result = JPAOptimizeResult(
        iterations=scores.axes[0],
        fluxes=data.variable("jpa_flux").z,
        freqs=data.variable("jpa_freq").z,
        powers=data.variable("jpa_power").z,
        phases=data.variable("jpa_phase").z,
        signals=scores.z,
    )
    if any(
        column.shape != result.iterations.shape
        for column in (result.fluxes, result.freqs, result.powers, result.phases)
    ):
        raise ValueError("JPA auto-optimize variables must share the iteration length")
    return result


JPA_AUTO = GroupedAxesSpec(
    variables=(
        # The flux controller did not promise physical amperes.
        _jpa_column("jpa_flux", VariableZSpec("fluxes", label="JPA Flux", unit="a.u.")),
        _jpa_column(
            "jpa_freq",
            VariableZSpec("freqs", label="JPA Frequency", unit="Hz", scale=1e6),
        ),
        _jpa_column(
            "jpa_power", VariableZSpec("powers", label="JPA Power", unit="dBm")
        ),
        _jpa_column(
            "jpa_phase",
            VariableZSpec("phases", label="JPA Phase", unit="index", dtype=np.int32),
        ),
        _jpa_column("snr", VariableZSpec("signals", label="SNR", unit="a.u.")),
    ),
    result_type=JPAOptimizeResult,
    cfg_type=JPAOptCfg,
    tag="jpa/auto_optimize",
    cfg_schema_version="3.0",
    result_builder=_restore_jpa,
)


def _cpmg_grid(name: str, signal: VariableZSpec) -> VariableSpec:
    return VariableSpec(
        name,
        (
            VariableAxisSpec.generated_arange(label="Time Index", unit="a.u."),
            VariableAxisSpec(
                label="Number of Pi", unit="a.u.", field_name="ns", dtype=np.int64
            ),
        ),
        signal,
    )


def _restore_cpmg(data: GroupedLoadData[CPMG_Cfg]) -> CPMG_Result:
    # Each variable has already been checked against its own two coordinates.
    lengths = data.variable("lengths")
    signals = data.variable("signals").z
    if signals.shape != lengths.z.shape:
        raise ValueError(
            "CPMG signals shape must match delays shape "
            f"(got signals={signals.shape}, delays={lengths.z.shape})"
        )
    return CPMG_Result(ns=lengths.axes[1], delays=lengths.z, signals=signals)


CPMG = GroupedAxesSpec(
    variables=(
        _cpmg_grid(
            "lengths", VariableZSpec("delays", label="Length", unit="s", scale=1e-6)
        ),
        _cpmg_grid(
            "signals",
            VariableZSpec("signals", label="Signal", unit="a.u.", dtype=np.complex128),
        ),
    ),
    result_type=CPMG_Result,
    cfg_type=CPMG_Cfg,
    cfg_schema_version="4.0",
    tag="twotone/ge/cpmg",
    result_builder=_restore_cpmg,
)


def _restore_power(data: GroupedLoadData[PowerCfg]) -> PowerResult:
    sums = data.variable("sums")
    return PowerResult(gains=sums.axes[3], stats=PowerStats(sums.z))


POWER_QND = GroupedAxesSpec(
    variables=(
        VariableSpec(
            variable="sums",
            axes=(
                VariableAxisSpec(label="R2 features", unit="", values=tuple(range(6))),
                VariableAxisSpec(label="R1 features", unit="", values=tuple(range(6))),
                VariableAxisSpec(label="Branch", unit="", values=tuple(range(8))),
                VariableAxisSpec(label="Gain", unit="a.u.", field_name="gains"),
            ),
            z=VariableZSpec(field_name="sums", label="Shot sums", unit=""),
        ),
    ),
    result_type=PowerResult,
    cfg_type=PowerCfg,
    cfg_schema_version="2.0",
    tag="twotone/ro_optimize/power_qnd",
    result_builder=_restore_power,
)
