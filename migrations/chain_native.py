"""Native 3 readout-chain sums, on a sweep or along an automatic search."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import BaseResult

from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from migrations.run_values import RunValueSpec
from zcu_lab.v2.chain.amp_rabi.core import (
    ReadoutChainAmpRabiCfg,
    ReadoutChainAmpRabiResult,
)
from zcu_lab.v2.chain.len_rabi.core import (
    ReadoutChainLenRabiCfg,
    ReadoutChainLenRabiResult,
)
from zcu_lab.v2.chain.ro_optimize.auto.core import (
    ReadoutTuneAutoCfg,
    ReadoutTuneAutoResult,
)
from zcu_lab.v2.chain.t1.core import ReadoutChainT1Cfg, ReadoutChainT1Result
from zcu_lab.v2.chain.t2echo.core import ReadoutChainT2EchoCfg, ReadoutChainT2EchoResult
from zcu_lab.v2.chain.t2ramsey.core import (
    ReadoutChainT2RamseyCfg,
    ReadoutChainT2RamseyResult,
)
from zcu_lab.v2.chain.x180_t1.core import (
    ReadoutChainX180T1Cfg,
    ReadoutChainX180T1Result,
)
from zcu_lab.v2.twotone.ro_optimize._stats import ReadoutStats
from zcu_lab.v2.twotone.ro_optimize.auto.data import AutoOptCfg, AutoOptResult


def _chain[R: BaseResult, C: ConfigBase](
    tag: str,
    cfg_type: type[C],
    version: str,
    result_type: type[R],
    field: str,
    axis: VariableAxisSpec,
    *run_values: RunValueSpec,
) -> GroupedAxesSpec[R, C]:
    def restore(data: GroupedLoadData[C]) -> R:
        sums = data.variable("sums")
        counts = {name: data.variable(name) for name in ("block_counts", "pair_counts")}
        if any(not np.array_equal(sums.axes[1], c.axes[0]) for c in counts.values()):
            raise ValueError("Readout-chain sums and counts must share the sweep axis")
        arrays = {field: sums.axes[1], "sums": sums.z} | {
            name: count.z for name, count in counts.items()
        }
        return result_type(**arrays, **data.run_values.result_fields())

    return GroupedAxesSpec(
        variables=(
            VariableSpec(
                "sums",
                (
                    VariableAxisSpec("Statistic", "", values=tuple(range(49))),
                    axis,
                ),
                VariableZSpec("sums", label="Sums", unit=""),
            ),
            VariableSpec(
                "block_counts",
                (axis,),
                VariableZSpec(
                    "block_counts", label="Blocks", unit="count", dtype=np.int64
                ),
            ),
            VariableSpec(
                "pair_counts",
                (axis,),
                VariableZSpec(
                    "pair_counts", label="Adjacent pairs", unit="count", dtype=np.int64
                ),
            ),
        ),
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


CHAIN_SWEEPS = (
    _chain(
        "chain/amp_rabi",
        ReadoutChainAmpRabiCfg,
        "2.0",
        ReadoutChainAmpRabiResult,
        "amps",
        VariableAxisSpec(label="Gain", unit=""),
    ),
    _chain(
        "chain/len_rabi",
        ReadoutChainLenRabiCfg,
        "2.0",
        ReadoutChainLenRabiResult,
        "lengths",
        VariableAxisSpec(label="Length", unit="s", scale=1e-6),
    ),
    _chain(
        "chain/t1",
        ReadoutChainT1Cfg,
        "4.1",
        ReadoutChainT1Result,
        "delays",
        VariableAxisSpec(label="Delay", unit="s", scale=1e-6),
    ),
    _chain(
        "chain/t2echo",
        ReadoutChainT2EchoCfg,
        "2.0",
        ReadoutChainT2EchoResult,
        "times",
        VariableAxisSpec(label="Time", unit="s", scale=1e-6),
        _detune(),
    ),
    _chain(
        "chain/t2ramsey",
        ReadoutChainT2RamseyCfg,
        "2.0",
        ReadoutChainT2RamseyResult,
        "times",
        VariableAxisSpec(label="Time", unit="s", scale=1e-6),
        _detune(),
    ),
    _chain(
        "chain/x180_t1",
        ReadoutChainX180T1Cfg,
        "2.0",
        ReadoutChainX180T1Result,
        "times",
        VariableAxisSpec(label="Time", unit="s", scale=1e-6),
    ),
)


def _confirmed[C: ConfigBase](data: GroupedLoadData[C], name: str) -> float | None:
    saved = data.variables.get(DataVariable(f"confirm_{name}"))
    return None if saved is None else float(saved.z)


def _confirmed_sums[C: ConfigBase](
    data: GroupedLoadData[C], name: str
) -> NDArray[np.float64] | None:
    saved = data.variables.get(DataVariable(name))
    return None if saved is None else saved.z


def _search_variables(
    sums: str,
    statistic: tuple[VariableAxisSpec, ...],
    *,
    coarse: str,
    columns: str,
    rounds: str,
) -> tuple[VariableSpec, ...]:
    """Declare one search; the two experiments name sums and record axes differently.

    statistic holds the inner axes that the searched and confirmed sums share.
    coarse and columns name the record columns, and rounds the search rounds.
    """
    point = VariableAxisSpec.generated_arange(label="Search point", unit="")
    coordinates = (
        ("freq", "Hz", 1e6),
        ("gain", "a.u.", 1.0),
        ("length", "s", 1e-6),
    )
    return (
        *(
            VariableSpec(
                f"point_{name}",
                (point,),
                VariableZSpec(f"point_{name}", name, unit, scale=scale),
            )
            for name, unit, scale in coordinates
        ),
        *(
            VariableSpec(
                f"confirm_{name}",
                (),
                VariableZSpec(f"confirm_{name}", name, unit, scale=scale),
                required=False,
            )
            for name, unit, scale in coordinates
        ),
        VariableSpec(
            "iterations",
            (point,),
            VariableZSpec("iterations", "Iteration", "", dtype=np.int64),
        ),
        VariableSpec(sums, (*statistic, point), VariableZSpec(sums, "Sums", "")),
        VariableSpec(
            f"confirm_{sums}",
            statistic,
            VariableZSpec(f"confirm_{sums}", "Confirmation sums", ""),
            required=False,
        ),
        VariableSpec(
            "coarse",
            (VariableAxisSpec(coarse, "", values=tuple(range(6))),),
            VariableZSpec("coarse", "Coarse look record", ""),
        ),
        VariableSpec(
            "rounds",
            (
                VariableAxisSpec(columns, "", values=tuple(range(24))),
                VariableAxisSpec.generated_arange(label=rounds, unit=""),
            ),
            VariableZSpec("rounds", "Search round record", ""),
        ),
    )


def _restore_chain_search(
    data: GroupedLoadData[ReadoutTuneAutoCfg],
) -> ReadoutTuneAutoResult:
    confirmed = [_confirmed(data, name) for name in ("freq", "gain", "length")]
    present = [value for value in confirmed if value is not None]
    if present and len(present) != 3:
        raise ValueError("Confirmation requires all three endpoint coordinates")
    return ReadoutTuneAutoResult(
        points=np.column_stack(
            [data.variable(f"point_{name}").z for name in ("freq", "gain", "length")]
        ),
        iterations=data.variable("iterations").z,
        sums=data.variable("sums").z,
        confirm_point=np.array(present) if present else None,
        confirm_sums=_confirmed_sums(data, "confirm_sums"),
        coarse=data.variable("coarse").z,
        rounds=data.variable("rounds").z,
    )


def _restore_ge_search(data: GroupedLoadData[AutoOptCfg]) -> AutoOptResult:
    confirmed = _confirmed_sums(data, "confirm_ge_sums")
    return AutoOptResult(
        freqs=data.variable("point_freq").z,
        gains=data.variable("point_gain").z,
        lengths=data.variable("point_length").z,
        iterations=data.variable("iterations").z,
        stats=ReadoutStats(data.variable("ge_sums").z),
        coarse=data.variable("coarse").z,
        rounds=data.variable("rounds").z,
        confirm_freq=_confirmed(data, "freq"),
        confirm_gain=_confirmed(data, "gain"),
        confirm_length=_confirmed(data, "length"),
        confirm_stats=None if confirmed is None else ReadoutStats(confirmed),
    )


READOUT_SEARCHES = (
    GroupedAxesSpec(
        variables=_search_variables(
            "sums",
            (VariableAxisSpec("Statistic", "", values=tuple(range(56))),),
            coarse="Column",
            columns="Column",
            rounds="Round",
        ),
        result_type=ReadoutTuneAutoResult,
        cfg_type=ReadoutTuneAutoCfg,
        cfg_schema_version="3.0",
        tag="readout_tune_auto",
        result_builder=_restore_chain_search,
        result_validator=ReadoutTuneAutoResult.validate,
    ),
    GroupedAxesSpec(
        variables=_search_variables(
            "ge_sums",
            (
                VariableAxisSpec("Cubic IQ sum index", "", values=tuple(range(10))),
                VariableAxisSpec("Preparation (0 = g, 1 = e)", "", values=(0, 1)),
            ),
            coarse="Coarse look record column",
            columns="Search round record column",
            rounds="Completed iteration",
        ),
        result_type=AutoOptResult,
        cfg_type=AutoOptCfg,
        cfg_schema_version="4.0",
        tag="twotone/ge/ro_optimize/auto",
        result_builder=_restore_ge_search,
        result_validator=AutoOptResult.validate,
    ),
)
