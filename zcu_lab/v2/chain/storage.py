"""Native grouped storage for pulsed readout-chain sums and term counts."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.readout_chain_stats import (
    READOUT_CHAIN_STATISTICS,
    ReadoutChainSums,
)
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import (
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)


def chain_stat_variables(axis: VariableAxisSpec) -> tuple[VariableSpec, ...]:
    """Declare sums (points × 49) and int64 block/pair counts on one sweep axis.

    The caller owns the coordinate field, units and on-disk scale of axis.
    """
    return (
        VariableSpec(
            "sums",
            (
                VariableAxisSpec(
                    label="Statistic",
                    unit="",
                    values=tuple(range(READOUT_CHAIN_STATISTICS)),
                ),
                axis,
            ),
            VariableZSpec("sums", label="Sums", unit="", dtype=np.float64),
        ),
        VariableSpec(
            "block_counts",
            (axis,),
            VariableZSpec(
                "block_counts", label="Blocks", unit="count", dtype=np.int64, scale=1
            ),
        ),
        VariableSpec(
            "pair_counts",
            (axis,),
            VariableZSpec(
                "pair_counts",
                label="Adjacent pairs",
                unit="count",
                dtype=np.int64,
                scale=1,
            ),
        ),
    )


def load_chain_statistics[Cfg: ConfigBase](
    data: GroupedLoadData[Cfg],
) -> tuple[NDArray[np.float64], ReadoutChainSums]:
    """Return the sweep coordinates and arrays without copying them.

    Reject differing sweep coordinates across sums and the two count vectors.
    """
    sums = data.variable("sums")
    blocks = data.variable("block_counts")
    pairs = data.variable("pair_counts")
    axis = sums.axes[1]
    if not (
        np.array_equal(axis, blocks.axes[0]) and np.array_equal(axis, pairs.axes[0])
    ):
        raise ValueError("Readout-chain sums and counts must share the same sweep axis")
    return axis, ReadoutChainSums(sums.z, blocks.z, pairs.z)
