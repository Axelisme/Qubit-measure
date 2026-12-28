"""Native persistence for readout-chain time-domain sums and term counts."""

from collections.abc import Mapping
from typing import Self

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.readout_chain.stats import (
    READOUT_CHAIN_STATISTICS,
    ReadoutChainSums,
)
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import DataArray, validate_data_arrays
from zcu_tools.experiment import (
    BaseResult,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.data_meta import read_array


def _product_labels(left: str, right: str) -> tuple[str, ...]:
    return (
        f"Re({left}*conj({right}))",
        f"Im({left}*conj({right}))",
        f"Re({left}*{right})",
        f"Im({left}*{right})",
    )


def _transfer_labels(left: str, right: str) -> tuple[str, ...]:
    return (
        *_product_labels(left, right),
        *_product_labels(left, f"{right}^2"),
        *_product_labels(f"{left}^2", right),
        *_product_labels(f"{left}^2", f"{right}^2"),
    )


# Column order is the ReadoutChainSums contract: a/b are reads in one block,
# m is their mean, and n is the mean of the next block in the same round.
_STATISTIC_LABELS = (
    "Re(m^3)",
    "Im(m^3)",
    "Re(m^4)",
    "Im(m^4)",
    *_transfer_labels("m", "n"),
    *_transfer_labels("a", "b"),
    "Re(a)",
    "Im(a)",
    "Re(a^2)",
    "Im(a^2)",
    "Re(b)",
    "Im(b)",
    "Re(b^2)",
    "Im(b^2)",
    "abs(a-b)^2",
    *_product_labels("m", "n^3"),
)


class ChainTimeResult(BaseResult):
    """Base for six Results with the same ordered 49 readout-chain sums.

    Subclasses declare their own actual scan axis and aligned sums and counts.
    The separate label array names the statistics without changing the numeric
    Labber step axis. It is not a second copy of the measurements.
    """

    def save(self) -> dict[str, DataArray]:
        """Save the declared arrays and identify every column of the sums."""
        data = super().save()
        data["Statistic labels"] = DataArray(_STATISTIC_LABELS, dims=("Statistic",))
        validate_data_arrays(data)
        return data

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Restore declared fields or reject missing or reordered statistic labels."""
        labels = read_array(
            data,
            "Statistic labels",
            dims=("Statistic",),
            unit="",
            dtype=np.dtype(np.str_),
        )
        if not np.array_equal(labels, _STATISTIC_LABELS):
            raise ValueError("Statistic labels must match the readout-chain sum order")
        return super().load(data, **custom_fields)


def chain_stat_variables(axis: VariableAxisSpec) -> tuple[VariableSpec, ...]:
    """Declare the historical Native major-3 layout on one sweep axis.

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
