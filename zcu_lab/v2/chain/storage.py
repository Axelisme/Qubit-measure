"""Native persistence for readout-chain statistics."""

from collections.abc import Mapping
from typing import ClassVar, Self

import numpy as np
from zcu_tools.datafile import DataArray, validate_data_arrays
from zcu_tools.experiment import BaseResult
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


class ReadoutChainResult(BaseResult):
    """Store the ordered column names shared by a family's readout-chain sums.

    Subclasses supply statistic_labels in the order of the Statistic axis.
    A separate label array keeps the Labber step axis numeric.
    """

    statistic_labels: ClassVar[tuple[str, ...]]

    def save(self) -> dict[str, DataArray]:
        """Save the declared arrays and identify every column of the sums."""
        data = super().save()
        data["Statistic labels"] = DataArray(self.statistic_labels, dims=("Statistic",))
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
        if not np.array_equal(labels, cls.statistic_labels):
            raise ValueError(
                f"Statistic labels must match the sum order for {cls.__name__}"
            )
        return super().load(data, **custom_fields)


class ChainTimeResult(ReadoutChainResult):
    """The 49 readout-chain sums shared by Rabi and time-domain experiments."""

    # Column order is the ReadoutChainSums contract: a/b are reads in one block,
    # m is their mean, and n is the mean of the next block in the same round.
    statistic_labels = (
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
