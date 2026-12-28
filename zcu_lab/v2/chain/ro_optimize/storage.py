"""Named Native arrays for the five-read repeatability model."""

from collections.abc import Mapping
from typing import Self

import numpy as np
from zcu_tools.analysis.readout_tuning import FIVE_READ_STATISTICS
from zcu_tools.datafile import DataArray, validate_data_arrays
from zcu_tools.experiment import BaseResult
from zcu_tools.experiment.data_meta import read_array


class FiveReadResult(BaseResult):
    """Base for Results whose five-read arrays share a trailing Statistic axis.

    Subclasses declare their own sweep or search dimensions. Save attaches
    the ordered 56 labels to that axis; Load requires those exact labels.
    The separate label dataset leaves the Labber step axis numeric.
    """

    def save(self) -> dict[str, DataArray]:
        """Save declared arrays and their shared five-read statistic labels."""
        data = super().save()
        data["Statistic labels"] = DataArray(FIVE_READ_STATISTICS, dims=("Statistic",))
        validate_data_arrays(data)
        return data

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Restore the Result or reject missing or mismatched statistic labels."""
        labels = read_array(
            data,
            "Statistic labels",
            dims=("Statistic",),
            unit="",
            dtype=np.dtype(np.str_),
        )
        if not np.array_equal(labels, FIVE_READ_STATISTICS):
            raise ValueError(
                "Statistic labels must match the five-read statistic order"
            )
        return super().load(data, **custom_fields)
