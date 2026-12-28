"""Shared g/e/Other outcome contract for the four single-shot MIST scans."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.experiment import VariableAxisSpec
from zcu_tools.program.v2.read_axes import Classify, ProductSums

MIST_LABELS = ("g", "e", "other")
_POPULATION_INDICES = (0, 1, 2)
# Native v3 and Labber use numeric indices, not the labels stored in Native v4.
POPULATION_AXIS = VariableAxisSpec(
    label="Population", unit="None", values=_POPULATION_INDICES, dtype=np.int64
)


class MISTStats(ProductSums):
    """Counts of the final circle readout in g/e/Other order, summed over rounds."""

    state = Classify("readout")

    def __init__(
        self, data: NDArray[np.float64], *, classes: Sequence[ReadoutClasses] = ()
    ) -> None:
        super().__init__(data, classes=classes)
        if self.state.labels != MIST_LABELS:
            raise ValueError("MIST requires [g,e,other] populations in that order")

    @classmethod
    def from_legacy(
        cls, indices: NDArray[np.int64], counts: NDArray[np.float64]
    ) -> MISTStats:
        """Decode the Native v3 numeric outcome axis; v3 calibration stays in cfg."""
        if not np.array_equal(indices, _POPULATION_INDICES):
            raise ValueError("Native v3 MIST requires [g,e,other] indices [0,1,2]")
        return cls(counts, classes=(ReadoutClasses(MIST_LABELS, None),))
