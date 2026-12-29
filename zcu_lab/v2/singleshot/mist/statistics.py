"""Shared g/e/Other outcome contract for the four single-shot MIST scans."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.program.v2.read_axes import Classify, ProductSums

MIST_LABELS = ("g", "e", "other")


class MISTStats(ProductSums):
    """Counts of the final circle readout in g/e/Other order, summed over rounds."""

    state = Classify("readout")

    def __init__(
        self, data: NDArray[np.float64], *, classes: Sequence[ReadoutClasses] = ()
    ) -> None:
        super().__init__(data, classes=classes)
        if self.state.labels != MIST_LABELS:
            raise ValueError("MIST requires [g,e,other] populations in that order")
