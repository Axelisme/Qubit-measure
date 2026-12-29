"""The terminal centroid3 readout shared by Raman and STIRAP scans."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.experiment import BaseResult
from zcu_tools.program.v2 import TimelineProgramV2
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg, centroid3_classifier
from zcu_tools.program.v2.read_axes import (
    Classify,
    ProductSumReducer,
    ProductSums,
    product_sums,
)

STATE_LABELS = ("g", "e", "f")
CLASS_COUNTS = "Class counts"


class Centroid3Counts(ProductSums):
    """Count one terminal read in centroid3 g/e/f order, without correction."""

    state = Classify("readout")

    def __init__(
        self, data: NDArray[np.float64], *, classes: Sequence[ReadoutClasses]
    ) -> None:
        super().__init__(data, classes=classes)
        if self.state.labels != STATE_LABELS:
            raise ValueError("Expected centroid3 count columns ordered g, e, f")

    def correction_matrix(self, readout: PulseReadoutCfg) -> NDArray[np.float64] | None:
        """Require the saved ADC's centroid3 type; absent classifier is uncorrected.

        Use only the calibration captured with the acquired counts.
        """
        if readout.classifier is None:
            return None
        centroid3_classifier(readout, ro_ch=readout.ro_ch)
        return self.classes[0].confusion

    @classmethod
    def reducer(
        cls, program: TimelineProgramV2, classes: ReadoutClasses
    ) -> ProductSumReducer:
        """Compile counts; reject any drift from the run's readout calibration."""
        reducer = product_sums(program, cls.axes)
        if reducer.classes != (classes,):
            raise ValueError(
                "Compiled centroid3 classes differ from the run calibration"
            )
        return reducer


class Centroid3Result(BaseResult):
    """Common count view for the four centroid3 scans."""

    stats: Centroid3Counts

    @property
    def counts(self) -> NDArray[np.float64]:
        """Return the acquired g/e/f counts in scan order, without correction."""
        return self.stats.sums


def centroid3_run_classes(readout: PulseReadoutCfg) -> ReadoutClasses:
    """Capture the selected ADC's centroid3 calibration or reject it before Run."""
    classes = ReadoutClasses.from_classifier(
        centroid3_classifier(readout, ro_ch=readout.ro_ch)
    )
    if classes.labels != STATE_LABELS:
        raise ValueError("Expected centroid3 count columns ordered g, e, f")
    return classes
