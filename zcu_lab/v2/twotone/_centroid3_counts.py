"""The terminal centroid3 readout shared by Raman and STIRAP scans."""

from collections.abc import Mapping, Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import DataArray, Variable
from zcu_tools.experiment import BaseResult
from zcu_tools.experiment.axes_spec import GroupedAxesSpec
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
_LEGACY_CALIBRATION = "calibration_in_legacy_cfg"


class Centroid3Counts(ProductSums):
    """Count one terminal read in centroid3 g/e/f order, without correction."""

    state = Classify("readout")
    calibration_in_legacy_cfg: bool
    """Whether a historical format kept the matrix only in the saved cfg."""

    def __init__(
        self, data: NDArray[np.float64], *, classes: Sequence[ReadoutClasses]
    ) -> None:
        super().__init__(data, classes=classes)
        if self.state.labels != STATE_LABELS:
            raise ValueError("Expected centroid3 count columns ordered g, e, f")
        self.calibration_in_legacy_cfg = False

    @classmethod
    def from_native_v3(cls, counts: NDArray[np.float64]) -> Self:
        """Restore the historical fixed g/e/f order, not an inferred third class.

        Major 3 carries the matrix only in the cfg envelope. Analysis still
        applies that saved matrix when the historical cfg is available.
        """
        stats = cls(counts, classes=(ReadoutClasses(STATE_LABELS, None),))
        stats.calibration_in_legacy_cfg = True
        return stats

    def correction_matrix(self, readout: PulseReadoutCfg) -> NDArray[np.float64] | None:
        """Require the saved ADC's centroid3 type; absent classifier is uncorrected.

        Use the matrix attached to the counts. Only counts from the historical
        format can use the cfg's matrix instead.
        """
        if readout.classifier is None:
            return None
        calibration = centroid3_classifier(readout, ro_ch=readout.ro_ch)
        if self.calibration_in_legacy_cfg:
            return np.asarray(calibration.confusion_matrix, dtype=np.float64)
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
    """Common count view and legacy calibration provenance for these scans."""

    stats: Centroid3Counts

    @property
    def counts(self) -> NDArray[np.float64]:
        """Return the acquired g/e/f counts in scan order, without correction."""
        return self.stats.sums

    def save(self) -> dict[str, DataArray]:
        """Keep cfg calibration provenance when explicitly saving a historical Run."""
        data = super().save()
        if self.stats.calibration_in_legacy_cfg:
            counts = data[CLASS_COUNTS]
            data[CLASS_COUNTS] = DataArray(
                counts.values,
                dims=counts.dims,
                unit=counts.unit,
                attrs={**counts.attrs, _LEGACY_CALIBRATION: True},
            )
        return data

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Restore the named counts and any explicit legacy calibration source."""
        result = super().load(data, **custom_fields)
        counts = data[CLASS_COUNTS]
        if _LEGACY_CALIBRATION in counts.attrs:
            if (
                counts.attrs[_LEGACY_CALIBRATION] is not True
                or result.stats.classes[0].confusion is not None
            ):
                raise ValueError("Invalid legacy cfg calibration provenance")
            result.stats.calibration_in_legacy_cfg = True
        return result


def centroid3_run_classes(readout: PulseReadoutCfg) -> ReadoutClasses:
    """Capture the selected ADC's centroid3 calibration or reject it before Run."""
    classes = ReadoutClasses.from_classifier(
        centroid3_classifier(readout, ro_ch=readout.ro_ch)
    )
    if classes.labels != STATE_LABELS:
        raise ValueError("Expected centroid3 count columns ordered g, e, f")
    return classes


def centroid3_labber_variables[R, C: ConfigBase](
    spec: GroupedAxesSpec[R, C], result: R
) -> dict[str, Variable]:
    """Export the existing numeric State axis and scan channels, not Native labels."""
    return {
        str(variable.data_variable): variable.variable_from_result(
            result, context=f"{spec.tag}: {variable.data_variable}"
        )
        for variable in spec.variables
    }
