"""What one classified readout can tell apart, kept next to its counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from zcu_tools.cfg_model import ReadoutClassifier


@dataclass(frozen=True, eq=False)
class ReadoutClasses:
    """The classes of one readout and how often its calibration misreads them.

    labels names each count column in order, for example ("g", "e", "other").
    confusion is the calibration's fraction of each true class (rows) read as
    each class (columns), in the same order, or None when the calibration has
    none. It is a record of the calibration used to sort the shots; holding it
    does not correct anything. Empty or repeated labels, or a table of another
    shape, raise ValueError. Equality compares labels and table values.
    """

    labels: tuple[str, ...]
    confusion: NDArray[np.float64] | None

    def __post_init__(self) -> None:
        size = len(self.labels)
        if not size or len(set(self.labels)) != size:
            raise ValueError(f"class labels must be distinct, got {self.labels}")
        if self.confusion is not None and self.confusion.shape != (size, size):
            raise ValueError(
                f"confusion for {', '.join(self.labels)} must have shape "
                f"{(size, size)}, got {self.confusion.shape}"
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReadoutClasses) or self.labels != other.labels:
            return False
        if self.confusion is None or other.confusion is None:
            return self.confusion is other.confusion
        return np.array_equal(self.confusion, other.confusion)

    @classmethod
    def from_classifier(cls, classifier: ReadoutClassifier) -> ReadoutClasses:
        """Copy the labels and optional table from a readout calibration."""
        matrix = classifier.confusion_matrix
        return cls(
            classifier.labels,
            None if matrix is None else np.array(matrix, dtype=np.float64),
        )
