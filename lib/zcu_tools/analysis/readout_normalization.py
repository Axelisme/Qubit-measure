"""Fix the IQ reference before accumulating repeated-read statistics."""

from math import sqrt

import numpy as np
from numpy.typing import NDArray


class ReadoutNormalizer:
    """Normalize repeated-read IQ in one measurement without rotating it.

    Construct a fresh instance for each measurement. On the first call, use
    the first ``reference_reps`` repetitions of the first point (or all its
    repetitions if fewer) to estimate the mean IQ and the scalar RMS distance
    to that mean. A repetition is one 16-read cycle for T1 or one five-read
    block for tuning. Raise ValueError if the repetition limit is less than
    one or the estimated scale is zero or nonfinite.
    """

    def __init__(self, *, reference_reps: int) -> None:
        if reference_reps < 1:
            raise ValueError(
                "Readout normalization needs at least one reference repetition"
            )
        self._reference_reps = reference_reps
        self._reference: tuple[NDArray[np.float64], float] | None = None

    def __call__(self, reads: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return (reads − mean IQ) / RMS distance, without modifying reads.

        Pass float64 (points, repetitions, reads per repetition, 2), in IQ
        order. A malformed or empty array raises ValueError. The first call
        estimates the reference from the leading repetitions of the first point
        and raises ValueError for a zero or nonfinite scale. Later calls reuse
        the same reference for every read, even if the point count changes.
        """
        if reads.ndim != 4 or reads.shape[-1] != 2 or reads.size == 0:
            raise ValueError("Expected nonempty reads (points, repetitions, reads, 2)")
        if self._reference is None:
            reference = reads[0, : self._reference_reps].reshape(-1, 2)
            # Report overflow or invalid arithmetic through the scale check below.
            with np.errstate(over="ignore", invalid="ignore"):
                # Center relative to one shot so equal reads give exactly zero scale.
                first = reference[0]
                center = first + (reference - first).mean(axis=0)
                centered = (reference - center) / sqrt(len(reference))
                scale = float(np.hypot.reduce(centered.ravel()))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(
                    "Readout normalization scale must be finite and positive"
                )
            self._reference = center, scale

        center, scale = self._reference
        return (reads - center) / scale
