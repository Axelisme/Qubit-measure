"""Exact source timing for phase-bearing drive boundaries."""

from dataclasses import dataclass
from fractions import Fraction
from typing import overload

import numpy as np
from numpy.typing import NDArray

from ..boundary import TimeBase
from ._validation import owned


@dataclass(frozen=True)
class DriveTiming:
    """Retain exact event coordinates from a source with integer ticks.

    time_base: the source clock that defines the duration of each tick.
    start_ticks, duration_ticks: aligned nonnegative int64 vectors with
        one entry per DriveTrack point, including inactive points.
    sample_period_ticks: one positive integer sample period per sampled
        envelope, with None for envelopes without an exact sample period.
        An empty tuple means no sample periods are known.

    Arrays are detached and read-only. Invalid shape, negative time, or a
    nonpositive sample period raises ValueError; non-int64 vectors raise
    TypeError. TimeBase range violations raise OverflowError.
    """

    time_base: TimeBase
    start_ticks: NDArray[np.int64]
    duration_ticks: NDArray[np.int64]
    sample_period_ticks: tuple[int | None, ...] = ()

    def __post_init__(self) -> None:
        if (
            self.start_ticks.ndim != 1
            or self.duration_ticks.shape != self.start_ticks.shape
        ):
            raise ValueError("exact drive timing requires aligned tick vectors")
        for name, values in (
            ("start_ticks", self.start_ticks),
            ("duration_ticks", self.duration_ticks),
        ):
            self.time_base.validate_ticks(values)
            if np.any(values < 0):
                raise ValueError("exact drive timing must be nonnegative")
            object.__setattr__(self, name, owned(values, np.int64, name))
        periods = tuple(self.sample_period_ticks)
        for period in periods:
            if period is not None:
                self.time_base.validate_ticks(period)
                if period <= 0:
                    raise ValueError("exact envelope sample period must be positive")
        object.__setattr__(self, "sample_period_ticks", periods)


@overload
def elapsed_from_reference_ns(time_ns: float, reference_ns: Fraction) -> float: ...


@overload
def elapsed_from_reference_ns(
    time_ns: NDArray[np.float64], reference_ns: Fraction
) -> NDArray[np.float64]: ...


def elapsed_from_reference_ns(
    time_ns: float | NDArray[np.float64], reference_ns: Fraction
) -> float | NDArray[np.float64]:
    """Subtract an exact oscillator reference from finite binary64 coordinates.

    Scalars return a float and arrays preserve their shape. A reference out
    of float64 range raises OverflowError. A zero reference returns time_ns
    unchanged; a nonzero reference also accounts for the conversion residual.
    """
    if not reference_ns:
        return time_ns
    nearest = float(reference_ns)
    return (time_ns - nearest) - float(reference_ns - Fraction(nearest))
