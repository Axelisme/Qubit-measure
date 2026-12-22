"""Shared experiment time: monotonic seconds plus a nonnegative balance."""

import math
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from threading import Lock


def _validate_duration(seconds: float) -> None:
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("duration must be finite and nonnegative")


class ClockInterval:
    """One operation's timing and cancellation, borrowed inside clock.interval()."""

    def __init__(self, monotonic: Callable[[], float]) -> None:
        """Start measuring with the owning clock's monotonic seconds source."""
        self._monotonic = monotonic
        self._started_s = monotonic()
        self._cancelled = False
        self._elapsed_s: float | None = None

    def cancel(self) -> None:
        """Discard settlement on normal exit without interrupting the caller."""
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        """Whether the operation explicitly declined settlement."""
        return self._cancelled

    def elapsed_s(self) -> float:
        """Return elapsed base seconds for pacing, independent of clock balance."""
        if self._elapsed_s is not None:
            return self._elapsed_s
        return self._monotonic() - self._started_s

    def finish_timing(self) -> None:
        """End the measured work now; later validation can still cancel settlement."""
        self._elapsed_s = self.elapsed_s()


class ExperimentClock:
    """Track physical seconds without changing the underlying elapsed-time source."""

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        """Start at zero balance. Supply a nondecreasing finite seconds source."""
        self._monotonic = monotonic
        self._balance_s = 0.0
        self._lock = Lock()

    @contextmanager
    def _idle(self) -> Generator[None]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Experiment clock is busy")
        try:
            yield
        finally:
            self._lock.release()

    def now(self) -> float:
        """Read monotonic seconds plus settled balance. Raise RuntimeError if busy."""
        with self._idle():
            return self._monotonic() + self._balance_s

    def advance(self, seconds: float) -> None:
        """Add finite nonnegative seconds, else ValueError. Raise RuntimeError if busy."""
        _validate_duration(seconds)
        with self._idle():
            self._balance_s += seconds

    @contextmanager
    def interval(self, physical_s: float) -> Generator[ClockInterval]:
        """Settle physical seconds minus elapsed seconds, never spending below zero.

        Raise ValueError for negative or nonfinite durations and RuntimeError if
        busy. Reads, advances and other intervals fail until exit. Exceptions
        and explicit cancellation leave the balance unchanged.
        """
        _validate_duration(physical_s)
        with self._idle():
            operation = ClockInterval(self._monotonic)
            yield operation
            if not operation.cancelled:
                delta = physical_s - operation.elapsed_s()
                self._balance_s = max(0.0, self._balance_s + delta)
