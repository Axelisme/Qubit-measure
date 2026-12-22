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
    """Measure base seconds for pacing or for settlement inside clock.interval()."""

    def __init__(self, monotonic: Callable[[], float]) -> None:
        """Start a timer. Only a timer yielded by ExperimentClock can settle time."""
        self._monotonic = monotonic
        self._started_s = monotonic()
        self._cancelled = False
        self._end_s: float | None = None

    @property
    def started_s(self) -> float:
        """Base-clock timestamp at entry, before any pacing."""
        return self._started_s

    def cancel(self) -> None:
        """Discard settlement on normal exit without interrupting the caller."""
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        """Whether the operation explicitly declined settlement."""
        return self._cancelled

    def elapsed_s(self) -> float:
        """Return elapsed base seconds for pacing, independent of clock balance."""
        end = self._monotonic() if self._end_s is None else self._end_s
        return end - self._started_s

    def finish_timing(self) -> float:
        """Fix and return the first end timestamp; validation may still cancel."""
        if self._end_s is None:
            self._end_s = self._monotonic()
        return self._end_s


class ExperimentClock:
    """Track physical seconds without changing the underlying elapsed-time source."""

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        """Start at zero balance. Supply a nondecreasing finite seconds source."""
        self._monotonic = monotonic
        self._base_s: float | None = None
        self._settled_s = 0.0
        self._lock = Lock()
        self._active = False

    def _at(self, base_s: float) -> float:
        if self._base_s is None:
            return base_s
        return self._settled_s + (base_s - self._base_s)

    @contextmanager
    def _idle(self) -> Generator[None]:
        with self._lock:
            if self._active:
                raise RuntimeError("Experiment clock is busy")
            yield

    def now(self) -> float:
        """Read monotonic seconds plus settled balance. Raise RuntimeError if busy."""
        with self._idle():
            return self._at(self._monotonic())

    def advance(self, seconds: float) -> None:
        """Add finite nonnegative seconds, else ValueError. Raise RuntimeError if busy."""
        _validate_duration(seconds)
        with self._idle():
            base = self._monotonic()
            self._settled_s = self._at(base) + seconds
            self._base_s = base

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
            start = self._at(operation.started_s)
            self._active = True
        try:
            yield operation
            if not operation.cancelled:
                end = operation.finish_timing()
                # Anchor the end directly: rounding a signed balance delta first
                # can make even a zero-duration interval move backwards by one ULP.
                self._settled_s = max(end, start + physical_s)
                self._base_s = end
        finally:
            with self._lock:
                self._active = False
