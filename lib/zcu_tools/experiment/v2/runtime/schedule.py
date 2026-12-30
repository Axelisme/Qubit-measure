from __future__ import annotations

import time
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Sized,
)
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any, Generic, cast

from typing_extensions import TypeVar

from zcu_tools.experiment.scope import Scope
from zcu_tools.experiment.stop_signal import StopSignal
from zcu_tools.experiment.v2.runtime.outcome import (
    RunStatus as RunStatus,
)
from zcu_tools.experiment.v2.runtime.outcome import (
    ScheduleOutcome as ScheduleOutcome,
)
from zcu_tools.experiment.v2.runtime.outcome import (
    exception_reason,
)
from zcu_tools.progress_bar import make_pbar

T_Env = TypeVar("T_Env", default=dict[str, Any])

T_Value = TypeVar("T_Value")
T_NestedValue = TypeVar("T_NestedValue")


class Schedule(Generic[T_Env]):
    """Host loops of one measurement, with their Stop, progress and scope lifetime.

    Use it as a context manager: with Schedule(scope=context.scope) as sched.
    scope is the explicit parent. Entry attaches one schedule child, optionally
    labeled by name; exit releases it. Acquisition attaches its own child under
    that schedule. A Schedule holds no result data: write to a SignalBuffer with
    the indices from scan, independently of how the loops nest. env carries
    optional typed run dependencies to every step.
    """

    def __init__(
        self,
        *,
        env: T_Env | None = None,
        scope: Scope,
        name: str | None = None,
    ) -> None:
        # tolerated(cast): T_Env cannot express the required {} fallback for env=None.
        self._env = cast(T_Env, {} if env is None else env)
        self._exit_callbacks: list[Callable[[], None]] = []
        self._outcome = ScheduleOutcome()
        self._is_active = False
        self._is_closed = False
        self._scope = scope
        self._name = name

    def __enter__(self) -> Schedule[T_Env]:
        if self._is_closed:
            raise RuntimeError("Schedule cannot be reused after exiting its context")
        if self._is_active:
            raise RuntimeError("Schedule context is already active")
        self._scope = self._scope.branch("schedule", name=self._name)
        self._is_active = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """Close the scope using Python's exception type, value and traceback.

        On an exit without exception, including a requested stop, first run the
        on_clean_exit callbacks. Their errors propagate, but the scope still
        closes. Skip them when the body raises so that a callback cannot replace
        the body exception.
        Propagate every body exception unchanged, including KeyboardInterrupt.
        Release the child token on every exit, detaching it without changing
        the parent or reporting completion facts.
        """
        try:
            if exc is None:
                for callback in self._exit_callbacks:
                    callback()
            return False
        finally:
            self._is_active = False
            self._is_closed = True
            self._scope.release()

    @property
    def env(self) -> T_Env:
        return self._env

    def on_clean_exit(self, callback: Callable[[], None]) -> None:
        """Run callback once when this context exits without an exception.

        A requested stop is still a clean exit. Callbacks run in registration
        order before the scope is released; registering an equal callback again
        has no effect. A callback error propagates and skips the remaining ones.
        When the body raises, none of them run. Raise RuntimeError outside the
        active context.
        """
        self.ensure_active()
        if callback not in self._exit_callbacks:
            self._exit_callbacks.append(callback)

    @property
    def scope(self) -> Scope:
        """This Schedule boundary; before entry, the supplied parent scope."""
        return self._scope

    @property
    def stop(self) -> StopSignal:
        return self._scope.stop

    @property
    def outcome(self) -> ScheduleOutcome:
        return self._outcome

    def is_stop(self) -> bool:
        return self.stop.is_set()

    def set_stop(self) -> None:
        self._mark_stopped("stop requested")

    def scan(
        self, name: str, values: Iterable[T_Value]
    ) -> Iterator[tuple[int, T_Value, ScheduleStep[T_Value, T_Env]]]:
        """Yield (index, value, step) for each value until Stop.

        name labels the progress bar. index counts from zero in this loop; use it
        to select the result range. step nests further loops or acquisitions.
        Raise RuntimeError outside the active context.
        """
        self.ensure_active()
        yield from self.scan_from(parent=self, name=name, values=values)

    def repeat(
        self, name: str, times: int, interval: float = 0.0
    ) -> Iterator[tuple[int, ScheduleStep[int, T_Env]]]:
        """Yield (index, step) times times until Stop, at least interval seconds apart.

        name labels the progress bar; index counts from zero. Repeating adds no
        result axis. A negative times or interval raises ValueError, and use
        outside the active context raises RuntimeError.
        """
        self.ensure_active()
        yield from self.repeat_from(
            parent=self, name=name, times=times, interval=interval
        )

    def ensure_active(self) -> None:
        """Raise RuntimeError unless this schedule's context is currently active.

        Steps and builders must call this before starting scoped operations.
        """
        if not self._is_active:
            raise RuntimeError(
                "Schedule operations must run inside 'with Schedule(...)'"
            )

    def _mark_stopped(self, reason: str, *, exception: Exception | None = None) -> None:
        self.stop.set()
        self._set_outcome("stopped", reason=reason, exception=exception)
        if (
            exception is not None
            and self._outcome.status == "stopped"
            and self._outcome.exception is None
        ):
            # Enrich a prior stop without replacing its status or an earlier cause.
            self._outcome = replace(self._outcome, exception=exception)

    def mark_failed(self, exc: BaseException) -> None:
        """Stop the run after a failure without discarding buffered results.

        Record exc on the author-owned outcome only if no prior non-completed
        outcome exists; otherwise preserve that outcome and cause.
        """
        self._set_outcome("failed", reason=exception_reason(exc), exception=exc)
        self.stop.set()

    def _set_outcome(
        self,
        status: RunStatus,
        *,
        reason: str | None = None,
        exception: BaseException | None = None,
    ) -> bool:
        if self._outcome.status == "completed":
            self._outcome = ScheduleOutcome(
                status=status, reason=reason, exception=exception
            )
            return True
        return False

    def check_stop_requested(self, *, exception: Exception | None = None) -> bool:
        """Return whether the shared stop signal is set and record a stopped run.

        Preserve earlier outcomes. If stopped has no cause yet, attach exception
        when supplied. The stop token carries only the request.
        """
        if self.is_stop():
            self._mark_stopped("stop requested", exception=exception)
            return True
        return False

    def scan_from(
        self,
        *,
        parent: Schedule[T_Env] | ScheduleStep[Any, T_Env],
        name: str,
        values: Iterable[T_Value],
    ) -> Iterator[tuple[int, T_Value, ScheduleStep[T_Value, T_Env]]]:
        """Yield index, value and step of a scan under parent until stop.

        parent must belong to this schedule; the caller ensures an active scope
        before iteration. Its progress bar stays visible only at the root.
        Unsized values are materialized before iteration.
        """
        if isinstance(values, Sized):
            sweep_values = values
            total = len(values)
        else:
            sweep_values = list(values)
            total = len(sweep_values)
        pbar = make_pbar(
            total=total,
            smoothing=0,
            desc=name,
            leave=isinstance(parent, Schedule),
        )
        try:
            for index, value in enumerate(sweep_values):
                if self.check_stop_requested():
                    break
                yield index, value, ScheduleStep(self, name, index, value)
                pbar.update()
        finally:
            pbar.close()

    def repeat_from(
        self,
        *,
        parent: Schedule[T_Env] | ScheduleStep[Any, T_Env],
        name: str,
        times: int,
        interval: float,
    ) -> Iterator[tuple[int, ScheduleStep[int, T_Env]]]:
        """Yield named repeat children, checking stop before steps and while waiting.

        parent must belong to this schedule; the caller ensures an active scope
        before iteration. times and interval (seconds between steps) must be
        non-negative or ValueError is raised.
        """
        if times < 0:
            raise ValueError("times must be non-negative")
        if interval < 0.0:
            raise ValueError("interval must be non-negative")

        leave = isinstance(parent, Schedule)
        iter_pbar = make_pbar(total=times, smoothing=0, desc=name, leave=leave)
        time_pbar = make_pbar(
            total=interval,
            smoothing=0,
            desc="Passing Time",
            leave=leave,
            miniters=0.2,
            bar_format="{desc}: {bar} {n:.1f}/{total:.1f} s",
            disable=interval == 0.0,
        )
        start_t = time.time() - 2 * interval
        try:
            for index in range(times):
                if self.check_stop_requested():
                    break

                while time.time() - start_t < interval:
                    if self.check_stop_requested():
                        break
                    passed_time = round(time.time() - start_t, 1)
                    time_pbar.set_progress(passed_time)
                    time.sleep(0.1)
                time_pbar.reset()

                if self.check_stop_requested():
                    break

                yield index, ScheduleStep(self, name, index, index)
                iter_pbar.update()
                start_t = time.time()
        finally:
            iter_pbar.close()
            time_pbar.close()


@dataclass(frozen=True)
class ScheduleStep(Generic[T_Value, T_Env]):
    """One iteration of a host loop, used to nest loops and acquisitions.

    schedule owns the scope. name labels the loop. index counts from zero in
    that loop and value is its coordinate; a repeat step uses the index as value.
    """

    schedule: Schedule[T_Env]
    name: str
    index: int
    value: T_Value

    @property
    def env(self) -> T_Env:
        return self.schedule.env

    @property
    def stop(self) -> StopSignal:
        return self.schedule.stop

    def is_stop(self) -> bool:
        return self.schedule.is_stop()

    def set_stop(self) -> None:
        self.schedule.set_stop()

    def scan(
        self, name: str, values: Iterable[T_NestedValue]
    ) -> Iterator[tuple[int, T_NestedValue, ScheduleStep[T_NestedValue, T_Env]]]:
        """Scan inside this step; same contract as Schedule.scan, restarting at zero."""
        self.schedule.ensure_active()
        yield from self.schedule.scan_from(parent=self, name=name, values=values)

    def repeat(
        self, name: str, times: int, interval: float = 0.0
    ) -> Iterator[tuple[int, ScheduleStep[int, T_Env]]]:
        """Repeat inside this step; same contract as Schedule.repeat."""
        self.schedule.ensure_active()
        yield from self.schedule.repeat_from(
            parent=self, name=name, times=times, interval=interval
        )
