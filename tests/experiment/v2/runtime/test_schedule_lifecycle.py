"""Schedule scope lifetime, Stop, exceptions and the last Live frame."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.experiment.scope import Scope
from zcu_tools.experiment.stop_signal import StopSignal
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    ScheduleStep,
    SignalBuffer,
    run_acquire,
)

from tests.experiment.v2.runtime._flow_fakes import FakeScalarProgram, scalar_signal


def _acquire(
    owner: Schedule[Any] | ScheduleStep[Any, Any],
    buffer: SignalBuffer,
    index: int,
    value: float,
) -> None:
    program = FakeScalarProgram("soccfg", value=value, modules=[], sweep=None)
    options = RunOptions[list[NDArray[np.float64]]](converter=scalar_signal)
    run_acquire(owner, program, "soc", out=buffer[index], options=options)


class VirtualClock:
    """Replace time.time so rendering takes one second without waiting."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 100.0
        monkeypatch.setattr(time, "time", lambda: self.now)


class SlowLive:
    """Live callback slow enough that every write after the first is throttled."""

    def __init__(self, clock: VirtualClock) -> None:
        self.clock = clock
        self.frames: list[NDArray[np.float64]] = []
        self.error: Exception | None = None

    def __call__(self, data: NDArray[np.float64]) -> None:
        self.clock.now += 1.0
        if self.error is not None:
            raise self.error
        self.frames.append(data.copy())


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> VirtualClock:
    return VirtualClock(monkeypatch)


def test_schedule_uses_own_stop_signal() -> None:
    stop = StopSignal()
    stop.set()

    with Schedule(scope=Scope("run", stop=stop)) as sched:
        assert sched.is_stop() is True

    stop.clear_stop()
    with Schedule(scope=Scope("run", stop=stop)) as sched:
        assert sched.is_stop() is False
        sched.set_stop()
        assert stop.is_set() is False
        assert sched.stop.is_set() is True


@pytest.mark.parametrize("stopped", [False, True], ids=["completed", "stopped"])
def test_clean_exit_runs_each_callback_once_then_releases_the_scope(
    stopped: bool,
) -> None:
    stop = StopSignal()
    root = Scope("run", stop=stop)
    paths: list[list[str]] = []

    def on_exit() -> None:
        paths.append(root.live_paths)

    sched = Schedule(scope=root)
    assert sched.stop is stop
    with sched:
        assert sched.stop is not stop, "Schedule must own a child scope"
        sched.on_clean_exit(on_exit)
        sched.on_clean_exit(on_exit)
        if stopped:
            sched.set_stop()

    assert paths == [["run/schedule#1"]]
    assert root.live_paths == ["run"]
    assert not stop.is_set()
    with Schedule(scope=root) as following:
        assert following.scope.sequence == 2
        assert not following.is_stop()


@pytest.mark.parametrize("failure", ["body", "callback"])
def test_failed_exit_propagates_the_first_error_and_releases_the_scope(
    failure: str,
) -> None:
    root = Scope("run")
    called: list[bool] = []

    def on_exit() -> None:
        called.append(True)
        raise ValueError("callback")

    def run() -> None:
        with Schedule(scope=root) as sched:
            sched.on_clean_exit(on_exit)
            if failure == "body":
                raise ValueError("body")

    with pytest.raises(ValueError, match=failure):
        run()

    assert called == ([] if failure == "body" else [True])
    assert root.live_paths == ["run"]


def _acquire_outside(sched: Schedule[Any]) -> None:
    _acquire(sched, SignalBuffer((1,), dtype=np.float64), 0, 1.0)


@pytest.mark.parametrize(
    "operation",
    [
        _acquire_outside,
        lambda sched: next(sched.scan("point", [0])),
        lambda sched: next(sched.repeat("round", 1)),
        lambda sched: sched.on_clean_exit(lambda: None),
    ],
    ids=["acquire", "scan", "repeat", "on_clean_exit"],
)
def test_schedule_operations_require_context(
    operation: Callable[[Schedule[Any]], object],
) -> None:
    with pytest.raises(RuntimeError, match="with Schedule"):
        operation(Schedule(scope=Scope("run")))


def test_step_operations_require_the_schedule_context() -> None:
    steps: list[ScheduleStep[int, Any]] = []
    with Schedule(scope=Scope("run")) as sched:
        steps.extend(step for _, _, step in sched.scan("point", [0]))
    (step,) = steps
    with pytest.raises(RuntimeError, match="with Schedule"):
        next(step.scan("inner", [0]))
    with pytest.raises(RuntimeError, match="with Schedule"):
        next(step.repeat("inner", 1))


@pytest.mark.parametrize(
    "error",
    [KeyboardInterrupt("interrupt"), ValueError("failure"), SystemExit("exit")],
    ids=lambda error: type(error).__name__,
)
def test_schedule_body_exception_propagates_with_buffer_intact(
    error: BaseException,
) -> None:
    buffer = SignalBuffer(3, dtype=np.float64)
    stop = StopSignal()
    sched = Schedule(scope=Scope("run", stop=stop))

    def run() -> None:
        with sched:
            for i, _, _ in sched.scan("point", range(3)):
                if i == 1:
                    raise error
                buffer[i] = 7.0

    with pytest.raises(type(error)) as caught:
        run()

    assert caught.value is error
    np.testing.assert_array_equal(buffer.array, [7.0, np.nan, np.nan])
    assert sched.outcome.status == "completed"
    assert not stop.is_set()


def test_schedule_repeat_obeys_stop_signal() -> None:
    seen: list[int] = []

    with Schedule(scope=Scope("run")) as sched:
        for index, _step in sched.repeat("round", 3):
            seen.append(index)
            sched.set_stop()
        assert sched.outcome.status == "stopped"

    assert seen == [0]


@pytest.mark.parametrize("stopped", [False, True], ids=["completed", "stopped"])
def test_exit_publishes_the_throttled_last_frame_of_every_acquired_buffer(
    clock: VirtualClock, stopped: bool
) -> None:
    first, second = SlowLive(clock), SlowLive(clock)
    buffers = [
        SignalBuffer(2, dtype=np.float64, on_update=live) for live in (first, second)
    ]
    with Schedule(scope=Scope("run")) as sched:
        for i, value, step in sched.scan("point", [1.0, 2.0]):
            for buffer in buffers:
                _acquire(step, buffer, i, value)
        for live in (first, second):
            # Only the first write was drawn; the rest are still throttled.
            np.testing.assert_array_equal(live.frames, [[1.0, np.nan]])
        if stopped:
            sched.set_stop()

    for live in (first, second):
        np.testing.assert_array_equal(live.frames, [[1.0, np.nan], [1.0, 2.0]])
    assert sched.outcome.status == ("stopped" if stopped else "completed")


@pytest.mark.parametrize("delivery", ["flush", "elapsed"])
def test_exit_does_not_repeat_a_delivered_frame(
    clock: VirtualClock, delivery: str
) -> None:
    live = SlowLive(clock)
    buffer = SignalBuffer(2, dtype=np.float64, on_update=live)
    with Schedule(scope=Scope("run")) as sched:
        for i, value, step in sched.scan("point", [1.0, 2.0]):
            _acquire(step, buffer, i, value)
        if delivery == "elapsed":
            clock.now = 200.0
        buffer.trigger_update(flush=delivery == "flush")
        np.testing.assert_array_equal(live.frames, [[1.0, np.nan], [1.0, 2.0]])

    assert len(live.frames) == 2, "Exit must not draw a delivered frame again"


@pytest.mark.parametrize(
    "error",
    [ValueError("body failed"), KeyboardInterrupt("body interrupted")],
    ids=["exception", "interrupt"],
)
def test_body_exception_is_not_replaced_by_a_failing_last_frame(
    clock: VirtualClock, error: BaseException
) -> None:
    live = SlowLive(clock)
    buffer = SignalBuffer(2, dtype=np.float64, on_update=live)
    sched = Schedule(scope=Scope("run"))

    def run() -> None:
        with sched:
            for i, value, step in sched.scan("point", [1.0, 2.0]):
                _acquire(step, buffer, i, value)
            live.error = RuntimeError("presentation failed")
            raise error

    with pytest.raises(type(error)) as caught:
        run()

    assert caught.value is error
    np.testing.assert_array_equal(buffer.array, [1.0, 2.0])
