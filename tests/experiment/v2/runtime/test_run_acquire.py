"""Acquisition into a Schedule, independently of program construction."""

import re
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from functools import partial
from typing import Any, Unpack

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.experiment.acquisition_facts import StopDecision
from zcu_tools.experiment.scope import Scope
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire,
    run_acquire_decimated,
    run_acquire_reduced,
    run_acquire_shots,
)
from zcu_tools.experiment.v2.runtime.acquisition import (
    SynchronousAcquireKeywords,
)
from zcu_tools.program.acquisition import (
    AcquisitionContractError,
    CancelFlagProtocol,
    ShotReducer,
    StoppedPartialAcquireError,
)
from zcu_tools.program.v2 import TimelineProgramV2
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.progress_bar import use_pbar_factory
from zcu_tools.simulators.environment import SimulationEnvironment, white_noise

from tests.experiment.v2.runtime._flow_fakes import (
    RecordingProgressBar,
    recording_pbar_factory,
)
from tests.program._acquisition_soc import make_chunk_acquisition
from tests.program._profiles import load_soccfg
from tests.program._shot_reduction import SumRounds
from tests.program._timeline import compile_modules


class RawProgram:
    """Synchronous producer exposing the documented raw payload unchanged."""

    def __init__(self, raw: list[NDArray[np.float64]]) -> None:
        self.raw = raw

    def acquire(
        self,
        soc: object,
        **kwargs: Unpack[SynchronousAcquireKeywords[list[NDArray[np.float64]]]],
    ) -> list[NDArray[np.float64]]:
        kwargs["round_hook"](1, self.raw, kwargs["cancel_flag"])
        return self.raw

    def acquire_decimated(
        self,
        soc: object,
        **kwargs: Unpack[SynchronousAcquireKeywords[list[NDArray[np.float64]]]],
    ) -> list[NDArray[np.float64]]:
        return self.acquire(soc, **kwargs)


def test_run_acquire_forwards_a_producer_option_named_owner() -> None:
    received: dict[str, object] = {}

    class TaggedProgram:
        def acquire(self, soc: object, **kwargs: object) -> list[NDArray[np.float64]]:
            received.update(kwargs)
            return [np.array([[[1.0, 0.0]]])]

    with Schedule(scope=Scope("run")) as schedule:
        options = RunOptions[list[NDArray[np.float64]]](
            converter=lambda raw: raw[0][0].dot([1, 1j])
        )
        run_acquire(
            schedule,
            TaggedProgram(),
            object(),
            out=SignalBuffer((1,)),
            options=options,
            owner="calibration",
        )
    assert received["owner"] == "calibration"


@pytest.mark.parametrize("failures", [1, 2])
def test_default_acquire_retries_readout_failure_once(
    monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    soc, program = make_chunk_acquisition(reads=1)
    read_data = soc.poll_data
    polls = 0

    def poll():
        nonlocal polls
        polls += 1
        if polls <= failures:
            raise RuntimeError("exception in readout loop")
        return read_data()

    # Inject a transport failure without replacing the program's acquire path.
    monkeypatch.setattr(soc, "poll_data", poll)
    with Schedule(scope=Scope("run")) as schedule:
        if failures == 1:
            np.testing.assert_array_equal(
                run_acquire(schedule, program, soc, out=SignalBuffer(())), 0j
            )
        else:
            with pytest.raises(RuntimeError, match="exception in readout loop"):
                run_acquire(schedule, program, soc, out=SignalBuffer(()))
    assert polls == 2


@pytest.mark.parametrize("entry", ["schedule"])
@pytest.mark.parametrize("mode", ["integrated", "decimated", "reduced"])
@pytest.mark.parametrize("retry", [0, 2])
@pytest.mark.parametrize("cancel_on_failure", [False, True])
def test_producer_failure_propagates_same_exception_after_explicit_retries(
    entry: str, mode: str, retry: int, cancel_on_failure: bool
) -> None:
    cause = RuntimeError("producer failed")
    attempts: list[int] = []
    root = Scope("run")
    buffer = SignalBuffer((1,))

    def fail() -> None:
        attempts.append(1)
        if cancel_on_failure:
            root.stop.set()
        raise cause

    class FailingProgram(RawProgram):
        def acquire(
            self,
            soc: object,
            **kwargs: Unpack[SynchronousAcquireKeywords[list[NDArray[np.float64]]]],
        ) -> list[NDArray[np.float64]]:
            kwargs["round_hook"](1, self.raw, kwargs["cancel_flag"])
            fail()
            return self.raw

        def acquire_reduced[State](
            self,
            soc: object,
            *,
            reducer: ShotReducer[State],
            rounds: int = 1,
            step_rounds: bool = False,
            **qick_options: object,
        ) -> NDArray[np.float64]:
            fail()
            return np.ones((1,))

    program = FailingProgram([np.array([[[3.0, 4.0]]])])
    sched = Schedule(scope=root)

    def acquire() -> None:
        options = RunOptions[list[NDArray[np.float64]]](
            retry=retry, converter=lambda raw: raw[0].dot([1, 1j]).reshape(1)
        )
        if mode == "integrated":
            run_acquire(sched, program, object(), out=buffer, options=options)
        elif mode == "decimated":
            run_acquire_decimated(sched, program, object(), out=buffer, options=options)
        else:
            run_acquire_reduced(
                sched,
                program,
                object(),
                out=buffer,
                reducer=SumRounds(lambda _iq: np.ones((1,))),
                options=RunOptions(retry=retry),
            )

    with pytest.raises(RuntimeError, match="producer failed") as caught, sched:
        acquire()
    assert caught.value is cause
    assert len(attempts) == (1 if cancel_on_failure else retry + 1)
    if mode != "reduced":
        np.testing.assert_array_equal(buffer.array, [3 + 4j])


@pytest.mark.parametrize("entry", ["schedule"])
@pytest.mark.parametrize(
    ("mode", "reads"),
    [("integrated", (1, 2)), ("integrated", (2,)), ("decimated", (1, 1))],
)
@pytest.mark.parametrize("explicit_converter", [False, True])
def test_ambiguous_raw_requires_explicit_converter(
    entry: str, mode: str, reads: tuple[int, ...], explicit_converter: bool
) -> None:
    raw = [np.ones((nreads, 2, 2), dtype=np.float64) for nreads in reads]
    program = RawProgram(raw)
    buffer = SignalBuffer((2,))

    def convert(payload: list[NDArray[np.float64]]) -> NDArray[np.complex128]:
        return sum((adc.sum(axis=0) for adc in payload), np.zeros((2, 2))).dot([1, 1j])

    with Schedule(scope=Scope("run")) as schedule:
        run = run_acquire if mode == "integrated" else run_acquire_decimated
        acquire = partial(
            run,
            schedule,
            program,
            "soc",
            out=buffer,
            options=RunOptions(converter=convert if explicit_converter else None),
        )
        if explicit_converter:
            np.testing.assert_array_equal(acquire(), np.full(2, sum(reads) * (1 + 1j)))
        else:
            message = rf"ADC.*{len(reads)}.*converter"
            if mode == "integrated":
                message = rf"ADC.*{len(reads)}.*read.*{re.escape(str(list(reads)))}.*converter"
            with pytest.raises(ValueError, match=message):
                acquire()
            assert schedule.outcome.status == "completed"
            assert np.isnan(buffer.array).all()


@pytest.mark.parametrize(
    ("mode", "raw_shape", "signal_shape"),
    [("integrated", (1, 2, 3, 2), (2, 3)), ("decimated", (2, 3, 4, 2), (2, 3, 4))],
)
def test_single_adc_default_converter_preserves_all_signal_axes(
    mode: str, raw_shape: tuple[int, ...], signal_shape: tuple[int, ...]
) -> None:
    raw = np.arange(np.prod(raw_shape), dtype=np.float64).reshape(raw_shape)
    buffer = SignalBuffer(signal_shape)
    with Schedule(scope=Scope("run")) as schedule:
        run = run_acquire if mode == "integrated" else run_acquire_decimated
        result = run(schedule, RawProgram([raw]), "soc", out=buffer)
        expected_iq = raw[0] if mode == "integrated" else raw
        np.testing.assert_array_equal(np.real(result), expected_iq[..., 0])
        np.testing.assert_array_equal(np.imag(result), expected_iq[..., 1])
        assert result.shape == signal_shape


@pytest.fixture
def simulated_program() -> Iterator[tuple[SimulationEnvironment, TimelineProgramV2]]:
    """Borrow a seeded, zero-noise real program and close its environment after use."""
    env = white_noise(load_soccfg(), std_adc=0, seed=11, routes=((0, 0),))
    readout = PulseReadoutCfg(
        gen_ch=0,
        nqz=1,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.1),
        ro_ch=0,
        ro_length=0.1,
        freq=100.0,
    ).build("readout")
    program = compile_modules(env.soccfg, modules=[readout], reps=2)
    try:
        yield env, program
    finally:
        env.devices.close_all_devices()


def test_run_integrated_writes_scan_slot_and_notifies_live_buffer(
    simulated_program: tuple[SimulationEnvironment, TimelineProgramV2],
) -> None:
    env, program = simulated_program
    updates = []
    bars: list[RecordingProgressBar] = []
    buffer = SignalBuffer(
        (2,), on_update=lambda data: updates.append(data.copy()), update_interval=1
    )
    with (
        use_pbar_factory(recording_pbar_factory(bars)),
        Schedule(scope=Scope("run")) as schedule,
    ):
        for i, _, step in schedule.scan("point", [10, 20]):
            result = run_acquire(step, program, env.soc, out=buffer[i], rounds=2)
            np.testing.assert_array_equal(result, np.array(0j))
            assert np.shares_memory(result, buffer.array)
    np.testing.assert_array_equal(buffer.array, [0j, 0j])
    assert len(updates) == 6  # Two completed rounds plus final per point.
    assert np.isnan(updates[0][1]).all()
    rounds_bars = [bar for bar in bars if bar.desc == "rounds"]
    assert len(rounds_bars) == 2
    assert all(not bar.leave and bar.closed for bar in rounds_bars)


def test_repeated_acquire_adds_each_acquisition_once_to_explicit_output(
    simulated_program: tuple[SimulationEnvironment, TimelineProgramV2],
) -> None:
    env, program = simulated_program
    frames: list[np.ndarray] = []
    buffer = SignalBuffer(
        (3, 1),
        dtype=np.float64,
        update_interval=None,
        on_update=lambda data: frames.append(data.copy()),
    )
    reducer = SumRounds(lambda iq: np.ones((len(iq[0]), 1), dtype=np.float64))
    with Schedule(scope=Scope("run")) as sched:
        for _ in sched.repeat("round", 2):
            run_acquire_reduced(
                sched,
                program,
                env.soc,
                reducer=reducer,
                rounds=2,
                out=buffer[1],
                accumulate=True,
            )
    np.testing.assert_equal(buffer.array, [[np.nan], [4], [np.nan]])
    np.testing.assert_equal([row[1, 0] for row in frames], [1, 2, 2, 3, 4, 4])


class ShotCounter:
    """Reduced producer delivering a count of three shots per call."""

    def __init__(self) -> None:
        self.calls = 0

    def acquire_reduced[State](
        self,
        soc: object,
        *,
        reducer: ShotReducer[State],
        rounds: int = 1,
        step_rounds: bool = False,
        **qick_options: object,
    ) -> NDArray[np.float64]:
        self.calls += 1
        return np.array([3.0])


@pytest.mark.parametrize(
    ("completed_calls", "expected"), [(6, [6, 6, 6]), (4, [6, 3, 3]), (2, [3, 3, None])]
)
def test_host_rescan_accumulates_each_point_and_stops_between_points(
    completed_calls: int, expected: list[float | None]
) -> None:
    program = ShotCounter()
    counts = SignalBuffer((3, 1), dtype=np.float64)
    reducer = SumRounds(lambda iq: iq[0])
    order: list[str] = []
    with Schedule(scope=Scope("run")) as sched:
        for _, rep in sched.repeat("round", 2):
            for i, point, step in rep.scan("point", "ABC"):
                run_acquire_reduced(
                    step,
                    program,
                    object(),
                    reducer=reducer,
                    out=counts[i],
                    accumulate=True,
                )
                order.append(point)
                if program.calls == completed_calls:
                    sched.set_stop()
    assert "".join(order) == "ABCABC"[:completed_calls]
    np.testing.assert_equal(
        counts.array[:, 0], [np.nan if n is None else n for n in expected]
    )


def test_accumulation_starts_each_unmeasured_cell_from_its_first_result() -> None:
    counts = SignalBuffer((3, 1), dtype=np.float64)
    with Schedule(scope=Scope("run")) as sched:
        for rows in (2, 3):
            run_acquire_reduced(
                sched,
                ShotCounter(),
                object(),
                reducer=SumRounds(lambda iq: iq[0]),
                out=counts[:rows],
                accumulate=True,
                options=RunOptions(converter=partial(np.full, (rows, 1))),
            )
    np.testing.assert_equal(counts.array, [[6], [6], [3]])


class FlakyCounter:
    """Reduced producer whose first attempts fail after delivering five shots.

    stop requests a Schedule stop "with failure", or "in retry" before the first
    successful attempt completes a round.
    """

    def __init__(
        self, sched: Schedule[Any], errors: list[Exception], *, stop: str = "never"
    ) -> None:
        self.sched = sched
        self.errors = errors
        self.stop = stop

    def acquire_reduced[State](
        self,
        soc: object,
        *,
        reducer: ShotReducer[State],
        rounds: int = 1,
        step_rounds: bool = False,
        **qick_options: Any,
    ) -> NDArray[np.float64]:
        if not self.errors and self.stop == "in retry":
            self.sched.set_stop()
            raise StoppedPartialAcquireError("no completed round")
        qick_options["round_hook"](1, np.array([5.0]), qick_options["cancel_flag"])
        if self.errors:
            if self.stop == "with failure":
                self.sched.set_stop()
            raise self.errors.pop(0)
        return np.array([5.0 * rounds])


@pytest.mark.parametrize("error_type", [RuntimeError, AcquisitionContractError])
@pytest.mark.parametrize(
    ("ending", "expected"), [("recovered", 20), ("stopped", 10), ("exhausted", 10)]
)
def test_failed_attempts_add_nothing_to_accumulated_output(
    error_type: type[Exception], ending: str, expected: float
) -> None:
    counts = SignalBuffer((1,), dtype=np.float64)
    counts[...] = np.array([10.0])
    errors = [error_type(f"attempt {n}") for n in (1, 2)]
    last = errors[-1]
    if ending != "exhausted":
        errors.pop()
    with Schedule(scope=Scope("run")) as sched:
        stop = "in retry" if ending == "stopped" else "never"
        program = FlakyCounter(sched, errors, stop=stop)
        with (
            pytest.raises(error_type) if ending == "exhausted" else nullcontext()
        ) as caught:
            run_acquire_reduced(
                sched,
                program,
                object(),
                reducer=SumRounds(lambda iq: iq[0]),
                out=counts,
                accumulate=True,
                rounds=2,
            )
        if caught is not None:
            assert caught.value is last
    np.testing.assert_array_equal(counts.array, [expected])


@pytest.mark.parametrize("live_fails", [False, True])
def test_overrun_with_concurrent_stop_restores_output_and_keeps_its_error(
    *, live_fails: bool
) -> None:
    error = AcquisitionContractError("too many shots")
    writes: list[float] = []

    def draw(data: NDArray[np.float64]) -> None:
        writes.append(float(data[0]))
        if live_fails and len(writes) == 3:
            raise LookupError("cannot draw")

    counts = SignalBuffer((1,), dtype=np.float64, on_update=draw, update_interval=None)
    counts[...] = np.array([10.0])

    with Schedule(scope=Scope("run")) as sched:
        with pytest.raises(AcquisitionContractError) as caught:
            run_acquire_reduced(
                sched,
                FlakyCounter(sched, [error], stop="with failure"),
                object(),
                reducer=SumRounds(lambda iq: iq[0]),
                out=counts,
                rounds=2,
            )
        assert caught.value is error
        assert isinstance(error.__cause__, LookupError) == live_fails
        assert sched.outcome.status == "stopped"
        np.testing.assert_array_equal(counts.array, [10.0])
        assert writes == [10.0, 5.0, 10.0]


def test_run_reduced_writes_raw_cumulative_sums_by_default(
    simulated_program: tuple[SimulationEnvironment, TimelineProgramV2],
) -> None:
    env, program = simulated_program
    updates = []
    buffer = SignalBuffer(
        (1,),
        dtype=np.float64,
        on_update=lambda data: updates.append(data.copy()),
        update_interval=1,
    )

    def count_shots(iq):
        return np.ones((*iq[0].shape[:2], 1), dtype=np.float64).sum(axis=1)

    with Schedule(scope=Scope("run")) as schedule:
        result = run_acquire_reduced(
            schedule,
            program,
            env.soc,
            out=buffer,
            reducer=SumRounds(count_shots),
            rounds=2,
        )
        np.testing.assert_array_equal(result, [4.0])
        assert np.shares_memory(result, buffer.array)
    np.testing.assert_array_equal(updates, [[2.0], [4.0], [4.0]])


def test_run_decimated_writes_default_complex_trace_and_live_updates(
    simulated_program: tuple[SimulationEnvironment, TimelineProgramV2],
) -> None:
    env, program = simulated_program
    samples = program.ro_chs[0]["length"]
    updates = []
    buffer = SignalBuffer(
        (2, samples),
        on_update=lambda data: updates.append(data.copy()),
        update_interval=1,
    )
    with Schedule(scope=Scope("run")) as schedule:
        result = run_acquire_decimated(schedule, program, env.soc, out=buffer, rounds=2)
        np.testing.assert_array_equal(result, np.zeros((2, samples), dtype=complex))
        assert np.shares_memory(result, buffer.array)
    assert len(updates) == 3
    np.testing.assert_array_equal(buffer.array, np.zeros((2, samples), dtype=complex))


@pytest.mark.parametrize("mode", ["integrated", "decimated", "reduced"])
def test_run_converter_is_selected_by_none_not_callable_truthiness(
    simulated_program: tuple[SimulationEnvironment, TimelineProgramV2],
    mode: str,
) -> None:
    env, program = simulated_program
    buffer = SignalBuffer((1,))

    class Converter:
        """A valid converter whose truthiness does not indicate availability."""

        def __bool__(self) -> bool:
            return False

        def __call__(self, raw: object) -> np.ndarray:
            return np.array([-7.0])

    with Schedule(scope=Scope("run")) as schedule:
        if mode == "integrated":
            result = run_acquire(
                schedule,
                program,
                env.soc,
                out=buffer,
                options=RunOptions(converter=Converter()),
            )
        elif mode == "decimated":
            result = run_acquire_decimated(
                schedule,
                program,
                env.soc,
                out=buffer,
                options=RunOptions(converter=Converter()),
            )
        else:
            result = run_acquire_reduced(
                schedule,
                program,
                env.soc,
                out=buffer,
                reducer=SumRounds(lambda iq: np.ones((1, 1))),
                options=RunOptions(converter=Converter()),
            )
        np.testing.assert_array_equal(result, [-7.0])


@pytest.mark.parametrize("mode", ["integrated", "reduced"])
@pytest.mark.parametrize(
    "retry,recover,initial",
    [
        pytest.param(0, True, 7 + 8j, id="no-retry-preserves-slot"),
        pytest.param(1, True, 7 + 8j, id="retry-replaces-slot"),
        pytest.param(1, True, complex("nan"), id="retry-from-empty-slot"),
        pytest.param(1, False, complex("nan"), id="exhaustion-discards-attempts"),
    ],
)
def test_shot_overrun_restarts_all_rounds_and_discards_failed_attempts(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    retry: int,
    recover: bool,
    initial: complex,
) -> None:
    soc, program = make_chunk_acquisition(reps=3, reads=1)
    length = program.ro_chs[0]["length"]

    def chunk(shots: int, value: int):
        return (shots, ([np.tile([value * length, -value * length], (shots, 1))], {}))

    # The failed attempt completes round one, then overruns round two.
    failed = [[chunk(3, 91)], [chunk(1, 99)], [chunk(3, 99)]]
    batches = iter(failed + ([[chunk(3, 4)], [chunk(3, 6)]] if recover else failed))
    polls = []

    def poll():
        polls.append(1)
        return next(batches)

    monkeypatch.setattr(soc, "poll_data", poll)
    buffer = SignalBuffer((), dtype=np.complex128)
    buffer[...] = np.array(initial)
    bars: list[RecordingProgressBar] = []
    succeeds = retry > 0 and recover
    result = buffer.array
    with (
        use_pbar_factory(recording_pbar_factory(bars)),
        Schedule(scope=Scope("run")) as schedule,
    ):
        with (
            nullcontext()
            if succeeds
            else pytest.raises(AcquisitionContractError) as caught
        ):
            if mode == "integrated":
                result = run_acquire(
                    schedule,
                    program,
                    soc,
                    out=buffer,
                    rounds=2,
                    options=RunOptions(retry=retry),
                )
            else:
                result = run_acquire_reduced(
                    schedule,
                    program,
                    soc,
                    out=buffer,
                    rounds=2,
                    reducer=SumRounds(lambda iq: iq[0][..., 0, 0].sum(axis=1)),
                    options=RunOptions(retry=retry),
                )
        assert schedule.outcome.status == ("completed" if succeeds else "failed")
        if not succeeds:
            assert caught is not None
            assert schedule.outcome.exception is caught.value

    assert len(polls) == (5 if succeeds else 3 * (retry + 1))
    if succeeds:
        expected = 30 if mode == "reduced" else 5 - 5j
        np.testing.assert_allclose(result, expected)
        np.testing.assert_allclose(buffer.array, expected)
        raw = program.get_raw()
        assert raw is not None
        np.testing.assert_array_equal(raw[0], np.tile([6, -6], (3, 1, 1)) * length)
    else:
        np.testing.assert_array_equal(buffer.array, initial)

    rounds_bar = next(bar for bar in bars if bar.desc == "rounds")
    assert rounds_bar.total == 2
    assert rounds_bar.reset_count == retry + 1
    assert rounds_bar.n == (2 if succeeds else 1)
    assert rounds_bar.closed
    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == retry
    for warning in warnings:
        assert "expected_shots=3, received_shots=1, chunk_shots=3" in warning.message
        assert "round_index=1" in warning.message
        assert "attempt 2" in warning.message


def _policy_poll(
    program: TimelineProgramV2,
    root: Scope,
    ending: str,
) -> Callable[[], list[tuple[int, tuple[list[NDArray[np.int64]], dict[str, object]]]]]:
    """Return deterministic transport rounds with the requested completion boundary."""
    calls = 0

    def poll():
        nonlocal calls
        calls += 1
        if ending == "before_data":
            root.stop.set()
            return []
        if ending == "retry" and calls == 1:
            raise RuntimeError("transport unavailable")
        if ending == "interrupt" and calls == 2:
            raise KeyboardInterrupt
        first = calls == (2 if ending == "retry" else 1)
        iq = [3, 4] if first else [9, 12]
        raw = np.tile(iq, (2, 1)) * program.ro_chs[0]["length"]
        return [(2, ([raw.astype(np.int64)], {}))]

    return poll


@pytest.mark.parametrize(
    "ending",
    [
        "complete",
        "retry",
        "data_stop",
        "external_stop",
        "before_data",
        "interrupt",
    ],
)
def test_run_integrated_policy_keeps_completed_rounds_and_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ending: str,
) -> None:
    soc, program = make_chunk_acquisition(reps=2, reads=1)
    root = Scope("run")
    converted = []
    observed = []
    bars: list[RecordingProgressBar] = []
    caplog.set_level("INFO", logger="zcu_tools.experiment.v2.runtime.program_builder")
    buffer = SignalBuffer((1,))

    def convert(raw: list[NDArray[np.float64]]) -> NDArray[np.complex128]:
        converted.append(raw[0].copy())
        if ending == "external_stop":
            root.stop.set()
        return raw[0][0].dot([1, 1j]).reshape(1)

    def stop() -> StopDecision:
        observed.append(buffer.array.copy())
        return StopDecision(met=ending == "data_stop", value=12.5)

    monkeypatch.setattr(soc, "poll_data", _policy_poll(program, root, ending))
    result = buffer.array
    with (
        pytest.raises(KeyboardInterrupt) if ending == "interrupt" else nullcontext(),
        use_pbar_factory(recording_pbar_factory(bars)),
        Schedule(scope=root) as schedule,
    ):
        result = run_acquire(
            schedule,
            program,
            soc,
            out=buffer,
            rounds=2,
            options=RunOptions(
                retry=int(ending == "retry"), converter=convert, stop_condition=stop
            ),
        )
        expected_status = {
            "external_stop": "stopped",
            "before_data": "stopped",
        }.get(ending, "completed")
        assert schedule.outcome.status == expected_status
        if ending == "data_stop":
            assert not schedule.stop.is_set()
            assert not root.stop.is_set()
            np.testing.assert_array_equal(observed, [[3 + 4j]])
    if ending == "before_data":
        assert converted == []
        assert np.isnan(result).all()
    elif ending in {"complete", "retry"}:
        np.testing.assert_array_equal(result, [6 + 8j])
        assert len(converted) == 3  # Both cumulative rounds and the final result.
    else:
        np.testing.assert_array_equal(result, [3 + 4j])
        assert len(converted) == (2 if ending == "data_stop" else 1)
    rounds_bar = next(bar for bar in bars if bar.desc == "rounds")
    assert rounds_bar.total == 2
    assert rounds_bar.reset_count == (2 if ending == "retry" else 1)
    assert rounds_bar.leave
    assert rounds_bar.closed
    messages = [record.message for record in caplog.records]
    assert any("attempt 2 after RuntimeError" in message for message in messages) == (
        ending == "retry"
    )
    assert any(
        "stop value 12.5, completed rounds 1" in message for message in messages
    ) == (ending == "data_stop")


@pytest.mark.parametrize("mode", ["integrated", "reduced", "decimated"])
@pytest.mark.parametrize("rounds", [0, -1, True, 1.5, "2"])
def test_run_rejects_invalid_rounds_before_acquisition(
    simulated_program: tuple[SimulationEnvironment, TimelineProgramV2],
    mode: str,
    rounds: object,
) -> None:
    env, program = simulated_program
    buffer = SignalBuffer((1,))
    with Schedule(scope=Scope("run")) as schedule:
        if mode == "integrated":
            acquire = partial(run_acquire, schedule, program, env.soc, out=buffer)
        elif mode == "decimated":
            acquire = partial(
                run_acquire_decimated, schedule, program, env.soc, out=buffer
            )
        else:
            acquire = partial(
                run_acquire_reduced,
                schedule,
                program,
                env.soc,
                out=buffer,
                reducer=SumRounds(lambda iq: np.ones((1, 1))),
            )
        with pytest.raises(ValueError, match="rounds must be a positive integer"):
            acquire(rounds=rounds)
        assert schedule.outcome.status == "completed"
        assert not schedule.stop.is_set()
    assert np.isnan(buffer.array).all()


@pytest.mark.parametrize(
    "run", [run_acquire, run_acquire_decimated, run_acquire_reduced, run_acquire_shots]
)
@pytest.mark.parametrize(
    ("option", "instead"),
    [
        ("progress", "RunOptions(progress=...)"),
        ("round_hook", "SignalBuffer(on_update=...)"),
        ("cancel_flag", "RunOptions(stop_condition=...)"),
    ],
)
def test_run_rejects_options_it_controls_before_calling_the_program(
    run: Callable[..., object],
    option: str,
    instead: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[str] = []

    class RecordingProgram:
        def acquire(self, soc: object, **kwargs: object) -> None:
            calls.append("acquire")

        def acquire_decimated(self, soc: object, **kwargs: object) -> None:
            calls.append("acquire_decimated")

        def acquire_reduced(self, soc: object, **kwargs: object) -> None:
            calls.append("acquire_reduced")

    kwargs: dict[str, object] = {}
    if run is not run_acquire_shots:
        kwargs["out"] = SignalBuffer((1,))
    if run is run_acquire_reduced:
        kwargs["reducer"] = object()
    with Schedule(scope=Scope("run")) as schedule:
        with pytest.raises(TypeError, match=re.escape(instead)):
            run(schedule, RecordingProgram(), object(), **kwargs, **{option: True})
        assert schedule.outcome.status == "completed"
    assert calls == []
    assert not any("Retrying" in record.message for record in caplog.records)


@pytest.mark.parametrize("mode", ["integrated", "reduced", "decimated"])
def test_run_rejects_negative_retry(
    simulated_program: tuple[SimulationEnvironment, TimelineProgramV2],
    mode: str,
) -> None:
    env, program = simulated_program
    buffer = SignalBuffer((1,))
    with Schedule(scope=Scope("run")) as schedule:
        if mode == "integrated":
            acquire = partial(run_acquire, schedule, program, env.soc, out=buffer)
        elif mode == "decimated":
            acquire = partial(
                run_acquire_decimated, schedule, program, env.soc, out=buffer
            )
        else:
            acquire = partial(
                run_acquire_reduced,
                schedule,
                program,
                env.soc,
                out=buffer,
                reducer=SumRounds(lambda iq: np.ones((1, 1))),
            )
        with pytest.raises(ValueError, match="retry must be non-negative"):
            acquire(options=RunOptions(retry=-1))
        assert schedule.outcome.status == "completed"
    assert np.isnan(buffer.array).all()


@pytest.mark.parametrize("failure_site", ["round", "final", "update"])
def test_run_callback_failure_propagates_without_retry_or_failed_outcome(
    monkeypatch: pytest.MonkeyPatch,
    failure_site: str,
) -> None:
    soc, program = make_chunk_acquisition(reps=2, reads=1)
    cause = RuntimeError("conversion or live update failed")
    calls = 0
    converted = 0
    root = Scope("run")

    def poll():
        nonlocal calls
        calls += 1
        raw = np.zeros((2, 2), dtype=np.int64)
        return [(2, ([raw], {}))]

    def convert(raw: list[NDArray[np.float64]]) -> NDArray[np.complex128]:
        nonlocal converted
        converted += 1
        if failure_site == "round" or (failure_site == "final" and converted == 2):
            raise cause
        return np.array([1j])

    def update(data):
        if failure_site == "update":
            raise cause

    buffer = SignalBuffer((1,), update_interval=1, on_update=update)
    schedule = Schedule(scope=root)
    monkeypatch.setattr(soc, "poll_data", poll)
    with pytest.raises(RuntimeError) as caught, schedule:
        run_acquire(
            schedule,
            program,
            soc,
            out=buffer,
            options=RunOptions(converter=convert, retry=2),
        )
    assert caught.value is cause
    assert calls == 1
    assert schedule.outcome.status == "completed"


def test_run_accepts_acquire_only_program_and_forwards_native_keywords() -> None:
    transport = object()
    buffer = SignalBuffer((1,))

    class AcquireOnly:
        """A producer with only integrated acquisition, not a legacy program facade."""

        def acquire(
            self,
            soc: object,
            *,
            rounds: int,
            progress: bool,
            round_hook: Callable[
                [int, list[NDArray[np.float64]], CancelFlagProtocol], object
            ],
            cancel_flag: CancelFlagProtocol,
            **qick_options: object,
        ) -> list[NDArray[np.float64]]:
            assert soc is transport
            assert progress
            assert rounds == 2
            assert qick_options == {"custom_native": 19}
            raw = [np.array([[[7.0, -2.0]]])]
            round_hook(1, raw, cancel_flag)
            round_hook(2, raw, cancel_flag)
            return raw

    with Schedule(scope=Scope("run")) as schedule:
        result = run_acquire(
            schedule,
            AcquireOnly(),
            transport,
            out=buffer,
            rounds=2,
            custom_native=19,
            options=RunOptions(progress=True),
        )
        np.testing.assert_array_equal(result, [7 - 2j])
        assert schedule.outcome.status == "completed"
