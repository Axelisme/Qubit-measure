"""Physical round pacing at the public binding seam with virtual time."""

import time
from dataclasses import replace
from fractions import Fraction
from threading import Event

import numpy as np
import pytest
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import (
    IntegratedRound,
    SimulationBinding,
    SimulationCallbacks,
    SimulationSoc,
    SimulationTiming,
)
from zcu_tools.program.v2.simulation.compiled import build_compiled_request
from zcu_tools.simulate.boundary import (
    AcquireRequest,
    ChannelSignals,
    EnvironmentSnapshot,
    RoundRequest,
    RoundSignals,
    RoundStatistics,
    SamplingIdentity,
    TimeBase,
    TimelineTemplate,
)
from zcu_tools.simulate.evolution import Cancelled
from zcu_tools.simulate.white_noise import WhiteNoiseRawShots
from zcu_tools.simulators.environment import white_noise
from zcu_tools.utils.clock import ExperimentClock

from tests.program._profiles import load_soccfg
from tests.program._timeline import compile_modules


class Clock:
    """Monotonic virtual seconds; sleeping advances without blocking."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        assert duration > 0
        self.waits.append(duration)
        self.now += duration


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(time, "monotonic", clock.monotonic)
    monkeypatch.setattr(time, "sleep", clock.sleep)
    return clock


def request_for(binding: SimulationBinding, sequence: int) -> AcquireRequest:
    """Three points in two structural classes, totaling 20 ms per repetition."""
    return AcquireRequest(
        "decimated",
        (10, 3),
        0,
        (),
        1,
        sequence,
        binding.rng_version,
        time_base=TimeBase(Fraction(1)),
        point_dims=(3,),
        point_names=("scan",),
        reps=10,
        templates=(
            TimelineTemplate(
                np.array([0, 2]), (), (), np.array([2000, 15000], dtype=np.int64)
            ),
            TimelineTemplate(np.array([1]), (), (), np.array([3000], dtype=np.int64)),
        ),
    )


@pytest.mark.parametrize("compact", [False, True])
def test_invalid_transport_preserves_balance(clock: Clock, compact: bool) -> None:
    sim_clock = ExperimentClock(monotonic=clock.monotonic)
    sim_clock.advance(1.0)

    def execute(rr: RoundRequest) -> IntegratedRound | RoundSignals:
        clock.now += 0.5
        if not compact:
            return RoundSignals((ChannelSignals(1, np.zeros((1, 1, 1, 2))),))
        stats = RoundStatistics(
            np.zeros((3, 1), dtype=np.int64), (), SamplingIdentity(1)
        )
        return IntegratedRound(
            stats, WhiteNoiseRawShots(0, rr.acquire, stats.raw_identity)
        )

    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        execute,
        backend_version="test",
        timing=SimulationTiming(clock=sim_clock),
    )
    soc = SimulationSoc(load_soccfg(), binding, routes=())
    with binding.acquire() as sequence:
        request = request_for(binding, sequence)
        if compact:
            request = replace(request, mode="integrated")
        soc.install_request(request)
        with pytest.raises(ValueError, match="ADC|count"):
            soc.run_round()
        assert sim_clock.now() == 1.5
        soc.release_request()


def test_compact_stop_vetoes_transport_and_settlement(clock: Clock) -> None:
    sim_clock = ExperimentClock(monotonic=clock.monotonic)
    stop = Event()

    def execute(rr: RoundRequest) -> IntegratedRound:
        clock.now += 0.02
        stop.set()
        stats = RoundStatistics(
            np.full((3, 1), rr.acquire.reps, dtype=np.int64), (), SamplingIdentity(1)
        )
        return IntegratedRound(
            stats, WhiteNoiseRawShots(0, rr.acquire, stats.raw_identity)
        )

    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        execute,
        backend_version="test",
        timing=SimulationTiming(clock=sim_clock),
    )
    soc = SimulationSoc(load_soccfg(), binding, routes=())
    with binding.acquire() as sequence:
        request = replace(request_for(binding, sequence), mode="integrated")
        soc.install_request(request, cancel=stop)
        with pytest.raises(Cancelled):
            soc.run_round()
        assert sim_clock.now() == 0.02
        soc.release_request()


def test_slow_round_spends_credit_from_fast_round(clock: Clock) -> None:
    sim_clock = ExperimentClock(monotonic=clock.monotonic)
    work = iter((0.01, 0.3, 0.5))

    def execute(_request: RoundRequest) -> RoundSignals:
        clock.now += next(work)
        return RoundSignals(())

    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        execute,
        backend_version="test",
        timing=SimulationTiming(clock=sim_clock),
    )
    with binding.acquire() as sequence:
        request = request_for(binding, sequence)
        for index, expected in enumerate((0.2, 0.4, 0.81)):
            binding.sample_round(request, index)
            assert sim_clock.now() == pytest.approx(expected)


@pytest.mark.parametrize(
    "scale, work", [(1.0, 0.02), (0.1, 0.002), (0.0, 0.02), (0.0, 0.3)]
)
def test_round_clock_preserves_physical_rounds_and_idle(clock: Clock, scale, work):
    sim_clock = ExperimentClock(monotonic=clock.monotonic)

    def execute(_request):
        clock.now += work
        return RoundSignals(())

    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        execute,
        backend_version="test",
        timing=SimulationTiming(time_scale=scale, clock=sim_clock),
    )
    with binding.acquire() as sequence:
        request = request_for(binding, sequence)
        binding.sample_round(request, 0)
        assert sim_clock.now() == pytest.approx(max(0.2, work))
        binding.sample_round(request, 1)
        assert sim_clock.now() == pytest.approx(2 * max(0.2, work))
    clock.now += 10
    assert sim_clock.now() == pytest.approx(10 + 2 * max(0.2, work))


def test_simulation_clock_does_not_credit_cancelled_or_failed_rounds(clock: Clock):
    sim_clock = ExperimentClock(monotonic=clock.monotonic)
    cancel = Event()

    def execute(_request):
        clock.now += 0.03
        cancel.set()
        return RoundSignals(())

    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        execute,
        backend_version="test",
        timing=SimulationTiming(time_scale=0, clock=sim_clock),
    )
    with binding.acquire():
        binding.sample_round(request_for(binding, 0), 0, cancel=cancel)
        assert sim_clock.now() == pytest.approx(0.03)

    def fail(_request):
        clock.now += 0.02
        raise RuntimeError("numeric failure")

    binding.execute = fail
    with binding.acquire():
        with pytest.raises(RuntimeError, match="numeric failure"):
            binding.sample_round(request_for(binding, 1), 0)
        assert sim_clock.now() == pytest.approx(0.05)


def test_required_raw_rejects_decimated_request_before_sampling(clock: Clock):
    calls = []

    def monotonic():
        calls.append("clock")
        return clock.monotonic()

    def capture():
        calls.append("snapshot")
        return EnvironmentSnapshot("synthetic", "test", ())

    def execute(_request):
        calls.append("execute")
        return RoundSignals(())

    sim_clock = ExperimentClock(monotonic=monotonic)
    binding = SimulationBinding(
        capture,
        execute,
        backend_version="test",
        timing=SimulationTiming(time_scale=0.5, clock=sim_clock),
    )
    with binding.acquire() as sequence:
        request = request_for(binding, sequence)
        with (
            pytest.raises(ValueError, match="integrated"),
            binding.sampling_required_raw(request, 0, cancel=None),
        ):
            pytest.fail("a decimated request cannot yield an integrated round")
        assert calls == []
        assert binding.rounds == ()
        assert clock.waits == []
        assert sim_clock.now() == 0.0


@pytest.mark.parametrize("stop_before_publish", [False, True])
def test_required_raw_gets_credit_only_after_acceptance(
    clock: Clock, stop_before_publish
):
    stop = Event()
    sim_clock = ExperimentClock(monotonic=clock.monotonic)
    outcomes = []
    raw_clock = []

    class LegacyRaw:
        def materialize(self, reps, avg_level):
            with pytest.raises(RuntimeError):
                sim_clock.now()
            raw_clock.append(clock.monotonic())
            clock.now += 0.04
            if stop_before_publish:
                stop.set()
            return {}

    def execute(round_request):
        clock.now += 0.02
        request = round_request.acquire
        return IntegratedRound(
            RoundStatistics(
                np.full((3, 1), request.reps, dtype=np.int64),
                (),
                SamplingIdentity(1),
            ),
            LegacyRaw(),
        )

    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("test", "test", ()),
        execute,
        backend_version="test",
        callbacks=SimulationCallbacks(on_end=outcomes.append),
        timing=SimulationTiming(time_scale=0.5, clock=sim_clock),
    )
    soc = SimulationSoc(load_soccfg(), binding, routes=())
    with binding.acquire() as sequence:
        request = replace(request_for(binding, sequence), mode="integrated")
        soc.install_request(request, cancel=stop)
        if stop_before_publish:
            with pytest.raises(Cancelled):
                soc.start_readout(30, 0, [], [])
        else:
            soc.start_readout(30, 0, [], [])
            assert soc.poll_data() == [(30, ([], {}))]
        assert raw_clock == pytest.approx([0.1])
        # Required raw's 40 ms is wall time, not part of the paced interval.
        assert sim_clock.now() == pytest.approx(0.14 if stop_before_publish else 0.24)
        soc.release_request()
    (outcome,) = outcomes
    assert outcome.materialize_wall_s == pytest.approx(0.04)


def test_physical_target_scales_with_reps_and_time_scale(clock: Clock):
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        lambda _: RoundSignals(()),
        backend_version="test",
        seed=1,
        timing=SimulationTiming(time_scale=0.5),
    )
    with binding.acquire() as sequence:
        request = request_for(binding, sequence)
        binding.sample_round(request, 0)
        binding.sample_round(replace(request, reps=100, loop_dims=(100, 3)), 1)
        assert clock.waits == pytest.approx([0.1, 1.0])


def test_each_round_includes_snapshot_time_and_only_waits_for_remainder(clock: Clock):
    durations = iter((0.05, 0.3, 0.0))
    result = RoundSignals(())

    def snapshot() -> EnvironmentSnapshot:
        clock.now += 0.02
        return EnvironmentSnapshot("synthetic", "test", ())

    def execute(_request) -> RoundSignals:
        clock.now += next(durations)
        return result

    binding = SimulationBinding(
        snapshot,
        execute,
        backend_version="test",
        seed=1,
        timing=SimulationTiming(time_scale=1),
    )
    with binding.acquire() as sequence:
        request = request_for(binding, sequence)
        completed: list[float] = []
        for index in range(3):
            assert binding.sample_round(request, index) is result
            completed.append(clock.now)
        assert clock.waits == pytest.approx([0.13, 0.18])
        assert completed == pytest.approx([0.2, 0.52, 0.72])
        assert [r.index for r in binding.rounds] == [0, 1, 2]


@pytest.mark.parametrize("adc_length, expected", [(4.0, 180e-6), (12.0, 200e-6)])
def test_compiled_timeline_includes_readout_delays_and_per_point_relaxation(
    clock: Clock,
    adc_length: float,
    expected: float,
):
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        lambda _: RoundSignals(()),
        backend_version="test",
        timing=SimulationTiming(time_scale=1),
    )
    program = compile_modules(
        load_soccfg(),
        modules=[
            PulseReadoutCfg(
                gen_ch=0,
                ro_ch=0,
                nqz=1,
                freq=100,
                gain=0.1,
                waveform=ConstWaveformCfg(length=2),
                pre_delay=3,
                post_delay=5,
                ro_length=adc_length,
            ).build("readout")
        ],
        reps=10,
        initial_delay=0,
        relax_delay=8,
    )
    with binding.acquire() as sequence:
        binding.sample_round(
            build_compiled_request(
                program, "decimated", binding, sequence, routes=((0, 0),)
            ),
            0,
        )
        # Generator completion is 3 + 2 + 5 = 10 us, independent of the ADC.
        # Shot closure waits max(10, adc_length), then relaxes 8 us: 18/20 us.
        # Ten repetitions give 180/200 us; allow 10 ns rounding per repetition.
        assert clock.waits == pytest.approx([expected], abs=100e-9)


def test_stop_during_wait_returns_at_next_checkpoint(
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
):
    cancel = Event()

    def stop_on_sleep(duration: float) -> None:
        clock.sleep(duration)
        cancel.set()

    monkeypatch.setattr(time, "sleep", stop_on_sleep)
    result = RoundSignals(())
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        lambda _: result,
        backend_version="test",
        timing=SimulationTiming(time_scale=1),
    )
    with binding.acquire() as sequence:
        assert (
            binding.sample_round(request_for(binding, sequence), 0, cancel=cancel)
            is result
        )
        assert cancel.is_set()
        assert len(clock.waits) == 1
        assert 0 < clock.waits[0] <= 0.01


def test_decimated_stop_interrupts_wait_and_keeps_completed_trace(
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
):
    cancel = Event()

    def stop_on_sleep(duration: float) -> None:
        clock.sleep(duration)
        cancel.set()

    monkeypatch.setattr(time, "sleep", stop_on_sleep)
    env = white_noise(load_soccfg(), std_adc=0, seed=1, routes=((0, 0),))
    binding = SimulationBinding(
        env.soc.binding.capture_snapshot,
        env.soc.binding.execute,
        backend_version="synthetic",
        seed=1,
        timing=SimulationTiming(time_scale=1),
    )
    soc = SimulationSoc(env.soccfg, binding, routes=((0, 0),))
    program = compile_modules(
        env.soccfg,
        modules=[
            PulseReadoutCfg(
                gen_ch=0,
                ro_ch=0,
                nqz=1,
                freq=100,
                gain=0.1,
                waveform=ConstWaveformCfg(length=0.2),
                ro_length=0.2,
            ).build("readout")
        ],
        reps=1,
        relax_delay=50_000,
    )
    try:
        data = program.acquire_decimated(
            soc,
            cancel_flag=cancel,
            progress=False,
            rounds=3,
        )
        assert data is not None
        assert np.isfinite(data).all()
        assert len(binding.rounds) == 1
        assert len(clock.waits) == 1
        assert 0 < clock.waits[0] <= 0.01
        # Decimated acquisition still keeps the completed trace of that round.
        assert program.rounds_buf is not None and len(program.rounds_buf) == 1
    finally:
        env.devices.close_all_devices()


def test_zero_scale_never_sleeps_or_reads_clock(monkeypatch: pytest.MonkeyPatch):
    def forbidden(*_args):
        pytest.fail("zero pacing must not read the clock or sleep")

    monkeypatch.setattr(time, "monotonic", forbidden)
    monkeypatch.setattr(time, "sleep", forbidden)
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        lambda _: RoundSignals(()),
        backend_version="test",
        timing=SimulationTiming(time_scale=0),
    )
    with binding.acquire() as sequence:
        binding.sample_round(request_for(binding, sequence), 0)


def test_backend_failure_propagates_without_waiting(clock: Clock):
    def fail(_request):
        raise RuntimeError("backend failed")

    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        fail,
        backend_version="test",
        timing=SimulationTiming(time_scale=1),
    )
    with binding.acquire() as sequence:
        with pytest.raises(RuntimeError, match="backend failed"):
            binding.sample_round(request_for(binding, sequence), 0)
        assert clock.waits == []


@pytest.mark.parametrize("scale", [-0.1, float("nan"), float("inf")])
def test_binding_rejects_invalid_time_scale(scale: float):
    with pytest.raises(ValueError, match="time_scale"):
        SimulationBinding(
            lambda: EnvironmentSnapshot("synthetic", "test", ()),
            lambda _: RoundSignals(()),
            backend_version="test",
            timing=SimulationTiming(time_scale=scale),
        )
