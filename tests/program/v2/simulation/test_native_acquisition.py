"""Native QICK acquisition at the compiled request and SoC transport seams."""

from dataclasses import replace
from math import prod

import numpy as np
import pytest
from numpy.typing import NDArray
from qick.asm_v2 import AveragerProgramV2, Pulse, QickSweep1D
from zcu_tools.program.v2 import TimelineProgramV2
from zcu_tools.program.v2.simulation import (
    IntegratedRound,
    SimulationAcquireMixin,
    SimulationBinding,
    SimulationCallbacks,
    SimulationSoc,
)
from zcu_tools.simulate.boundary import (
    ChannelSignals,
    ChannelStatistics,
    EnvironmentSnapshot,
    RoundRequest,
    RoundSignals,
    RoundStatistics,
    SamplingIdentity,
)

from tests.program._acquisition_soc import AcquisitionSoc
from tests.program._profiles import load_soccfg


class ReadoutProgram(AveragerProgramV2):
    """Use only QICK declarations, timing, and acquisition options."""

    body_calls = 0

    def _initialize(self, cfg):
        self.declare_gen(ch=0, nqz=1)
        self.declare_readout(ch=0, length=self.cycles2us(8, ro_ch=0))
        self.add_readoutconfig(ch=0, name="adc", freq=cfg["freq"], gen_ch=0)
        self.send_readoutconfig(ch=0, name="adc", t=0)
        self.add_pulse(
            ch=0,
            name="readout",
            ro_ch=0,
            style="const",
            freq=cfg["freq"],
            phase=0,
            gain=0.25,
            length=0.125,
        )

    def _body(self, cfg):
        self.body_calls += 1
        self.pulse(ch=0, name="readout", t=0)
        # QICK 0.2.436's pulse signature infers integer t; its native Pulse
        # macro implements "auto" placement.
        self.append_macro(Pulse(ch=0, name="readout", t="auto", tag="auto"))
        self.delay_auto(1, tag="after_pulses")
        self.wait_auto(gens=False, ros=False)  # QICK emits no instruction.
        self.trigger(ros=[0], t=1, tag="adc_trigger")


class SimReadoutProgram(SimulationAcquireMixin, ReadoutProgram):
    """The same QICK sequence, with simulation opt-in only."""


class SweepDefinition(AveragerProgramV2):
    def _initialize(self, cfg):
        self.add_loop("frequency", 3)
        self.add_loop("timing", 2)
        freq = QickSweep1D("frequency", 99.9, 100.2)
        self.declare_gen(ch=0, nqz=1)
        self.declare_readout(ch=0, length=self.cycles2us(8, ro_ch=0))
        self.add_readoutconfig(ch=0, name="adc", freq=freq, gen_ch=0)
        self.add_pulse(
            ch=0,
            name="readout",
            ro_ch=0,
            style="const",
            freq=freq,
            phase=35,
            gain=0.25,
            length=0.125,
        )

    def _body(self, cfg):
        self.send_readoutconfig(ch=0, name="adc", t=0)
        self.pulse(ch=0, name="readout", t=0)
        self.delay(QickSweep1D("timing", 0.2, 0.35), tag="swept_delay")
        self.trigger(ros=[0], t=0)


class NativeSweep(SimulationAcquireMixin, SweepDefinition):
    """Use the common sweep definition with native QICK lowering."""


class RepoSweep(SweepDefinition, TimelineProgramV2):
    """Use the same author hooks with the repo IR compiler."""


def sweep_traces(request: RoundRequest) -> RoundSignals:
    acquire = request.acquire
    (window,) = acquire.readouts
    signals = np.zeros((prod(acquire.loop_dims), window.reads, window.samples, 2))
    return RoundSignals((ChannelSignals(window.channel, signals),))


@pytest.mark.parametrize("reps_innermost", [False, True])
def test_native_and_repo_use_the_same_resolved_sweep(reps_innermost):
    soccfg = load_soccfg()
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        sweep_traces,
        backend_version="test",
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0),))
    native = NativeSweep(soccfg, 4, 0.25, reps_innermost=reps_innermost)
    repo = RepoSweep(soccfg, reps=4, relax_delay=0.25, reps_innermost=reps_innermost)
    native.acquire_decimated(soc, progress=False, remove_offset=False)
    request = binding.last_request
    repo.acquire_decimated(soc, progress=False, remove_offset=False)
    expected = binding.last_request
    assert request is not None and expected is not None
    assert request.point_names == expected.point_names == ("frequency", "timing")
    assert request.point_dims == expected.point_dims == (3, 2)
    assert request.reps == expected.reps == 4
    assert request.avg_level == expected.avg_level == (2 if reps_innermost else 0)
    layout = (3, 2, 4) if reps_innermost else (4, 3, 2)
    assert request.loop_dims == expected.loop_dims == layout
    assert request.time_base == expected.time_base
    assert request.relax_delay_ticks == expected.relax_delay_ticks
    frequency = np.asarray(native.get_pulse_param("readout", "freq", as_array=True))
    delay = np.asarray(native.get_time_param("swept_delay", "t", as_array=True))
    for i, (f, t) in enumerate(np.ndindex(3, 2)):
        point = request.materialize_point(i)
        repo_point = expected.materialize_point(i)
        assert point.duration_ticks == repo_point.duration_ticks
        assert point.readouts == repo_point.readouts
        (event,) = point.events
        (repo_event,) = repo_point.events
        assert replace(event, source="") == replace(repo_event, source="")
        assert event.frequency_mhz == pytest.approx(frequency[f], abs=1e-9)
        (window,) = point.readouts
        assert window.frequency_mhz == pytest.approx([frequency[f]], abs=1e-9)
        assert point.time_base.ns(window.trigger_ticks[0]) == pytest.approx(
            1000 * delay[t]
        )


class RawReadoutProgram(SimulationAcquireMixin, AveragerProgramV2):
    def _initialize(self, cfg):
        self.declare_gen(ch=0, nqz=1)
        for adc, samples in ((1, 16), (0, 8)):
            self.declare_readout(ch=adc, length=self.cycles2us(samples, ro_ch=adc))
            self.add_readoutconfig(ch=adc, name=f"adc{adc}", freq=100, gen_ch=0)
            self.send_readoutconfig(ch=adc, name=f"adc{adc}", t=0)

    def _body(self, cfg):
        self.trigger(ros=[1, 0], t=1)


def test_native_raw_is_last_completed_round_and_threshold_uses_fresh_shots():
    offsets = iter((-3, 1, 2, -1))
    draws: list[int] = []
    normalized_shots = np.array([[3, -2], [4, -1], [5, 1], [6, 2]])

    def shots(adc: int, samples: int, offset: int) -> NDArray[np.int64]:
        iq = np.asarray(normalized_shots + [10 * adc, 2 * adc + offset], dtype=np.int64)
        return (iq * samples)[:, None, :]

    def execute(request: RoundRequest) -> IntegratedRound:
        acquire = request.acquire
        offset = next(offsets)
        raw = {w.channel: shots(w.channel, w.samples, offset) for w in acquire.readouts}

        class Shots:
            def materialize(self, reps, avg_level):
                draws.append(offset)
                return raw

        return IntegratedRound(
            RoundStatistics(
                np.array([acquire.reps]),
                tuple(
                    ChannelStatistics(
                        adc,
                        raw[adc].sum(axis=0, dtype=float),
                        raw[adc].mean(axis=0)[:, None, :],
                        np.zeros((2, 2)),
                    )
                    for adc in (0, 1)
                ),
                SamplingIdentity(
                    acquire.root_seed, (acquire.sequence, request.index, 1)
                ),
            ),
            Shots(),
        )

    soccfg = load_soccfg(n_readouts=2)
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        execute,
        backend_version="test",
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0), (0, 1)))
    prog = RawReadoutProgram(soccfg, 4, 0.25)
    options = dict(rounds=2, progress=False, remove_offset=False)
    np.testing.assert_array_equal(
        prog.acquire(soc, **options), [[[14.5, 1]], [[4.5, -1]]]
    )
    assert draws == []

    def check_raw(last_offset: int) -> None:
        raw = prog.get_raw()
        assert raw is not None
        for sums, (adc, samples) in zip(raw, ((1, 16), (0, 8)), strict=True):
            assert sums.dtype == np.int64
            assert sums.shape == (4, 1, 2)
            np.testing.assert_array_equal(sums, shots(adc, samples, last_offset))

    check_raw(1)
    check_raw(1)
    assert draws == [1]

    classified = prog.acquire(soc, threshold=0.5, angle=np.pi / 2, **options)
    np.testing.assert_array_equal(classified, [[[0.75, 0]], [[0.5, 0]]])
    check_raw(-1)
    assert draws == [1, 2, -1]


class UnusedRawShots:
    def materialize(self, reps: int, avg_level: int) -> dict[int, np.ndarray]:
        raise AssertionError(
            "the backend provided integrated statistics, not raw shots"
        )


def synthetic_round(request: RoundRequest) -> IntegratedRound | RoundSignals:
    acquire = request.acquire
    (window,) = acquire.readouts
    iq = np.array([2.0 + 2 * request.index, -3.0])
    if acquire.mode == "decimated":
        trace = np.arange(window.samples, dtype=np.float64)[:, None] + iq
        signals = np.broadcast_to(trace, (acquire.reps, 1, window.samples, 2))
        return RoundSignals((ChannelSignals(window.channel, signals),))
    per_shot = iq * window.samples
    return IntegratedRound(
        RoundStatistics(
            np.array([acquire.reps]),
            (
                ChannelStatistics(
                    0,
                    per_shot[None] * acquire.reps,
                    per_shot[None, None],
                    np.zeros((2, 2)),
                ),
            ),
            SamplingIdentity(acquire.root_seed, (acquire.sequence, request.index, 1)),
        ),
        UnusedRawShots(),
    )


@pytest.mark.parametrize("mode", ["integrated", "decimated"])
def test_native_acquire_uses_compiled_timing_and_delivers_round_data(mode):
    soccfg = load_soccfg()
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        synthetic_round,
        backend_version="test",
        seed=7,
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0),))
    prog = SimReadoutProgram(soccfg, 1, 0.25, cfg={"freq": 100.0})

    if mode == "integrated":
        acquired = prog.acquire(soc, 2, progress=False, remove_offset=False)
        np.testing.assert_array_equal(acquired, [[[3.0, -3.0]]])
    else:
        acquired = prog.acquire_decimated(soc, 2, progress=False, remove_offset=False)
        np.testing.assert_array_equal(acquired, [np.arange(8)[:, None] + [3.0, -3.0]])

    request = binding.last_request
    assert request is not None
    assert request.mode == mode
    assert request.loop_dims == (1,)
    assert request.point_dims == ()
    assert [round_.index for round_ in binding.rounds] == [0, 1]
    point = request.materialize_point(0)
    assert len(point.events) == 2
    assert point.time_base.ns(point.events[1].start_ticks) == pytest.approx(
        1000 * prog.get_time_param("auto", "t")
    )
    assert point.time_base.ns(point.events[1].duration_ticks) == pytest.approx(
        1000 * prog.get_pulse_param("readout", "length")
    )
    (readout,) = point.readouts
    assert readout.samples == 8
    assert (readout.channel, readout.gen_ch) == (0, 0)
    assert point.time_base.ns(readout.trigger_ticks[0]) == pytest.approx(
        1000
        * (
            prog.get_time_param("after_pulses", "t")
            + prog.get_time_param("adc_trigger", "t")
        )
    )
    assert prog.body_calls == 1


@pytest.mark.parametrize(
    ("mode", "positional"),
    [
        ("acquire", (1, True, "internal", None, None, False, False, True)),
        ("acquire_decimated", (1, True, "internal", False, False, True)),
    ],
)
def test_native_stepping_is_rejected_without_admitting_an_acquire(mode, positional):
    soccfg = load_soccfg()
    begins = []
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        synthetic_round,
        backend_version="test",
        callbacks=SimulationCallbacks(on_begin=lambda: begins.append("begin")),
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0),))
    prog = SimReadoutProgram(soccfg, 1, 0.25, cfg={"freq": 100.0})
    acquire = getattr(prog, mode)
    acquire(soc, progress=False, remove_offset=False)
    rounds = prog.get_rounds()
    (previous,) = binding.rounds

    with pytest.raises(ValueError, match="step_rounds=True"):
        acquire(soc, *positional)
    with pytest.raises(ValueError, match="step_rounds=True"):
        acquire(soc, progress=False, step_rounds=True)

    assert begins == ["begin"]
    assert len(binding.rounds) == 1 and binding.rounds[0] is previous
    np.testing.assert_array_equal(prog.get_rounds(), rounds)
    acquire(soc, progress=False, remove_offset=False)
    (current,) = binding.rounds
    assert current.acquire.sequence == previous.acquire.sequence + 1


class StaticReadoutProgram(SimulationAcquireMixin, AveragerProgramV2):
    def _initialize(self, cfg):
        self.declare_readout(ch=0, length=self.cycles2us(8, ro_ch=0), freq=101.23)

    def _body(self, cfg):
        self.trigger(ros=[0], t=1)


def test_native_static_readout_uses_explicit_wiring_without_declared_generator():
    soccfg = load_soccfg()
    soccfg["readouts"][0].pop("tproc_ctrl")
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        synthetic_round,
        backend_version="test",
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0),))
    prog = StaticReadoutProgram(soccfg, 1, 0.25)
    board = RecordingSoc(soccfg.get_cfg())
    prog.config_readouts(board)
    (config,) = board.readout_configs

    traces = prog.acquire_decimated(soc, progress=False, remove_offset=False)

    np.testing.assert_array_equal(traces, [np.arange(8)[:, None] + [2.0, -3.0]])
    request = binding.last_request
    assert request is not None
    (window,) = request.materialize_point(0).readouts
    assert window.gen_ch == 0
    assert window.frequency_mhz == (config["f_rounded"],)
    assert window.phase_deg == (0.0,)


class RecordingSoc(AcquisitionSoc):
    """Record calls at the ordinary QICK transport seam without a board."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.readout_configs: list[dict[str, float]] = []

    def configure_readout(self, ch, config):
        self.readout_configs.append(config.copy())

    def start_readout(self, *args, **kwargs):
        self.calls.append(("start_readout", args, kwargs))
        super().start_readout(*args, **kwargs)

    def poll_data(self, *args, **kwargs):
        self.calls.append(("poll_data", args, kwargs))
        return super().poll_data(*args, **kwargs)

    def start_tproc(self, *args, **kwargs):
        self.calls.append(("start_tproc", args, kwargs))

    def get_decimated(self, *args, **kwargs):
        self.calls.append(("get_decimated", args, kwargs))
        return super().get_decimated(*args, **kwargs)


def test_mixin_preserves_native_asm_binary_and_hardware_acquisition():
    soccfg = load_soccfg()
    native = ReadoutProgram(soccfg, 1, 0.25, cfg={"freq": 100.0})
    mixed = SimReadoutProgram(soccfg, 1, 0.25, cfg={"freq": 100.0})
    assert mixed.asm() == native.asm()
    for memory in ("pmem", "wmem", "dmem"):
        np.testing.assert_array_equal(mixed.binprog[memory], native.binprog[memory])

    native_soc, mixed_soc = (RecordingSoc(soccfg.get_cfg()) for _ in range(2))
    np.testing.assert_array_equal(
        mixed.acquire(mixed_soc, 2, progress=False),
        native.acquire(native_soc, 2, progress=False),
    )
    np.testing.assert_array_equal(
        mixed.acquire_decimated(mixed_soc, 2, progress=False),
        native.acquire_decimated(native_soc, 2, progress=False),
    )
    assert mixed_soc.calls == native_soc.calls
