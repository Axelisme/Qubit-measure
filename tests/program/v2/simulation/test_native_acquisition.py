"""Native QICK acquisition at the compiled request and SoC transport seams."""

import numpy as np
import pytest
from qick.asm_v2 import AveragerProgramV2, Pulse
from zcu_tools.program.v2.simulation import (
    IntegratedRound,
    SimulationAcquireMixin,
    SimulationBinding,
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


def test_native_decimated_rejects_positional_stepping():
    soccfg = load_soccfg()
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        synthetic_round,
        backend_version="test",
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0),))
    prog = SimReadoutProgram(soccfg, 1, 0.25, cfg={"freq": 100.0})
    positional = (1, True, "internal", False, False, True)

    with pytest.raises(ValueError, match="step_rounds=True"):
        prog.acquire_decimated(soc, *positional)

    assert not binding.rounds


class RecordingSoc(AcquisitionSoc):
    """Record calls at the ordinary QICK transport seam without a board."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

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
