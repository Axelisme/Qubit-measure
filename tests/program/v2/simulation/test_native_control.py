"""Native named forward control at the simulation acquisition boundary."""

from math import prod

import numpy as np
import pytest
from qick.asm_v2 import AveragerProgramV2
from zcu_tools.program.v2.simulation import (
    SimulationAcquireMixin,
    SimulationBinding,
    SimulationSoc,
    SimulationTiming,
)
from zcu_tools.simulate.boundary import (
    ChannelSignals,
    EnvironmentSnapshot,
    RoundRequest,
    RoundSignals,
)
from zcu_tools.utils.clock import ExperimentClock

from tests.program._profiles import load_soccfg


class ForwardProgram(AveragerProgramV2):
    def _initialize(self, cfg):
        self.add_loop("point", 2)
        self.declare_gen(ch=0, nqz=1)
        self.declare_readout(ch=0, length=self.cycles2us(8, ro_ch=0))
        self.add_readoutconfig(ch=0, name="adc", freq=100, gen_ch=0)
        self.send_readoutconfig(ch=0, name="adc", t=0)
        self.add_pulse(
            ch=0,
            name="drive",
            style="const",
            freq=100,
            phase=0,
            gain=0.25,
            length=0.125,
        )

    def _body(self, cfg):
        self.cond_jump("done_conditional", "point", "Z")
        self.pulse(ch=0, name="drive", t=0)
        self.delay(1)
        self.label("done_conditional")
        self.jump("done_unconditional")
        self.pulse(ch=0, name="drive", t=1)
        self.label("done_unconditional")
        self.pulse(ch=0, name="drive", t=2)
        self.trigger(ros=[0], t=3)


class SimForwardProgram(SimulationAcquireMixin, ForwardProgram):
    """Use native QICK control without rewriting the body."""


class LateSkippedPulseProgram(SimForwardProgram):
    def _body(self, cfg):
        self.jump("read")
        self.pulse(ch=0, name="drive", t=9)
        self.label("read")
        self.trigger(ros=[0], t=1)


class BareJumpProgram(SimForwardProgram):
    def _body(self, cfg):
        self.asm_inst({"CMD": "JUMP", "LABEL": "read"})
        self.pulse(ch=0, name="drive", t=0)
        self.label("read")
        self.trigger(ros=[0], t=1)


class SkippedReadProgram(SimForwardProgram):
    def _body(self, cfg):
        self.cond_jump("done", "point", "Z")
        self.trigger(ros=[0], t=1)
        self.label("done")


def zeros(request: RoundRequest) -> RoundSignals:
    acquire = request.acquire
    (window,) = acquire.readouts
    return RoundSignals(
        (ChannelSignals(0, np.zeros((prod(acquire.loop_dims), 1, window.samples, 2))),)
    )


@pytest.mark.parametrize("pmem_size", [2048, 4096], ids=["direct", "s15"])
def test_native_forward_jumps_select_pulses_and_adc_timing(pmem_size):
    soccfg = load_soccfg()
    soccfg["tprocs"][0]["pmem_size"] = pmem_size
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        zeros,
        backend_version="test",
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0),))
    native = ForwardProgram(soccfg, 2, 0.25)
    mixed = SimForwardProgram(soccfg, 2, 0.25)
    assert mixed.asm() == native.asm()
    for memory in ("pmem", "wmem", "dmem"):
        np.testing.assert_array_equal(mixed.binprog[memory], native.binprog[memory])

    mixed.acquire_decimated(soc, progress=False, remove_offset=False)

    request = binding.last_request
    assert request is not None
    point_zero, point_one = (request.materialize_point(i) for i in range(2))

    def ns(us: float) -> float:
        return 1000 * mixed.cycles2us(mixed.us2cycles(us))

    for point, pulse_ns, adc_ns in (
        (point_zero, [ns(2)], ns(3)),
        (point_one, [0, ns(1) + ns(2)], ns(1) + ns(3)),
    ):
        assert [
            point.time_base.ns(event.start_ticks) for event in point.events
        ] == pytest.approx(pulse_ns)
        (readout,) = point.readouts
        assert (readout.channel, readout.samples) == (0, 8)
        assert point.time_base.ns(readout.trigger_ticks[0]) == pytest.approx(adc_ns)


@pytest.mark.parametrize("final_delay", [0, 0.253])
def test_native_round_keeps_compiled_tail_for_skipped_late_pulse(final_delay):
    soccfg = load_soccfg()
    clock = ExperimentClock(monotonic=lambda: 0.0)
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        zeros,
        backend_version="test",
        timing=SimulationTiming(clock=clock),
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0),))
    prog = LateSkippedPulseProgram(soccfg, 2, final_delay, initial_delay=0)
    # No body delay executes. QICK quantizes the final reference advance from
    # the schedule including the skipped pulse.
    tail = [
        int(str(inst["LIT"])[1:])
        for inst in prog.prog_list
        if inst["CMD"] == "TIME" and inst["C_OP"] == "inc_ref"
    ][-1]

    prog.acquire_decimated(soc, progress=False, remove_offset=False)

    request = binding.last_request
    assert request is not None
    expected_ticks = tail * request.time_base.period_ticks(prog.tproccfg["f_time"])
    for index in range(prod(request.point_dims)):
        point = request.materialize_point(index)
        assert not point.events
        assert point.duration_ticks + request.relax_delay_ticks == expected_ticks
    round_ticks = expected_ticks * prod(request.loop_dims)
    assert clock.now() == pytest.approx(request.time_base.seconds(round_ticks))


class EmptyShotProgram(SimulationAcquireMixin, AveragerProgramV2):
    def _initialize(self, cfg):
        pass

    def _body(self, cfg):
        pass


def test_native_compiled_tail_without_outputs_does_not_add_relaxation():
    soccfg = load_soccfg(n_gens=0, n_readouts=0)
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        lambda _: RoundSignals(()),
        backend_version="test",
    )
    soc = SimulationSoc(soccfg, binding, routes=())
    prog = EmptyShotProgram(soccfg, 2, 0.253, initial_delay=0)
    assert not any(
        inst["CMD"] == "TIME" and inst["C_OP"] == "inc_ref" for inst in prog.prog_list
    )

    prog.acquire_decimated(soc, progress=False)

    request = binding.last_request
    assert request is not None
    assert request.materialize_point(0).duration_ticks + request.relax_delay_ticks == 0


@pytest.mark.parametrize(
    ("program", "error"),
    [
        pytest.param(
            BareJumpProgram,
            r"JumpInst .*unsupported instruction effect",
            id="bare-jump",
        ),
        pytest.param(
            SkippedReadProgram, "ADC 0: static=1, actual=0", id="skipped-read"
        ),
    ],
)
def test_native_control_rejects_invalid_paths_before_backend(program, error):
    def unexpected(request: RoundRequest) -> RoundSignals:
        pytest.fail("the backend must not run for an invalid control path")

    soccfg = load_soccfg()
    soccfg["tprocs"][0]["pmem_size"] = 2048
    binding = SimulationBinding(
        lambda: EnvironmentSnapshot("synthetic", "test", ()),
        unexpected,
        backend_version="test",
    )
    soc = SimulationSoc(soccfg, binding, routes=((0, 0),))
    prog = program(soccfg, 2, 0.25)

    with pytest.raises(ValueError, match=error):
        prog.acquire_decimated(soc, progress=False)

    assert binding.last_request is None
