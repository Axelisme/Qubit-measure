"""Emission order and fail-fast capability checks at public acquisition."""

import numpy as np
import pytest
from qick.asm_v2 import AsmInst, QickParam
from zcu_tools.program.v2 import TimelineBuilder, TimelineProgramV2
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import SimulationSoc
from zcu_tools.simulate.boundary import ChannelSignals, RoundSignals
from zcu_tools.simulators.environment import white_noise

from tests.program._profiles import TPROC_MHZ, load_soccfg
from tests.program._timeline import compile_modules
from tests.program.v2.simulation.support import raw_of, request_of
from tests.program.v2.simulation.time_observations import times_us


def test_offline_board_declares_mock_identity():
    env = white_noise(load_soccfg(), std_adc=0, seed=None, routes=((0, 0),))
    assert env.soc.is_mock is True


@pytest.mark.parametrize(
    "routes",
    [
        [[0, 0]],
        [(0, 0)],
        ([0, 0],),
        ((0,),),
        ((0, 0, 0),),
        ((0.0, 0),),
        ((0, 0.0),),
        (("0", 0),),
        (0, 0),
        None,
    ],
)
def test_soc_rejects_routes_outside_tuple_contract(routes):
    env = white_noise(load_soccfg(), std_adc=0, seed=None, routes=((0, 0),))
    try:
        with pytest.raises(TypeError, match=r"routes.*tuple.*int.*int"):
            SimulationSoc(env.soccfg, env.soc.binding, routes=routes)
    finally:
        env.devices.close_all_devices()


class RawProgram(TimelineProgramV2):
    """Emit a supported raw NOP after the native module body."""

    def __init__(self, soccfg, modules):
        self.modules = modules
        super().__init__(soccfg)

    def _initialize(self, cfg):
        for module in self.modules:
            self.declare(module)

    def _body(self, cfg):
        for module in self.modules:
            self.emit(module)
        self.delay_by_timeline()
        self.asm_inst({"CMD": "NOP"})


class RawMakeProgram(RawProgram):
    """Hardware compilation hook adding instructions outside the Modules."""

    def make_program(self):
        super().make_program()
        self.asm_inst({"CMD": "NOP"})


class RawCleanupProgram(RawProgram):
    """Hardware cleanup hook adding instructions outside the Modules."""

    def _cleanup(self, cfg):
        self.asm_inst({"CMD": "NOP"})


@pytest.mark.parametrize("program_type", [RawProgram, RawCleanupProgram])
@pytest.mark.parametrize("method", ["acquire", "acquire_decimated"])
def test_supported_raw_effects_acquire(program_type, method):
    env = white_noise(load_soccfg(), std_adc=0, seed=None, routes=((0, 0),))
    prog = program_type(env.soccfg, modules=[readout("readout")])
    result = getattr(prog, method)(env.soc, progress=False)
    request = request_of(env)
    samples = request.readouts[0].samples
    assert result[0].shape == ((1, 2) if method == "acquire" else (samples, 2))
    np.testing.assert_array_equal(result[0], 0)
    np.testing.assert_array_equal(raw_of(prog)[0], 0)
    assert [event.source for event in request.materialize_point(0).events] == [
        "readout"
    ]
    assert len(env.soc.binding.rounds) == 1


@pytest.mark.parametrize("method", ["acquire", "acquire_decimated"])
def test_raw_content_after_terminal_jump_rejected_before_backend(method):
    env = white_noise(load_soccfg(), std_adc=0, seed=None, routes=((0, 0),))
    prog = RawMakeProgram(env.soccfg, modules=[readout("readout")])
    with pytest.raises(ValueError, match=r"JumpInst.*preopt"):
        getattr(prog, method)(env.soc, progress=False)
    assert not env.soc.binding.rounds


def test_raw_loop_nop_preserves_sweep_readouts():
    env = white_noise(load_soccfg(), std_adc=0, seed=None, routes=((0, 0),))
    module = readout("readout")

    class Program(TimelineProgramV2):
        def _initialize(self, cfg):
            self.add_loop("axis", 2)
            self.declare(module)
            self.append_loop_after("axis", AsmInst(inst={"CMD": "NOP"}, addr_inc=1))

        def _body(self, cfg):
            self.emit(module)
            self.delay_by_timeline()

    prog = Program(env.soccfg)
    result = prog.acquire(env.soc, progress=False)
    assert result[0].shape == (1, 2, 2)
    np.testing.assert_array_equal(result[0], 0)
    np.testing.assert_array_equal(raw_of(prog)[0], 0)
    request = request_of(env)
    assert request.point_dims == (2,)
    assert [
        [event.source for event in request.materialize_point(point).events]
        for point in range(2)
    ] == [["readout"], ["readout"]]
    assert len(env.soc.binding.rounds) == 1


def test_unwired_generator_pulse_is_not_silently_accepted():
    env = white_noise(load_soccfg(n_gens=2), std_adc=0, routes=((0, 0),), seed=None)
    drive = PulseCfg(
        ch=1, nqz=1, freq=50, gain=0.2, waveform=ConstWaveformCfg(length=0.1)
    ).build("unwired_drive")
    prog = compile_modules(env.soccfg, modules=[drive, readout("readout")])
    with pytest.raises(ValueError, match="unwired_drive.*1.*bound"):
        prog.acquire(env.soc, progress=False)
    assert not env.soc.binding.rounds


def readout(name):
    return PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=100,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.1),
        ro_length=0.1,
    ).build(name)


def test_swept_trigger_uses_start_and_truncated_loop_step_not_pointwise_rounding():
    env = white_noise(load_soccfg(), std_adc=0, seed=None, routes=((0, 0),))
    cfg = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=100,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.1),
        ro_length=0.1,
        trig_offset=QickParam(0, {"axis": 0.007}),
    )
    prog = compile_modules(
        env.soccfg, modules=[cfg.build("readout")], sweep=[("axis", 3)]
    )
    prog.acquire(env.soc, progress=False)
    request = request_of(env)
    assert [
        times_us(request.time_base, t.readouts[0].trigger_ticks)[0]
        for t in (
            request.materialize_point(p)
            for p in range(int(np.prod(request.point_dims)))
        )
    ] == pytest.approx(
        [i * int(prog.us2cycles(0.007) / 2) / TPROC_MHZ for i in range(3)]
    )


def test_join_emits_interleaved_read_order_and_companion_raw_from_same_realization():
    env = white_noise(load_soccfg(), std_adc=0, seed=None, routes=((0, 0),))
    builder = TimelineBuilder(env.soccfg, reps=2)
    builder.fork("default", into="middle")
    builder.emit(readout("first"))
    builder.timeline_inc(0.2, timeline="middle")
    builder.emit(readout("second"), timeline="middle")
    builder.timeline_inc(0.3)
    builder.emit(readout("third"))
    builder.join("default", "middle", into="default")
    builder.delay_by_timeline()
    prog = builder.build()
    seen = []

    def execute(request):
        seen.append(request)
        samples = request.acquire.readouts[0].samples
        traces = np.empty((2, 3, samples, 2))
        for execution in range(2):
            for read in range(3):
                traces[execution, read] = [
                    10 * request.index + 3 * execution + read,
                    -read,
                ]
        return RoundSignals((ChannelSignals(0, traces),))

    env.soc.binding.execute = execute
    acquired = prog.acquire_decimated(
        env.soc,
        progress=False,
        rounds=2,
    )
    assert acquired is not None
    traces = acquired[0]
    request = seen[0].acquire
    assert [e.source for e in request.materialize_point(0).events] == [
        "first",
        "second",
        "third",
    ]
    assert np.all(
        np.diff(
            times_us(
                request.time_base,
                request.materialize_point(0).readouts[0].trigger_ticks,
            )
        )
        > 0
    )
    assert len(seen) == 2
    assert traces.shape == (2, 3, request.readouts[0].samples, 2)
    np.testing.assert_array_equal(traces[:, :, 0, 0], [[5, 6, 7], [8, 9, 10]])
    raw = raw_of(prog)[0]
    np.testing.assert_array_equal(
        raw[..., 0],
        np.array([[10, 11, 12], [13, 14, 15]]) * request.readouts[0].samples,
    )
