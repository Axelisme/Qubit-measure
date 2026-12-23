"""One Program's repeated acquisitions share controls until its inputs change."""

import gc
import weakref
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from threading import Event

import numpy as np
import pytest
from qick.asm_v2 import AveragerProgramV2, QickSweep1D
from qick.qick_asm import AbsQickProgram
from zcu_tools.program.v2 import TimelineBuilder
from zcu_tools.program.v2.modules.computed_pulse import ComputedPulse
from zcu_tools.program.v2.modules.dmem import LoadValue
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import SimulationAcquireMixin
from zcu_tools.program.v2.simulation.compiled import build_compiled_request
from zcu_tools.simulate.boundary import AcquireRequest
from zcu_tools.simulators.environment import SimulationEnvironment, white_noise

from tests.program._profiles import load_soccfg
from tests.program._timeline import compile_modules
from tests.program.v2._mux_support import mux_soccfg, native_mux
from tests.program.v2.simulation._compiled_support import program
from tests.program.v2.simulation.support import raw_of, request_of

type Setup = tuple[SimulationAcquireMixin, SimulationEnvironment]


def content(value: object) -> object:
    """Expand request records and arrays into values comparable with ==."""
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tolist()
    if is_dataclass(value):
        return [(f.name, content(getattr(value, f.name))) for f in fields(value)]
    if isinstance(value, tuple):
        return [content(item) for item in value]
    return value


def acquired(prog, env: SimulationEnvironment, *, traces=False) -> AcquireRequest:
    """Acquire once and return the numeric request the environment received."""
    acquire = prog.acquire_decimated if traces else prog.acquire
    acquire(env.soc, progress=False)
    return request_of(env)


def decoded(prog, env: SimulationEnvironment, like: AcquireRequest) -> AcquireRequest:
    """Decode the current Program from scratch under the same identity."""
    return build_compiled_request(
        prog, like.mode, env.soc.binding, like.sequence, routes=env.soc.routes
    )


def played(request: AcquireRequest) -> object:
    """Return every request value except its sampling identity."""
    identity = {"root_seed", "sequence", "rng_version"}
    return [
        content(getattr(request, f.name))
        for f in fields(request)
        if f.name not in identity
    ]


def shares_controls(first: AcquireRequest, second: AcquireRequest) -> bool:
    return np.shares_memory(
        first.templates[0].duration_ticks, second.templates[0].duration_ticks
    )


def discard_compile(prog: AbsQickProgram) -> None:
    """Make the next acquire compile again, as QICK does without a binary."""
    prog.binprog = None


def play(prog) -> None:
    prog.pulse(0, "p", t=0)


def swept_envelope() -> Setup:
    """Play an envelope, with a swept ADC frequency on its own register words."""

    def initialize(prog):
        prog.add_loop("point", 3)
        prog.add_envelope(0, "shape", idata=np.full(48, 8000.0))
        prog.add_pulse(
            0, "shaped", style="arb", envelope="shape", freq=100, phase=0, gain=0.5
        )
        prog.add_readoutconfig(
            0, "swept", freq=QickSweep1D("point", 99.0, 101.0), gen_ch=0
        )

    def body(prog):
        prog.send_readoutconfig(0, "swept", t=0)
        prog.pulse(0, "shaped", t=0)
        prog.pulse(0, "p", t=0.05)

    return program(body, initialize, config_time=None)


def memory_delay() -> Setup:
    """Delay the pulse by one DMEM word."""

    def initialize(prog):
        prog.add_reg("duration")
        prog.add_dmem([40])

    def body(prog):
        prog.read_dmem("duration", 0)
        prog.timeline_inc("duration")
        prog.pulse(0, "p", timeline="default")

    return program(body, initialize, reps=1)


def branched_sweep() -> Setup:
    """Play a second generator at one of three sweep points only."""

    def initialize(prog):
        prog.add_loop("scan", 3)
        prog.declare_gen(1, nqz=1)
        prog.add_pulse(
            1, "drive", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )

    def body(prog):
        with prog.branch(by="scan", align_timeline=False) as branch, branch.case(1):
            prog.pulse(1, "drive")
        prog.pulse(0, "p", t=0)
        prog.trigger([0], t=0)

    return program(
        body, initialize, trigger_time=None, n_readouts=2, routes=((0, 0), (1, 1))
    )


def table_selected_pulses() -> Setup:
    """Sweep a table that selects a pulse in every pass of an inner loop."""
    env = white_noise(load_soccfg(n_gens=2), std_adc=0, seed=4, routes=((0, 0), (1, 0)))
    waveform = ConstWaveformCfg(length=0.1)
    candidates = [
        PulseCfg(ch=1, nqz=1, freq=80, gain=gain, waveform=waveform)
        for gain in (0.2, 0.4)
    ]
    builder = TimelineBuilder(env.soccfg, reps=2)
    delay = builder.add_table_sweep("axis", [0.02, 0.05])
    builder.delay(delay)
    builder.emit(LoadValue("select", [1, 0], "axis", "selected"))
    with builder.repeat("repeat", 3):
        builder.emit(ComputedPulse("gate", val_reg="selected", pulses=candidates))
    builder.emit(
        PulseReadoutCfg(
            gen_ch=0,
            ro_ch=0,
            nqz=1,
            freq=100,
            gain=0.1,
            waveform=waveform,
            ro_length=0.1,
        ).build("readout")
    )
    builder.delay_by_timeline()
    return builder.build(), env


def mux_tones() -> Setup:
    """Play two tones on one mux generator into two static ADC slots."""
    env = white_noise(
        load_soccfg(n_gens=2, n_readouts=9),
        std_adc=0,
        routes=((0, 4), (0, 1)),
        seed=4,
    )
    prog = compile_modules(mux_soccfg(), modules=[native_mux().build("mux")], reps=2)
    return prog, env


class NativeReadout(SimulationAcquireMixin, AveragerProgramV2):
    """Play one pulse and read it using only QICK's own program shell."""

    def _initialize(self, cfg):
        self.declare_gen(ch=0, nqz=1)
        self.declare_readout(ch=0, length=0.1)
        self.add_readoutconfig(ch=0, name="adc", freq=100, gen_ch=0)
        self.add_pulse(
            ch=0, name="p", style="const", freq=100, phase=0, gain=0.25, length=0.1
        )

    def _body(self, cfg):
        self.send_readoutconfig(ch=0, name="adc", t=0)
        self.pulse(ch=0, name="p", t=0)
        self.trigger(ros=[0], t=0)


def native_readout() -> Setup:
    env = white_noise(load_soccfg(), std_adc=0, seed=4, routes=((0, 0),))
    return NativeReadout(env.soccfg, reps=2, final_delay=0.5), env


@pytest.mark.parametrize("traces", [False, True])
@pytest.mark.parametrize(
    "setup",
    [
        swept_envelope,
        memory_delay,
        branched_sweep,
        table_selected_pulses,
        mux_tones,
        native_readout,
    ],
)
def test_repeated_acquire_shares_read_only_controls_equal_to_a_fresh_decode(
    setup: Callable[[], Setup], traces: bool
):
    prog, env = setup()
    first, second = (acquired(prog, env, traces=traces) for _ in range(2))

    assert shares_controls(first, second)
    assert (first.sequence, second.sequence) == (0, 1)
    assert content(second) == content(decoded(prog, env, second))
    with pytest.raises(ValueError, match="read-only"):
        second.templates[0].readouts[0].trigger_ticks[0] = 0


def halve_envelope(prog) -> None:
    table = prog.envelopes[0]["envs"]
    next(iter(table.values()))["data"][:, 0] //= 2


def halve_wave_gain(prog) -> None:
    prog.waves[prog.wave2idx[prog.list_pulse_waveforms("p")[0]]].gain.start //= 2


def shorten_readout(prog) -> None:
    prog.ro_chs[0]["length"] -= 8


def lengthen_relax(prog) -> None:
    prog.relax_delay += 1


def lengthen_final_delay(prog) -> None:
    prog.final_delay += 1


def add_repetition(prog) -> None:
    prog.loop_dict["reps"] += 1
    prog.loop_dims[0] += 1


def move_average_axis(prog) -> None:
    prog.avg_level = 1


def halve_board_full_scale(prog) -> None:
    prog.soccfg["gens"][0]["maxv"] //= 2


def double_readout_clock(prog) -> None:
    prog.soccfg["readouts"][0]["f_output"] *= 2


def rebind_doubled_core_clock(prog) -> None:
    prog.tproccfg = {**prog.tproccfg, "f_time": prog.tproccfg["f_time"] * 2}


def lengthen_memory_delay(prog) -> None:
    # QICK builds the DMEM image through this method, so programs may replace it.
    prog.compile_datamem = lambda: np.array([80], dtype=np.int32)


def halve_tone_gain(prog) -> None:
    prog.gen_chs[0]["mux_tones"][1]["gain_rounded"] /= 2


def select_next_readout_image(prog) -> None:
    # Moving the reference by one ADC DDS period keeps every register word.
    parameter = prog.pulses["swept"].params["freq"]
    while parameter.raw_param is None:
        parameter = parameter.derived_param
    parameter.raw_param.offset += 2**32


def turn_static_readout_phase(prog) -> None:
    prog.ro_chs[4]["ro_config"]["phase_rounded"] += 90


def move_static_readout_frequency(prog) -> None:
    prog.ro_chs[4]["freq"] += 10


def use_opposite_downconversion(prog) -> None:
    prog.FLIP_DOWNCONVERSION = not prog.FLIP_DOWNCONVERSION


def use_relative_frequencies(prog) -> None:
    prog.ABSOLUTE_FREQS = not prog.ABSOLUTE_FREQS


def delay_native_trigger(prog) -> None:
    trigger = next(i for i in prog.prog_list if i["CMD"] == "DPORT_WR")
    trigger["TIME"] = "@8"


@pytest.mark.parametrize(
    ("setup", "change"),
    [
        (swept_envelope, halve_envelope),
        (swept_envelope, halve_wave_gain),
        (swept_envelope, shorten_readout),
        (swept_envelope, lengthen_relax),
        (swept_envelope, add_repetition),
        (swept_envelope, move_average_axis),
        (swept_envelope, halve_board_full_scale),
        (swept_envelope, double_readout_clock),
        (swept_envelope, select_next_readout_image),
        (swept_envelope, use_opposite_downconversion),
        (memory_delay, lengthen_memory_delay),
        (memory_delay, rebind_doubled_core_clock),
        (mux_tones, halve_tone_gain),
        (mux_tones, turn_static_readout_phase),
        (mux_tones, move_static_readout_frequency),
        (mux_tones, use_relative_frequencies),
        (native_readout, lengthen_final_delay),
        (native_readout, delay_native_trigger),
    ],
)
def test_input_changed_without_recompiling_is_decoded_again(
    setup: Callable[[], Setup], change: Callable[[object], None]
):
    prog, env = setup()
    first = acquired(prog, env)
    before = played(first)
    change(prog)
    later = acquired(prog, env)

    assert content(later) == content(decoded(prog, env, later))
    assert played(later) != before
    # The request already handed out still describes what was played then.
    assert played(first) == before


def test_changed_acquire_mode_is_decoded_again():
    prog, env = swept_envelope()
    acquired(prog, env)
    later = acquired(prog, env, traces=True)

    assert later.mode == "decimated"
    assert content(later) == content(decoded(prog, env, later))


def test_changed_routes_are_resolved_again():
    prog, env = program(play, trigger_time=1, routes=((0, 0),))
    acquired(prog, env)
    # With two wired generators, a window without a pulse has no unique source.
    env.soc.routes = ((0, 0), (1, 0))
    with pytest.raises(ValueError, match=r"generator candidates=\[\]"):
        acquired(prog, env)


def test_changed_scratch_register_is_validated_again():
    # QICK steps a sweep this long through its scratch register.
    prog, env = program(
        lambda prog: prog.delay(QickSweep1D("point", 1, 100001)),
        lambda prog: prog.add_loop("point", 3),
    )
    acquired(prog, env)
    prog.reg_dict["scratch"].addr += 1
    with pytest.raises(ValueError, match="shell writes undeclared state"):
        acquired(prog, env)


def test_recompiling_releases_the_previous_controls():
    prog, env = swept_envelope()
    first = acquired(prog, env)
    controls = weakref.ref(first.templates[0])
    discard_compile(prog)
    second = acquired(prog, env)

    assert not shares_controls(first, second)
    assert played(first) == played(second)
    del first
    gc.collect()
    assert controls() is None


def test_released_program_releases_its_controls():
    prog, env = swept_envelope()
    controls = weakref.ref(acquired(prog, env).templates[0])
    del prog
    # The environment keeps its latest request, so replace that one too.
    acquired(NativeReadout(env.soccfg, reps=1, final_delay=0.5), env)
    gc.collect()
    assert controls() is None


def test_failed_decode_leaves_nothing_to_reuse():
    prog, env = swept_envelope()
    first = acquired(prog, env)
    triggers = prog.ro_chs[0]["trigs"]
    prog.ro_chs[0]["trigs"] = 0
    with pytest.raises(ValueError, match="zero-read declaration"):
        acquired(prog, env)
    prog.ro_chs[0]["trigs"] = triggers
    later = acquired(prog, env)

    assert not shares_controls(first, later)
    assert played(first) == played(later)


def test_unreadable_inputs_leave_nothing_to_reuse():
    prog, env = memory_delay()
    first = acquired(prog, env)
    read_memory = prog.compile_datamem

    def fail():
        raise RuntimeError("no memory image")

    prog.compile_datamem = fail
    with pytest.raises(RuntimeError, match="no memory image"):
        acquired(prog, env)
    prog.compile_datamem = read_memory
    later = acquired(prog, env)

    assert not shares_controls(first, later)
    assert played(first) == played(later)


def test_failed_compile_leaves_nothing_to_reuse():
    broken = False

    def body(prog):
        if broken:
            raise RuntimeError("author error")
        play(prog)

    prog, env = program(body)
    first = acquired(prog, env)
    broken = True
    discard_compile(prog)
    with pytest.raises(RuntimeError, match="author error"):
        acquired(prog, env)
    broken = False
    later = acquired(prog, env)

    assert not shares_controls(first, later)
    assert played(first) == played(later)


def interrupted_history(*, recompile: bool) -> tuple[list[np.ndarray], int]:
    """Acquire four times, stopping the second and failing the third."""
    board = load_soccfg(n_gens=2)
    env = white_noise(board, std_adc=3, seed=4, routes=((0, 0),))
    prog, _ = program(play, soccfg=board)

    def acquire(round_hook=None, cancel_flag=None) -> np.ndarray:
        if recompile:
            discard_compile(prog)
        prog.acquire(
            env.soc,
            rounds=3,
            progress=False,
            round_hook=round_hook,
            cancel_flag=cancel_flag,
        )
        return raw_of(prog)[0]

    def fail(*_args) -> None:
        raise RuntimeError("hook failed")

    stop = Event()
    kept = [acquire(), acquire(lambda *_args: stop.set(), stop)]
    with pytest.raises(RuntimeError, match="hook failed"):
        acquire(fail)
    kept.append(acquire())
    return kept, request_of(env).sequence


def test_reuse_keeps_every_shot_across_stopped_and_failed_acquires():
    reused, sequence = interrupted_history(recompile=False)
    decoded_each_time, expected_sequence = interrupted_history(recompile=True)

    assert sequence == expected_sequence == 3
    np.testing.assert_array_equal(reused, decoded_each_time)
    assert not np.array_equal(reused[0], reused[2])
