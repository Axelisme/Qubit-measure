"""What swept values cost in registers and data memory, and that sharing keeps every point.

Costs are the declared registers and compiled data-memory words. Timing and waveform
words are compared with programs built for one point, never with another sweep.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from qick.asm_v2 import (
    Delay,
    Pulse,
    QickParam,
    QickSweep1D,
    ReadWmem,
    Trigger,
    Waveform,
    WriteReg,
    WriteWmem,
)
from zcu_tools.program.v2 import (
    MyProgramV2,
    SweepCfg,
    TableParam,
    TableRawParam,
    TimelineBuilder,
    TimelineProgramV2,
    ir,
)
from zcu_tools.program.v2.modules import LoadValue
from zcu_tools.program.v2.modules.base import Module
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg

from tests.program._profiles import GEN_MHZ, TPROC_MHZ, load_soccfg
from tests.program.v2.timing_support import recompile
from tests.program.v2.wave_observations import (
    analyze,
    assert_scalar_shots,
    relative_shot,
)

# Eight parallel drives and the tone after them.
_SOCCFG = load_soccfg(9, 1)
Author = Callable[
    [TimelineBuilder, Callable[[Sequence[int]], float | TableParam]], None
]


def _tone(
    builder: TimelineBuilder,
    ch: int,
    name: str,
    length: float | QickParam = 0.1,
    *,
    timeline: str | None = None,
    post: float | QickParam = 0.0,
    gain: float | QickParam = 0.2,
) -> None:
    cfg = PulseCfg(
        ch=ch, nqz=1, freq=80, gain=0.2, waveform=ConstWaveformCfg(length=0.1)
    )
    cfg.set_param("length", length)
    cfg.set_param("gain", gain)
    cfg.post_delay = post
    builder.emit(cfg.build(name), timeline=timeline)


def _build(
    author: Author,
    points: int,
    *,
    point: int | None = None,
    reps: int = 1,
    reps_innermost: bool = False,
) -> TimelineProgramV2:
    """Build author's program as one table sweep, or only for one of its points.

    author receives cycles(words), which returns those tProc cycles as a time:
    a table on loop "point", or the single word of the requested point.
    """
    builder = TimelineBuilder(
        _SOCCFG,
        reps=reps,
        initial_delay=0,
        relax_delay=1.0,
        reps_innermost=reps_innermost,
    )
    if point is None:
        builder.add_loop("point", points)

    def cycles(words: Sequence[int]) -> float | TableParam:
        times = [word / TPROC_MHZ for word in words]
        return TableParam("point", times) if point is None else times[point]

    author(builder, cycles)
    return builder.build()


def _assert_each_point(author: Author, points: int) -> None:
    """Every shot matches its one-point program, with reps outside and inside the sweep."""
    scalar = [
        analyze(_build(author, points, point=index)).shots[0] for index in range(points)
    ]
    outer = _build(author, points, reps=2)
    assert_scalar_shots(analyze(outer), scalar * 2)
    inner = _build(author, points, reps=2, reps_innermost=True)
    assert_scalar_shots(analyze(inner), [shot for shot in scalar for _ in range(2)])


def _words(prog: TimelineProgramV2) -> int:
    memory = prog.compile_datamem()
    return 0 if memory is None else len(memory)


def _parallel_tones(count: int, post: float) -> Author:
    """Table-length drives on their own timelines, then one tone after the latest."""
    # Ranges cross: which drive ends last depends on the point.
    lengths = [
        [40 + 10 * ch, 300 - 37 * ch, 61 * ch + 9, 170 + 4 * ch] for ch in range(count)
    ]

    def author(builder, cycles):
        names = [f"line{ch}" for ch in range(count)]
        builder.fork("default", into=names)
        for ch, name in enumerate(names):
            length = cycles([round(w * TPROC_MHZ / GEN_MHZ) for w in lengths[ch]])
            _tone(builder, ch, name, length, timeline=name, post=post)
        builder.join(*names, into="default")
        builder.delay_by_timeline()
        _tone(builder, count, "after")

    return author


@pytest.mark.parametrize("post", [0.0, 0.01])
def test_parallel_table_lengths_keep_one_time_register(post: float) -> None:
    few, many = (_build(_parallel_tones(n, post), 4) for n in (2, 8))
    assert len(many.reg_dict) == len(few.reg_dict)
    _assert_each_point(_parallel_tones(8, post), 4)


@pytest.mark.parametrize("linear", [False, True], ids=["table", "linear"])
def test_repeating_one_swept_wait_costs_nothing_more(linear: bool) -> None:
    def build(blocks: int) -> TimelineProgramV2:
        builder = TimelineBuilder(_SOCCFG, reps=2, relax_delay=1.0)
        wait = (
            builder.add_sweep("point", SweepCfg(start=0.1, stop=0.4, step=0.1, expts=4))
            if linear
            else builder.add_table_sweep("point", [0.1, 0.35, 0.2, 0.4])
        )
        for block in range(blocks):
            _tone(builder, 0, f"tone{block}")
            builder.timeline_inc(wait)
            builder.delay_by_timeline()
            builder.delay(wait)
        return builder.build()

    once, unrolled = build(1), build(16)
    assert len(unrolled.reg_dict) == len(once.reg_dict)
    assert _words(unrolled) == _words(once)


@pytest.mark.parametrize(
    "words",
    [[100, 130, 160, 190], [190, 150, 110, 70], [90, 90, 90, 90], [120]],
    ids=["rising", "falling", "constant", "single"],
)
def test_evenly_spaced_tables_use_no_data_memory(words: list[int]) -> None:
    def author(builder, cycles):
        # A gain of w / 4096 rounds to 8 * w DAC words, so both tables stay even.
        _tone(builder, 0, "swept", gain=cycles(words) * (TPROC_MHZ / 4096))
        builder.timeline_inc(cycles(words))
        _tone(builder, 1, "after")

    assert _words(_build(author, len(words))) == 0
    _assert_each_point(author, len(words))


@pytest.mark.parametrize("apart", [0, 7, 2**23 - 100])
def test_times_a_constant_apart_share_one_register_and_table(apart: int) -> None:
    """An instruction adds at most 2**23 - 1 cycles, including the tone after a wait."""
    waits = [20, 31, 47]

    def author(both: bool) -> Author:
        def body(builder, cycles) -> None:
            builder.fork("default", into=["early", "late"])
            for line, words in (
                ("early", waits),
                ("late", [word + apart for word in waits]),
            ):
                if both or line == "early":
                    builder.timeline_inc(cycles(words), timeline=line)
                _tone(builder, int(line == "late"), line, timeline=line)

        return body

    one, two = (_build(author(both), 3) for both in (False, True))
    assert (len(two.reg_dict), _words(two)) == (len(one.reg_dict), _words(one))
    _assert_each_point(author(True), 3)


def test_native_times_a_constant_apart_share_one_table() -> None:
    """Native instructions read one time register, so the sum is formed before them."""

    def body(prog: _HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        for words in ([20, 31, 47], [27, 38, 54], [15, 26, 42]):
            prog.delay(prog.cycles(words))
            prog.pulse(ch=1, name="x", t=prog.cycles([word + 300 for word in words]))
            prog.trigger(ros=[0], t=prog.cycles([word + 9 for word in words]))
            prog.delay(1.0)

    prog = _HandWritten(body)
    assert _words(prog) == 3
    _assert_written_points(body)


@pytest.mark.parametrize("kind", ["delay", "trigger"])
def test_one_native_object_appended_twice_keeps_both_times(kind: str) -> None:
    """Each occurrence reads its time from the register its own sum was formed in."""

    def body(prog: _HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.add_reg("wait")
        prog.delay(prog.cycles([20, 31, 47]))
        time = prog.cycles([25, 36, 52])
        native = (
            Delay(t=time, auto=False, tag=None)
            if kind == "delay"
            else Trigger(
                ros=[0], pins=[], tts=[], t=time, width=0.01, ddr4=False, mr=False
            )
        )
        prog.append_macro(native)
        prog.delay(60 / TPROC_MHZ)
        # This end takes over the register that held the first sum.
        prog.write_reg("wait", 900)
        prog.timeline_inc("wait", range_hint=(800, 1000))
        prog.append_macro(native)
        prog.delay_by_timeline()
        prog.pulse(ch=1, name="x", t=0)

    _assert_written_points(body)


def test_equal_tables_on_different_loops_share_memory_but_not_registers() -> None:
    def build(second: str) -> TimelineProgramV2:
        builder = TimelineBuilder(_SOCCFG, reps=1, relax_delay=1.0)
        builder.add_loop("x", 3)
        builder.add_loop("y", 3)
        for index, loop in enumerate(("x", second)):
            builder.timeline_inc(TableParam(loop, [0.1, 0.4, 0.2]))
            builder.delay_by_timeline()
            _tone(builder, 0, f"tone{index}")
            builder.delay_by_timeline()
        return builder.build()

    same, different = build("x"), build("y")
    assert _words(different) == _words(same) == 3
    assert len(different.reg_dict) == len(same.reg_dict) + 1
    starts = [
        [e.cycle - shot.start_cycle for e in shot.events if e.kind == "wave"]
        for shot in analyze(different).shots
    ]
    assert len({tuple(shot) for shot in starts}) == 9


def _length_then_waits(builder, cycles) -> None:
    _tone(builder, 0, "swept", cycles([80, 200, 130]))
    builder.timeline_inc(cycles([50, 10, 90]))
    builder.delay(cycles([60, 20, 400]))
    _tone(builder, 1, "after")


def _delays_within_a_tone(builder, cycles) -> None:
    _tone(builder, 0, "long")
    builder.delay(cycles([6, 2, 4]))
    builder.delay(cycles([6, 20, 4]))
    _tone(builder, 1, "after")


def _length_after_a_delay_within_a_tone(builder, cycles) -> None:
    _tone(builder, 0, "long")
    builder.delay(cycles([6, 2, 4]))
    _tone(builder, 1, "swept", cycles([80, 200, 130]))


def _lengths_in_a_row(builder, cycles) -> None:
    # The latest start and the longest tone fall on different points, so their
    # sum, which QICK keeps as the tail, lies after every real end.
    builder.timeline_inc(cycles([5, 333, 35]))
    _tone(builder, 0, "first", cycles([249, 248, 248]))
    _tone(builder, 0, "second", cycles([80, 200, 130]))


def _length_and_post(builder, cycles) -> None:
    _tone(builder, 0, "swept", cycles([81, 200, 130]), post=cycles([50, 11, 90]))
    _tone(builder, 1, "after")


@pytest.mark.parametrize(
    "author",
    [
        _length_then_waits,
        _delays_within_a_tone,
        _length_after_a_delay_within_a_tone,
        _lengths_in_a_row,
        _length_and_post,
    ],
)
def test_two_tables_on_one_loop_combine_point_by_point(author: Author) -> None:
    _assert_each_point(author, 3)


class _Parallel(Module):
    """Start one named pulse per generator together, then add a post delay."""

    name = "parallel"

    def declare(self, prog: TimelineProgramV2) -> None:
        pass

    def lower(
        self, prog: TimelineProgramV2, *, timeline: str | None, tag: str | None
    ) -> None:
        for ch in (0, 1):
            prog.pulse(ch=ch, name=f"p{ch}", t=0, timeline=timeline)
        prog.timeline_inc(0.01, timeline=timeline)


class _HandWritten(TimelineProgramV2):
    """Run one body over a three-point table sweep, or only at one of its points."""

    together = _Parallel()

    def __init__(
        self,
        body: Callable[["_HandWritten"], None],
        *,
        point: int | None = None,
        reps: int = 1,
    ):
        self._author = body
        self.point = point
        super().__init__(_SOCCFG, reps=reps, initial_delay=0, relax_delay=1.0)

    def at_point(self, values: list[float]) -> float | TableParam:
        return TableParam("point", values) if self.point is None else values[self.point]

    def cycles(self, words: Sequence[int], later: int = 0) -> float | TableParam:
        return self.at_point([(word + later) / TPROC_MHZ for word in words])

    def _initialize(self, cfg: None) -> None:
        if self.point is None:
            self.add_loop("point", 3)
        self.declare(self.together)
        for ch in (0, 1):
            self.declare_gen(ch=ch, nqz=1)
        self.declare_readout(ch=0, length=1 / _SOCCFG["readouts"][0]["f_output"])

    def _body(self, cfg: None) -> None:
        self._author(self)


def _assert_written_points(
    body: Callable[[_HandWritten], None], *, reps: int = 1
) -> None:
    """Every shot of body's table sweep matches the program built for its point."""
    scalar = [analyze(_HandWritten(body, point=point)).shots[0] for point in range(3)]
    assert_scalar_shots(analyze(_HandWritten(body, reps=reps)), scalar * reps)


class _NativeLow(MyProgramV2):
    """A swept body on QICK's own time bookkeeping, over three points or at one."""

    def __init__(
        self, body: Callable[["_NativeLow"], None], *, point: int | None = None
    ):
        self._author = body
        self.point = point
        super().__init__(_SOCCFG, reps=2, initial_delay=0, relax_delay=1.0)

    def relative_shots(self) -> list[ir.ShotTiming]:
        """Return each shot counted from its own start, without its loop position."""
        layout = ir.TimingLayout.from_metadata(
            self.meta_infos, tuple(ir.TimingLoop(name, n) for name, n, *_ in self.loops)
        )
        timing = ir.CompiledTimingInput(
            self.prog_list,
            self.labels,
            layout,
            dmem=self.compile_datamem(),
            wmem=ir.compiled_wmem(self),
        )
        return [
            replace(relative_shot(shot), index=0, loop_indices=())
            for shot in ir.analyze_timing(timing).shots
        ]

    def first_gain(self) -> int:
        """Return the gain word of the first waveform played."""
        (words, *_) = [
            event.wave_words
            for event in self.relative_shots()[0].events
            if event.wave_words is not None
        ]
        return words[3]

    def at_point(self, values: list[float]) -> float | TableParam:
        return TableParam("point", values) if self.point is None else values[self.point]

    def cycles(self, words: Sequence[int], later: int = 0) -> float | TableParam:
        return self.at_point([(word + later) / TPROC_MHZ for word in words])

    def _initialize(self, cfg: None) -> None:
        if self.point is None:
            self.add_loop("point", 3)
        for ch in (0, 1):
            self.declare_gen(ch=ch, nqz=1)

    def _body(self, cfg: None) -> None:
        self.meta_macro("TIMING_BOUNDARY", "body_start")
        self._author(self)
        self.meta_macro("TIMING_BOUNDARY", "body_end")


def _parallel_lengths(
    prog: _HandWritten, first: float | QickParam, second: float | QickParam
) -> None:
    for ch, length in enumerate((first, second)):
        prog.add_pulse(
            ch=ch,
            name=f"p{ch}",
            style="const",
            freq=80,
            phase=0,
            gain=0.2,
            length=length,
        )
    prog.emit(prog.together, timeline="default")
    prog.delay_by_timeline()
    prog.pulse(ch=1, name="p1", t=0)


@pytest.mark.parametrize("second", [[70, 50, 90], [70, 90, 95]])
def test_one_module_ends_with_the_longest_of_its_table_lengths(
    second: list[int],
) -> None:
    def body(prog: _HandWritten) -> None:
        _parallel_lengths(prog, prog.cycles([40, 80, 60]), prog.cycles(second))

    _assert_written_points(body)


def test_one_module_may_mix_a_table_length_with_a_linear_one() -> None:
    def body(prog: _HandWritten) -> None:
        # Whole generator cycles, so only the ends need rounding.
        table, linear = (
            prog.at_point([word / GEN_MHZ for word in words])
            for words in ([80, 160, 120], [100, 140, 180])
        )
        if prog.point is None:
            linear = QickSweep1D("point", 100 / GEN_MHZ, 180 / GEN_MHZ)
        _parallel_lengths(prog, table, linear)

    def last_start(shot: ir.ShotTiming) -> int:
        return shot.events[-1].cycle - shot.start_cycle

    for point, shot in enumerate(analyze(_HandWritten(body)).shots):
        (scalar,) = analyze(_HandWritten(body, point=point)).shots
        # A linear sweep truncates its step, so its end may round up once more.
        assert last_start(shot) - last_start(scalar) in (0, 1)


@pytest.mark.parametrize("second", [None, "auto"])
@pytest.mark.parametrize("timeline", [None, "default"])
def test_a_table_start_accepts_a_table_length(
    timeline: str | None, second: str | None
) -> None:
    def body(prog: _HandWritten) -> None:
        lengths = {"x": [410, 510, 710], "y": [80, 200, 130]}
        for name, words in lengths.items():
            length = prog.cycles([round(w * TPROC_MHZ / GEN_MHZ) for w in words])
            prog.add_pulse(
                ch=1,
                name=name,
                style="const",
                freq=80,
                phase=0,
                gain=0.2,
                length=length,
            )
        prog.pulse(ch=1, name="x", t=prog.cycles([20, 31, 47]), timeline=timeline)
        if second is not None:
            prog.pulse(ch=1, name="y", t=second, timeline=timeline)

    _assert_written_points(body)


def test_a_repeated_pulse_accepts_a_table_start_and_length() -> None:
    def body(prog: _HandWritten) -> None:
        length = prog.cycles([round(w * TPROC_MHZ / GEN_MHZ) for w in [40, 80, 60]])
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=length
        )
        with prog.repeat("turn", 2, timeline="default"):
            prog.append_macro(Pulse(ch=1, name="x", t=prog.cycles([200, 90, 130])))
            prog.timeline_inc(600 / TPROC_MHZ)
            prog.delay_by_timeline()

    _assert_written_points(body)


def test_a_window_accepts_a_table_start_and_width() -> None:
    def body(prog: _HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.trigger(
            ros=[0],
            t=prog.cycles([20, 31, 47]),
            width=prog.cycles([2, 30, 4]),
            timeline="default",
        )
        prog.pulse(ch=1, name="x", t=0, timeline="default")

    _assert_written_points(body)


def test_an_undeclared_pulse_is_named_even_at_a_table_start() -> None:
    def body(prog: _HandWritten) -> None:
        prog.append_macro(Pulse(ch=1, name="missing", t=prog.cycles([20, 31, 47])))

    with pytest.raises(RuntimeError, match="missing"):
        _HandWritten(body)


def test_one_pulse_object_keeps_its_sweep_in_every_build() -> None:
    played = Pulse(ch=1, name="x", t=TableParam("point", [0.1, 0.5, 0.3]))

    def body(prog: _HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.append_macro(played)

    prog = _HandWritten(body)
    first = analyze(prog)
    recompile(prog)
    assert analyze(prog) == first


def test_a_pulse_object_may_change_until_the_program_is_built() -> None:
    def body(prog: _HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        played = Pulse(ch=1, name="x", t=0)
        prog.append_macro(played)
        played.t = 20 / TPROC_MHZ

    for shot in analyze(_HandWritten(body)).shots:
        (start,) = [e.cycle - shot.start_cycle for e in shot.events]
        assert start == 20


@pytest.mark.parametrize("swept", ["origin", "offset"])
def test_a_zero_table_keeps_the_rounding_of_a_window_tail(swept: str) -> None:
    """A tail of 1.4 cycles after a whole start rounds down, as for one point."""

    def body(prog: _HandWritten) -> None:
        prog.declare_readout(ch=0, length=1.4 / TPROC_MHZ)
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        zeros, start = prog.cycles([0, 0, 0]), 20 / TPROC_MHZ
        prog.timeline_inc(zeros if swept == "origin" else start)
        prog.trigger(
            ros=[0],
            t=start if swept == "origin" else zeros,
            width=1 / TPROC_MHZ,
            timeline="default",
        )
        prog.delay_auto(0, gens=False, ros=True)
        prog.pulse(ch=1, name="x", t=0)

    _assert_written_points(body)


def _window(prog: _HandWritten, words: Sequence[int]) -> None:
    prog.trigger(ros=[0], t=prog.cycles(words), width=1 / TPROC_MHZ, timeline="default")


@pytest.mark.parametrize(
    "advances",
    [
        ([0, 0, 0], [0, 0, 0], []),
        # The window's remainder is equal at every point before the last advance.
        ([7, 30, 12], [0, 0, 0], [5, 90, 40]),
    ],
    ids=["zero_tables", "equal_remainder"],
)
def test_shot_ends_as_soon_as_each_point_allows(
    advances: tuple[list[int], list[int], list[int]],
) -> None:
    origin, offset, later = advances

    def body(prog: _HandWritten) -> None:
        prog.timeline_inc(prog.cycles(origin))
        _window(prog, offset)
        if later:
            prog.delay_by_timeline()
            prog.timeline_inc(prog.cycles(later))

    _assert_written_points(body, reps=2)


def test_an_adc_tail_after_two_tables_still_rounds_up() -> None:
    """The documented rule for a trigger start that is no longer one table."""

    def body(prog: _HandWritten) -> None:
        prog.timeline_inc(prog.cycles([20, 31, 47]))
        _window(prog, [0, 3, 5])

    def wait(prog: _HandWritten) -> str:
        (literal,) = [i["TIME"] for i in prog.prog_list if i["CMD"] == "WAIT"]
        return str(literal)

    prog = _HandWritten(body)
    for point, shot in enumerate(analyze(prog).shots):
        scalar = _HandWritten(body, point=point)
        assert wait(prog) == wait(scalar)
        (expected,) = analyze(scalar).shots
        late = (shot.end_cycle - shot.start_cycle) - (
            expected.end_cycle - expected.start_cycle
        )
        assert late in (0, 1)


def test_events_farther_apart_than_an_instruction_literal_keep_their_times() -> None:
    gap = 2**24

    def body(prog: _HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.fork("default", into=["near", "far"])
        prog.timeline_inc(prog.cycles([20, 31, 47]), timeline="near")
        prog.timeline_inc(prog.cycles([w + gap for w in (20, 31, 47)]), timeline="far")
        prog.pulse(ch=1, name="x", t=0, timeline="near")
        prog.pulse(ch=1, name="x", t=0, timeline="far")

    _assert_written_points(body)


def test_a_body_that_rewrites_a_wave_still_plays_the_table_next() -> None:
    gains = [0.125, 0.25, 0.375]

    def body(prog: _HandWritten) -> None:
        gain = prog.at_point(gains)
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=gain, length=0.1
        )
        prog.pulse(ch=1, name="x", t=0)
        wave = prog.pulses["x"].get_wavenames()[0]
        prog.read_wmem(name=wave)
        prog.write_reg(dst="w_gain", src=0)
        prog.write_wmem(name=wave)

    _assert_written_points(body, reps=2)


def test_author_registers_with_equal_tables_stay_separate() -> None:
    names: list[str] = []

    def body(prog: _HandWritten) -> None:
        names[:] = [
            prog.add_reg(init=TableRawParam("point", [20, 31, 47])) for _ in range(2)
        ]

    _HandWritten(body)
    assert len(set(names)) == 2


@pytest.mark.parametrize("structure", ["branch", "repeat"])
def test_rewriting_a_merged_end_leaves_other_readers_on_the_table(
    structure: str,
) -> None:
    def author(builder, cycles):
        words = [60, 200, 110]
        builder.fork("default", into=["kept", "moved"])
        for name in ("kept", "moved"):
            builder.timeline_inc(cycles(words), timeline=name)
        if structure == "repeat":
            with builder.repeat("again", 3, timeline="moved"):
                _tone(builder, 0, "inner", post=0.01)
        else:
            builder.add_loop("arm", 2)
            branch = builder.branch(by="arm", align_timeline=True, timeline="moved")
            with branch as cases, cases.case(0):
                _tone(builder, 0, "inner", post=0.01)
        _tone(builder, 1, "kept_tone", timeline="kept")
        _tone(builder, 2, "moved_tone", timeline="moved")

    if structure == "repeat":
        _assert_each_point(author, 3)
        return
    swept = analyze(_build(author, 3))
    scalar = [analyze(_build(author, 3, point=point)).shots for point in range(3)]
    assert_scalar_shots(swept, [shot for shots in scalar for shot in shots])


@pytest.mark.parametrize("loaded", [False, True], ids=["table", "data_memory"])
def test_an_aligned_branch_may_advance_by_its_entry_time_again(loaded: bool) -> None:
    """The case end adds to the entry end, which the join still reads afterwards."""
    waits = {"before": [400, 106, 181], "inside": [22, 90, 240]}

    def author(builder, cycles):
        def advance(name: str) -> None:
            builder.timeline_inc(name if loaded else cycles(waits[name]))

        if loaded:
            for name, words in waits.items():
                builder.emit(LoadValue(f"load_{name}", words, "point", name))
        advance("before")
        branch = builder.branch(by="arm", align_timeline=True)
        with branch as cases, cases.case(0):
            advance("inside")
            advance("before")
        _tone(builder, 0, "after")

    def build() -> TimelineProgramV2:
        builder = TimelineBuilder(_SOCCFG, reps=1, initial_delay=0, relax_delay=1.0)
        builder.add_loop("point", 3)
        builder.add_loop("arm", 2)
        author(builder, lambda w: TableParam("point", [x / TPROC_MHZ for x in w]))
        return builder.build()

    starts = [
        next(e.cycle for e in shot.events if e.kind == "wave") - shot.start_cycle
        for shot in analyze(build()).shots
    ]
    latest = [2 * a + b for a, b in zip(*waits.values(), strict=True)]
    assert starts == [cycle for cycle in latest for _arm in range(2)]


@pytest.mark.parametrize("gap", [2**23 - 1, 2**23, 2**23 + 1])
def test_repeat_steps_back_by_about_an_instruction_literal(gap: int) -> None:
    """Channels interleave, so an event may lie far before the previous one."""
    starts = [(0, 100), (0, 5_000_000), (1, 5_000_000 - gap), (1, 100), (0, 5_000_100)]
    origins = [5_000_020, 5_000_031, 5_000_047]

    def body(prog: _HandWritten) -> None:
        for ch in (0, 1):
            prog.add_pulse(
                ch=ch,
                name=f"p{ch}",
                style="const",
                freq=80,
                phase=0,
                gain=0.1,
                length=0.1,
            )
        prog.timeline_inc(prog.cycles(origins))
        with prog.repeat("turn", 2):
            end = 0
            for ch, start in starts:
                prog.pulse(ch=ch, name=f"p{ch}", t=(start - end) / TPROC_MHZ)
                end = start + 43

    for origin, shot in zip(origins, analyze(_HandWritten(body)).shots, strict=True):
        assert [
            e.cycle - shot.start_cycle for e in shot.events if e.kind == "wave"
        ] == [origin + turn * 5_000_143 + t for turn in range(2) for _ch, t in starts]
        assert shot.body_end_cycle - shot.start_cycle == origin + 2 * 5_000_143


class _EditsWaveAfterPlaying(Pulse):
    def expand(self, prog):
        wave = prog.pulses[self.name].get_wavenames()[0]
        return [
            *super().expand(prog),
            ReadWmem(name=wave),
            WriteReg(dst="w_gain", src=0),
            WriteWmem(name=wave),
        ]


class _ClearsOneOfTwoRegisters(Pulse):
    """Play the second of two registers it asked for after clearing the first."""

    def preprocess(self, prog) -> None:
        super().preprocess(prog)
        self.cleared, self.kept = (
            prog.add_reg(init=TableRawParam("point", [100, 200, 350])) for _ in range(2)
        )

    def expand(self, prog):
        wave = prog.pulses[self.name].get_wavenames()[0]
        return [
            WriteReg(dst=self.cleared, src=0),
            ReadWmem(name=wave),
            WriteReg(dst="w_gain", src=self.kept),
            WriteWmem(name=wave),
            *super().expand(prog),
        ]


@pytest.mark.parametrize("macro", [_EditsWaveAfterPlaying, _ClearsOneOfTwoRegisters])
def test_a_custom_pulse_may_write_what_it_owns(macro: type[Pulse]) -> None:
    def body(prog: _HandWritten | _NativeLow) -> None:
        prog.add_pulse(
            ch=1,
            name="x",
            style="const",
            freq=80,
            phase=0,
            gain=prog.at_point([0.125, 0.25, 0.375]),
            length=0.1,
        )
        prog.append_macro(macro(ch=1, name="x", t=0))

    def gains(shots: Sequence[ir.ShotTiming]) -> list[int]:
        return [e.wave_words[3] for s in shots for e in s.events if e.wave_words]

    words = (
        [100, 200, 350]
        if macro is _ClearsOneOfTwoRegisters
        else [_NativeLow(body, point=i).first_gain() for i in range(3)]
    )
    assert gains(analyze(_HandWritten(body, reps=2)).shots) == words * 2
    assert gains(_NativeLow(body).relative_shots()) == words * 2


def test_a_field_equal_at_every_point_uses_no_data_memory() -> None:
    """QICK's loop end cannot step conf, and a constant field needs no step."""

    def body(prog: _HandWritten) -> None:
        # QICK annotates conf as int, but compiles a swept word in any field.
        conf: Any = TableRawParam("point", [3, 3, 3])
        prog.add_raw_pulse("x", [Waveform(0, 0, 0, 100, 40, conf)], gen_ch=1)
        prog.pulse(ch=1, name="x", t=0)

    prog = _HandWritten(body)
    assert _words(prog) == 0
    played = [e.wave_words for s in analyze(prog).shots for e in s.events]
    assert played == [(0, 0, 0, 100, 40, 3)] * 3


@pytest.mark.parametrize("par", ["", "freq", "gain"])
@pytest.mark.parametrize("also", [None, "freq", "phase", "register"])
def test_a_raw_table_steps_the_field_it_is_placed_in(
    par: str, also: str | None
) -> None:
    """par is only the author's label, and one object may serve several places."""
    words = [100, 200, 300]

    def body(prog: _HandWritten) -> None:
        raw = TableRawParam("point", words, par=par)
        if also == "register":
            prog.add_reg(name="also", init=raw)
        freq, phase = (raw if also == field else 0 for field in ("freq", "phase"))
        prog.add_raw_pulse("x", [Waveform(freq, phase, 0, raw, 40, 0)], gen_ch=1)
        prog.pulse(ch=1, name="x", t=0)

    prog = _HandWritten(body, reps=2)
    for _ in range(2):
        played = [e.wave_words for s in analyze(prog).shots for e in s.events]
        assert played == [
            (
                word if also == "freq" else 0,
                word if also == "phase" else 0,
                0,
                word,
                40,
                0,
            )
            for word in words * 2
        ]
        recompile(prog)


def test_a_constant_table_costs_no_more_than_any_other_in_a_join() -> None:
    latest_x = [227, 380, 323]

    def build(latest_y: list[int]) -> TimelineProgramV2:
        builder = TimelineBuilder(_SOCCFG, reps=1, initial_delay=0, relax_delay=1.0)
        waits = {"x": latest_x, "y": latest_y}
        for loop in waits:
            builder.add_loop(loop, 3)
        builder.fork("default", into=list(waits))
        for loop, words in waits.items():
            times = [word / TPROC_MHZ for word in words]
            builder.timeline_inc(TableParam(loop, times), timeline=loop)
        builder.join(*waits, into="default")
        _tone(builder, 0, "after")
        return builder.build()

    constant, varying = build([354, 354, 354]), build([354, 353, 350])
    assert len(constant.reg_dict) <= len(varying.reg_dict)
    starts = [
        next(e.cycle for e in shot.events if e.kind == "wave") - shot.start_cycle
        for shot in analyze(constant).shots
    ]
    assert starts == [max(x, 354) for x in latest_x for _y in range(3)]


def test_pulses_by_register_share_one_swept_start() -> None:
    def build(count: int, point: int | None = None) -> _HandWritten:
        def body(prog: _HandWritten) -> None:
            prog.add_pulse(
                ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
            )
            prog.add_reg(name="address")
            prog.write_reg(dst="address", src=0)
            for _ in range(count):
                prog.pulse_by_reg(1, "address", t=prog.cycles([20, 31, 47]))
                prog.delay(1.0)

        return _HandWritten(body, point=point)

    assert len(build(16).reg_dict) == len(build(1).reg_dict)
    scalar = [analyze(build(16, point)).shots[0] for point in range(3)]
    assert_scalar_shots(analyze(build(16)), scalar)


def _assert_native_points(body: Callable[[_NativeLow], None]) -> None:
    # The first shot of a program also carries its start-up, so use the second.
    scalar = [_NativeLow(body, point=point).relative_shots()[1] for point in range(3)]
    assert _NativeLow(body).relative_shots() == scalar * 2


def _native_waits(count: int) -> Callable[[_NativeLow], None]:
    """Advance by 20, 30 and 40 cycles, count times, before one tone."""

    def body(prog: _NativeLow) -> None:
        wait = (
            QickSweep1D("point", 20 / TPROC_MHZ, 40 / TPROC_MHZ)
            if prog.point is None
            else (20 + 10 * prog.point) / TPROC_MHZ
        )
        for index in range(count):
            prog.delay(wait, tag=f"wait{index}")
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.pulse(ch=1, name="x", t=0)

    return body


def test_the_low_level_program_shares_equal_sweep_registers() -> None:
    few, many = (_NativeLow(_native_waits(count)) for count in (1, 16))
    assert len(many.reg_dict) == len(few.reg_dict)
    for tag in ("wait0", "wait15"):
        times = many.get_time_param(tag, "t", as_array=True)
        assert np.ravel(times).tolist() == pytest.approx(
            [cycles / TPROC_MHZ for cycles in (20, 30, 40)]
        )
    _assert_native_points(_native_waits(16))


@pytest.mark.parametrize(
    ("gains", "words"),
    [([0.125, 0.25, 0.375], 0), ([0.1, 0.5, 0.2], 3)],
    ids=["even", "uneven"],
)
def test_the_low_level_program_stores_wave_tables_once(
    gains: list[float], words: int
) -> None:
    def body(prog: _NativeLow) -> None:
        gain = prog.at_point(gains)
        for name in ("x", "y"):
            prog.add_pulse(
                ch=1, name=name, style="const", freq=80, phase=0, gain=gain, length=0.1
            )
            prog.pulse(ch=1, name=name, t="auto")

    prog = _NativeLow(body)
    memory = prog.compile_datamem()
    assert (0 if memory is None else len(memory)) == words
    _assert_native_points(body)


@pytest.mark.parametrize("program", [_HandWritten, _NativeLow])
def test_register_pulses_a_constant_apart_share_one_table(
    program: type[_HandWritten | _NativeLow],
) -> None:
    def body(prog: _HandWritten | _NativeLow) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.add_reg(name="address")
        prog.write_reg(dst="address", src=0)
        for start in (0, 5, 300):
            prog.pulse_by_reg(1, "address", t=prog.cycles([20, 31, 47], start))
            prog.delay(1.0)

    if program is _HandWritten:
        _assert_written_points(body)
    else:
        _assert_native_points(body)
    memory = program(body).compile_datamem()
    assert memory is not None and len(memory) == 3


@pytest.mark.parametrize("program", [_HandWritten, _NativeLow])
def test_a_table_time_beyond_the_cycle_counter_is_refused(
    program: type[_HandWritten | _NativeLow],
) -> None:
    """The second table lies 8 cycles after the first, and only it is too late."""

    def body(prog: _HandWritten | _NativeLow) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.add_reg(name="address")
        prog.write_reg(dst="address", src=0)
        for start in (0, 8):
            words = [2**31 - 40, 2**31 - 5, 2**31 - 20]
            prog.pulse_by_reg(1, "address", t=prog.cycles(words, start))

    with pytest.raises(ValueError, match="signed 32-bit"):
        program(body)


@pytest.mark.parametrize(
    "use",
    [
        "delay",
        "start",
        "start during a tone",
        "window during another",
        "length",
        "length beside a tone",
    ],
)
def test_the_low_level_program_refuses_table_times(use: str) -> None:
    """QICK compares whole sweeps, so a table could end early at some points."""
    times = TableParam("point", [word / TPROC_MHZ for word in (200, 90, 430)])

    def body(prog: _NativeLow) -> None:
        length = times if use.startswith("length") else 0.1
        prog.add_pulse(
            ch=0, name="x", style="const", freq=80, phase=0, gain=0.2, length=length
        )
        prog.pulse(ch=0, name="x", t=times if use == "start" else 0)
        if use == "start during a tone":
            # QICK then counts from the end of x, at every point.
            prog.pulse(ch=0, name="x", t=TableParam("point", [0.05, 0.9, 0.2]))
        if use == "window during another":
            prog.declare_readout(ch=0, length=0.1)
            for start in (0, TableParam("point", [0.05, 0.9, 0.2])):
                prog.append_macro(
                    Trigger(
                        ros=[0],
                        pins=[],
                        tts=[],
                        t=start,
                        width=0.01,
                        ddr4=False,
                        mr=False,
                    )
                )
        if use == "delay":
            prog.delay(times)
        if use == "length beside a tone":
            # It outlasts x at two points, so QICK alone would end the shot with it.
            prog.add_pulse(
                ch=1,
                name="y",
                style="const",
                freq=80,
                phase=0,
                gain=0.2,
                length=300 / TPROC_MHZ,
            )
            prog.pulse(ch=1, name="y", t=0)

    with pytest.raises(TypeError, match="TimelineProgramV2"):
        _NativeLow(body)


def _uneven_gain(prog: _NativeLow) -> None:
    gain = prog.at_point([0.1, 0.5, 0.2])
    prog.add_pulse(
        ch=1, name="x", style="const", freq=80, phase=0, gain=gain, length=0.1
    )
    prog.pulse(ch=1, name="x", t=0)


def test_recompiling_gives_the_same_shots_at_the_same_cost() -> None:
    swept, low = _build(_parallel_tones(3, 0.01), 4), _NativeLow(_uneven_gain)

    def observe() -> tuple[object, ...]:
        costs = [(len(p.reg_dict), p.compile_datamem()) for p in (swept, low)]
        return str(costs), analyze(swept), low.relative_shots()

    first = observe()
    recompile(swept)
    recompile(low)
    assert observe() == first
