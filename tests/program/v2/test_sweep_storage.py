"""What swept values cost in registers and data memory, and that sharing keeps every point.

Costs are the declared registers and compiled data-memory words. Timing and waveform
words are compared with programs built for one point, never with another sweep.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from qick.asm_v2 import (
    Pulse,
    QickParam,
    QickSweep1D,
    ReadWmem,
    Waveform,
    WriteReg,
    WriteWmem,
)
from zcu_tools.program.v2 import (
    SweepCfg,
    TableParam,
    TableRawParam,
    TimelineBuilder,
    TimelineProgramV2,
    ir,
)
from zcu_tools.program.v2.ir.instructions import MetaInst
from zcu_tools.program.v2.modules import LoadValue
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.table_param import CycleTable

from tests.program._profiles import GEN_MHZ, TPROC_MHZ
from tests.program.v2.swept_programs import (
    SOCCFG,
    HandWritten,
    NativeLow,
    assert_native_points,
    assert_written_points,
)
from tests.program.v2.timing_support import recompile
from tests.program.v2.wave_observations import (
    analyze,
    assert_scalar_shots,
)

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
        SOCCFG,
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
        builder = TimelineBuilder(SOCCFG, reps=2, relax_delay=1.0)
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
    "loop, message", [("missing", "not declared"), ("point", "iterations")]
)
def test_literal_time_operand_requires_a_matching_loop(loop: str, message: str) -> None:
    prog = HandWritten(lambda prog: None)
    with pytest.raises(ValueError, match=message):
        prog.table_operand(CycleTable(loop, (1, 1)))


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

    def body(prog: HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        for words in ([20, 31, 47], [27, 38, 54], [15, 26, 42]):
            prog.delay(prog.cycles(words))
            prog.pulse(ch=1, name="x", t=prog.cycles([word + 300 for word in words]))
            prog.trigger(ros=[0], t=prog.cycles([word + 9 for word in words]))
            prog.delay(1.0)

    prog = HandWritten(body)
    assert _words(prog) == 3
    assert_written_points(body)


def test_equal_tables_on_different_loops_share_memory_but_not_registers() -> None:
    def build(second: str) -> TimelineProgramV2:
        builder = TimelineBuilder(SOCCFG, reps=1, relax_delay=1.0)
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


def test_a_body_that_rewrites_a_wave_still_plays_the_table_next() -> None:
    gains = [0.125, 0.25, 0.375]

    def body(prog: HandWritten) -> None:
        gain = prog.at_point(gains)
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=gain, length=0.1
        )
        prog.pulse(ch=1, name="x", t=0)
        wave = prog.pulses["x"].get_wavenames()[0]
        prog.read_wmem(name=wave)
        prog.write_reg(dst="w_gain", src=0)
        prog.write_wmem(name=wave)

    assert_written_points(body, reps=2)


@pytest.mark.parametrize("base", [HandWritten, NativeLow])
def test_program_hook_owns_its_registers_during_native_timing(base) -> None:
    owned: list[str] = []

    class WithHook(base):
        def set_timestamp(self, val, gen_ch=None, ro_ch=None) -> None:
            super().set_timestamp(val, gen_ch=gen_ch, ro_ch=ro_ch)
            if gen_ch == 1:
                owned.extend(
                    self.add_reg(init=TableRawParam("point", [20, 31, 47]))
                    for _ in range(2)
                )

    def body(prog: HandWritten | NativeLow) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.pulse(ch=1, name="x", t=0)

    WithHook(body)
    assert len(set(owned)) == 2


def test_author_registers_with_equal_tables_stay_separate() -> None:
    names: list[str] = []

    def body(prog: HandWritten) -> None:
        names[:] = [
            prog.add_reg(init=TableRawParam("point", [20, 31, 47])) for _ in range(2)
        ]

    HandWritten(body)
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
        builder = TimelineBuilder(SOCCFG, reps=1, initial_delay=0, relax_delay=1.0)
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
    def body(prog: HandWritten | NativeLow) -> None:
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
        else [NativeLow(body, point=i).first_gain() for i in range(3)]
    )
    assert gains(analyze(HandWritten(body, reps=2)).shots) == words * 2
    assert gains(NativeLow(body).relative_shots()) == words * 2


@pytest.mark.parametrize("uneven", [False, True])
def test_all_wave_fields_follow_their_words_on_both_programs(uneven: bool) -> None:
    rows = [
        (100, 30, 10, 50, 40, 1),
        (110, 25, 12, 55, 44, 2),
        (135, 10, 19, 67, 53, 4) if uneven else (120, 20, 14, 60, 48, 3),
    ]

    def body(prog: HandWritten | NativeLow) -> None:
        wave = Waveform(0, 0, 0, 0, 0, 0)
        fields = ("freq", "phase", "env", "gain", "length", "conf")
        for field, words in zip(fields, zip(*rows, strict=True), strict=True):
            setattr(wave, field, TableRawParam("point", words))
        prog.add_raw_pulse("x", [wave], gen_ch=1)
        # Register playback does not ask native QICK to order a table length.
        prog.add_reg(name="address")
        prog.write_reg(dst="address", src=0)
        prog.pulse_by_reg(1, "address")

    for prog in (HandWritten(body, reps=2), NativeLow(body)):
        shots = (
            analyze(prog).shots
            if isinstance(prog, HandWritten)
            else prog.relative_shots()
        )
        assert [e.wave_words for shot in shots for e in shot.events] == rows * 2
        # Only env and conf need loads for even steps.
        memory = prog.compile_datamem()
        assert memory is not None and len(memory) == (18 if uneven else 6)


def test_wave_and_register_share_words_but_update_on_their_own_loop() -> None:
    words = (20, 31, 47)

    class Nested(HandWritten):
        def _initialize(self, cfg: None) -> None:
            super()._initialize(cfg)
            self.add_loop("inner", 3)

    def body(prog: HandWritten) -> None:
        outer = TableRawParam("point", words)
        inner = TableRawParam("inner", words)
        prog.add_reg(name="also", init=inner)
        prog.add_raw_pulse("x", [Waveform(outer, inner, 0, 50, 40, 0)], gen_ch=1)
        prog.pulse(ch=1, name="x", t=0)

    prog = Nested(body)
    for rebuild in (False, True):
        if rebuild:
            recompile(prog)
        np.testing.assert_array_equal(prog.compile_datamem(), [31, 47, 20])
        assert [e.wave_words for s in analyze(prog).shots for e in s.events] == [
            (freq, phase, 0, 50, 40, 0) for freq in words for phase in words
        ]
        loops = {
            inst.name: inst.info
            for record in prog.compiled_stream.records
            if isinstance(inst := record.instruction, MetaInst)
            and inst.type == "LOOP_START"
        }
        assert loops["point"]["tables"] == {0: {0: 0}}
        assert loops["point"]["register_tables"] == {}
        assert loops["inner"]["tables"] == {0: {1: 0}}
        assert loops["inner"]["register_tables"] == {
            prog.reg_dict["also"].full_addr(): {"offset": 0, "values": words}
        }


def test_a_field_equal_at_every_point_uses_no_data_memory() -> None:
    """QICK's loop end cannot step conf, and a constant field needs no step."""

    def body(prog: HandWritten) -> None:
        # QICK annotates conf as int, but compiles a swept word in any field.
        conf: Any = TableRawParam("point", [3, 3, 3])
        prog.add_raw_pulse("x", [Waveform(0, 0, 0, 100, 40, conf)], gen_ch=1)
        prog.pulse(ch=1, name="x", t=0)

    prog = HandWritten(body)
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

    def body(prog: HandWritten) -> None:
        raw = TableRawParam("point", words, par=par)
        if also == "register":
            prog.add_reg(name="also", init=raw)
        freq, phase = (raw if also == field else 0 for field in ("freq", "phase"))
        prog.add_raw_pulse("x", [Waveform(freq, phase, 0, raw, 40, 0)], gen_ch=1)
        prog.pulse(ch=1, name="x", t=0)

    prog = HandWritten(body, reps=2)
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
        builder = TimelineBuilder(SOCCFG, reps=1, initial_delay=0, relax_delay=1.0)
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


def _declare_addressed_pulse(prog: HandWritten | NativeLow, address: str) -> None:
    prog.add_pulse(
        ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
    )
    prog.add_reg(name=address)
    prog.write_reg(dst=address, src=0)


def test_pulses_by_register_share_one_swept_start() -> None:
    def build(count: int, point: int | None = None) -> HandWritten:
        def body(prog: HandWritten) -> None:
            _declare_addressed_pulse(prog, "address")
            for _ in range(count):
                prog.pulse_by_reg(1, "address", t=prog.cycles([20, 31, 47]))
                prog.delay(1.0)

        return HandWritten(body, point=point)

    assert len(build(16).reg_dict) == len(build(1).reg_dict)
    scalar = [analyze(build(16, point)).shots[0] for point in range(3)]
    assert_scalar_shots(analyze(build(16)), scalar)


def _native_waits(count: int) -> Callable[[NativeLow], None]:
    """Advance by 20, 30 and 40 cycles, count times, before one tone."""

    def body(prog: NativeLow) -> None:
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
    few, many = (NativeLow(_native_waits(count)) for count in (1, 16))
    assert len(many.reg_dict) == len(few.reg_dict)
    for tag in ("wait0", "wait15"):
        times = many.get_time_param(tag, "t", as_array=True)
        assert np.ravel(times).tolist() == pytest.approx(
            [cycles / TPROC_MHZ for cycles in (20, 30, 40)]
        )
    assert_native_points(_native_waits(16))


@pytest.mark.parametrize(
    ("gains", "words"),
    [([0.125, 0.25, 0.375], 0), ([0.1, 0.5, 0.2], 3)],
    ids=["even", "uneven"],
)
def test_the_low_level_program_stores_wave_tables_once(
    gains: list[float], words: int
) -> None:
    def body(prog: NativeLow) -> None:
        gain = prog.at_point(gains)
        for name in ("x", "y"):
            prog.add_pulse(
                ch=1, name=name, style="const", freq=80, phase=0, gain=gain, length=0.1
            )
            prog.pulse(ch=1, name=name, t="auto")

    prog = NativeLow(body)
    memory = prog.compile_datamem()
    assert (0 if memory is None else len(memory)) == words
    assert_native_points(body)


@pytest.mark.parametrize("program", [HandWritten, NativeLow])
@pytest.mark.parametrize("address", ["address", "time_sum_0"])
def test_register_pulses_a_constant_apart_share_one_table(
    program: type[HandWritten | NativeLow],
    address: str,
) -> None:
    def body(prog: HandWritten | NativeLow) -> None:
        _declare_addressed_pulse(prog, address)
        assert prog.add_reg(name=address, allow_reuse=True) == address
        for start in (0, 5, 300):
            prog.pulse_by_reg(1, address, t=prog.cycles([20, 31, 47], start))
            prog.delay(1.0)

    if program is HandWritten:
        assert_written_points(body)
    else:
        assert_native_points(body)
    memory = program(body).compile_datamem()
    assert memory is not None and len(memory) == 3


@pytest.mark.parametrize("last", [2**31 - 11, 2**31 - 1])
def test_even_time_table_uses_dmem_only_if_the_extra_step_overflows(last: int) -> None:
    def body(prog: HandWritten | NativeLow) -> None:
        _declare_addressed_pulse(prog, "address")
        prog.pulse_by_reg(1, "address", t=prog.cycles([last - 20, last - 10, last]))

    assert_native_points(body)
    assert_written_points(body)
    for prog in (HandWritten(body), NativeLow(body)):
        memory = prog.compile_datamem()
        if last + 10 >= 2**31:
            assert memory is not None and len(memory) == 3
        else:
            assert memory is None


def _uneven_gain(prog: NativeLow) -> None:
    gain = prog.at_point([0.1, 0.5, 0.2])
    prog.add_pulse(
        ch=1, name="x", style="const", freq=80, phase=0, gain=gain, length=0.1
    )
    prog.pulse(ch=1, name="x", t=0)


def test_recompiling_gives_the_same_shots_at_the_same_cost() -> None:
    swept, low = _build(_parallel_tones(3, 0.01), 4), NativeLow(_uneven_gain)

    def observe() -> tuple[object, ...]:
        costs = [(len(p.reg_dict), p.compile_datamem()) for p in (swept, low)]
        return str(costs), analyze(swept), low.relative_shots()

    first = observe()
    recompile(swept)
    recompile(low)
    assert observe() == first
