"""What swept values cost in registers and data memory, and that sharing keeps every point.

Costs are the declared registers and compiled data-memory words. Timing and waveform
words are compared with programs built for one point, never with another sweep.
"""

from collections.abc import Callable, Sequence

import pytest
from qick.asm_v2 import QickParam
from zcu_tools.program.v2 import (
    SweepCfg,
    TableParam,
    TableRawParam,
    TimelineBuilder,
    TimelineProgramV2,
)
from zcu_tools.program.v2.modules import LoadValue
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg

from tests.program._profiles import GEN_MHZ, TPROC_MHZ, load_soccfg
from tests.program.v2.timing_support import recompile
from tests.program.v2.wave_observations import analyze, assert_scalar_shots

_SOCCFG = load_soccfg(7, 1)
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
    few, many = (_build(_parallel_tones(n, post), 4) for n in (2, 6))
    assert len(many.reg_dict) == len(few.reg_dict)
    _assert_each_point(_parallel_tones(6, post), 4)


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

    once, unrolled = build(1), build(12)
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


def _length_and_post(builder, cycles) -> None:
    _tone(builder, 0, "swept", cycles([81, 200, 130]), post=cycles([50, 11, 90]))
    _tone(builder, 1, "after")


@pytest.mark.parametrize(
    "author",
    [
        _length_then_waits,
        _delays_within_a_tone,
        _length_after_a_delay_within_a_tone,
        _length_and_post,
    ],
)
def test_two_tables_on_one_loop_combine_point_by_point(author: Author) -> None:
    _assert_each_point(author, 3)


class _HandWritten(TimelineProgramV2):
    """Run one body over a three-point table sweep, or only at one of its points."""

    def __init__(
        self,
        body: Callable[["_HandWritten"], None],
        *,
        point: int | None = None,
        reps: int = 1,
    ):
        self._author = body
        self._point = point
        super().__init__(_SOCCFG, reps=reps, initial_delay=0, relax_delay=1.0)

    def at_point(self, values: list[float]) -> float | TableParam:
        return (
            TableParam("point", values) if self._point is None else values[self._point]
        )

    def cycles(self, words: Sequence[int]) -> float | TableParam:
        return self.at_point([word / TPROC_MHZ for word in words])

    def _initialize(self, cfg: None) -> None:
        if self._point is None:
            self.add_loop("point", 3)
        self.declare_gen(ch=1, nqz=1)
        self.declare_readout(ch=0, length=1 / _SOCCFG["readouts"][0]["f_output"])

    def _body(self, cfg: None) -> None:
        self._author(self)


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

    swept = analyze(_HandWritten(body, reps=2))
    scalar = [analyze(_HandWritten(body, point=point)).shots[0] for point in range(3)]
    assert_scalar_shots(swept, scalar * 2)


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

    swept = analyze(_HandWritten(body))
    scalar = [analyze(_HandWritten(body, point=point)).shots[0] for point in range(3)]
    assert_scalar_shots(swept, scalar)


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

    swept = analyze(_HandWritten(body, reps=2))
    scalar = [analyze(_HandWritten(body, point=point)).shots[0] for point in range(3)]
    assert_scalar_shots(swept, scalar * 2)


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


def test_recompiling_gives_the_same_binary() -> None:
    prog = _build(_parallel_tones(3, 0.01), 4)
    first = {name: list(words) for name, words in prog.binprog.items() if words}
    recompile(prog)
    assert first == {name: list(words) for name, words in prog.binprog.items() if words}
