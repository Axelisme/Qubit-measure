"""Table times in hand-written programs.

Every shot is compared with the program built for its point, never with another sweep.
"""

from collections.abc import Sequence

import numpy as np
import pytest
from qick.asm_v2 import (
    Delay,
    Pulse,
    QickParam,
    QickSweep1D,
    ReadWmem,
    Trigger,
    WriteReg,
    WriteWmem,
)
from zcu_tools.program.v2 import (
    TableParam,
    ir,
)

from tests.program._profiles import GEN_MHZ, TPROC_MHZ
from tests.program.v2.swept_programs import (
    HandWritten,
    NativeLow,
    assert_written_points,
)
from tests.program.v2.timing_support import recompile
from tests.program.v2.wave_observations import (
    analyze,
)


class _TimeAsGain(Pulse):
    """Encode each resolved start in the waveform, independently of QICK's t_regs."""

    __slots__ = ("offset",)

    def __init__(self, name: str, offset: int):
        super().__init__(ch=1, name=name, t="auto", tag=None)
        self.offset = offset

    def preprocess(self, prog) -> None:
        super().preprocess(prog)
        self.start = prog.us2cycles(float(self.get_time_param("t")))

    def translate(self, prog) -> None:
        wave = prog.pulses[self.name].get_wavenames()[0]
        ReadWmem(name=wave).translate(prog)
        WriteReg(dst="w_gain", src=self.start + self.offset).translate(prog)
        WriteWmem(name=wave).translate(prog)
        super().translate(prog)


@pytest.mark.parametrize("custom", [False, True])
def test_auto_pulse_occurrences_match_two_separate_pulses(custom: bool) -> None:
    def pulse() -> Pulse:
        return (
            _TimeAsGain("x", 5) if custom else Pulse(ch=1, name="x", t="auto", tag=None)
        )

    def build(reuse: bool) -> tuple[HandWritten, NativeLow]:
        def body(prog: HandWritten | NativeLow) -> None:
            prog.add_pulse(
                ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
            )
            first = pulse()
            prog.append_macro(first)
            prog.append_macro(first if reuse else pulse())

        return HandWritten(body), NativeLow(body)

    timeline, low = build(True)
    separate, low_separate = build(False)
    assert analyze(timeline).shots == analyze(separate).shots
    assert low.relative_shots() == low_separate.relative_shots()
    assert _cost(timeline) == _cost(separate)
    assert _cost(low) == _cost(low_separate)
    if custom:
        for shot in (analyze(timeline).shots[0], low.relative_shots()[0]):
            for event in shot.events:
                assert event.wave_words is not None
                assert event.wave_words[3] == event.cycle - shot.start_cycle + 5


def _cost(prog: HandWritten | NativeLow) -> tuple[int, int]:
    data = prog.compile_datamem()
    return len(prog.reg_dict), 0 if data is None else len(data)


@pytest.mark.parametrize("kind", ["delay", "trigger"])
def test_one_native_object_appended_twice_keeps_both_times(kind: str) -> None:
    """Each occurrence reads its time from the register its own sum was formed in."""

    def body(prog: HandWritten, reuse: bool = True) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.add_reg("wait")
        prog.delay(prog.cycles([20, 31, 47]))
        time = prog.cycles([25, 36, 52])

        def operation() -> Delay | Trigger:
            if kind == "delay":
                return Delay(t=time, auto=False, tag=None)
            return Trigger(
                ros=[0], pins=[], tts=[], t=time, width=0.01, ddr4=False, mr=False
            )

        native = operation()
        prog.append_macro(native)
        prog.delay(60 / TPROC_MHZ)
        # This end takes over the register that held the first sum.
        prog.write_reg("wait", 900)
        prog.timeline_inc("wait", range_hint=(800, 1000))
        prog.append_macro(native if reuse else operation())
        prog.delay_by_timeline()
        prog.pulse(ch=1, name="x", t=0)

    assert_written_points(body)
    reused = HandWritten(body)
    separate = HandWritten(lambda prog: body(prog, reuse=False))
    assert analyze(reused).shots == analyze(separate).shots
    assert (
        reused.ro_chs[0]["trigs"]
        == separate.ro_chs[0]["trigs"]
        == (2 if kind == "trigger" else 0)
    )
    assert _cost(reused) == _cost(separate)


def _parallel_lengths(
    prog: HandWritten, first: float | QickParam, second: float | QickParam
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
    def body(prog: HandWritten) -> None:
        _parallel_lengths(prog, prog.cycles([40, 80, 60]), prog.cycles(second))

    assert_written_points(body)


def test_one_module_may_mix_a_table_length_with_a_linear_one() -> None:
    def body(prog: HandWritten) -> None:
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

    for point, shot in enumerate(analyze(HandWritten(body)).shots):
        (scalar,) = analyze(HandWritten(body, point=point)).shots
        # A linear sweep truncates its step, so its end may round up once more.
        assert last_start(shot) - last_start(scalar) in (0, 1)


@pytest.mark.parametrize("second", [None, "auto"])
@pytest.mark.parametrize("timeline", [None, "default"])
def test_a_table_start_accepts_a_table_length(
    timeline: str | None, second: str | None
) -> None:
    def body(prog: HandWritten) -> None:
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

    assert_written_points(body)


def test_a_repeated_pulse_accepts_a_table_start_and_length() -> None:
    def body(prog: HandWritten) -> None:
        length = prog.cycles([round(w * TPROC_MHZ / GEN_MHZ) for w in [40, 80, 60]])
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=length
        )
        with prog.repeat("turn", 2, timeline="default"):
            prog.append_macro(Pulse(ch=1, name="x", t=prog.cycles([200, 90, 130])))
            prog.timeline_inc(600 / TPROC_MHZ)
            prog.delay_by_timeline()

    assert_written_points(body)


@pytest.mark.parametrize("origin", ["zero", "linear", "table"])
def test_config_and_trigger_keep_each_output_time_and_width(origin: str) -> None:
    def body(prog: HandWritten) -> None:
        prog.add_readoutconfig(0, "ro", freq=100)
        if origin == "linear" and prog.point is None:
            prog.timeline_inc(QickSweep1D("point", 10 / TPROC_MHZ, 30 / TPROC_MHZ))
        else:
            prog.timeline_inc(prog.cycles(starts))
        prog.send_readoutconfig(
            0,
            "ro",
            timeline="default",
            tag="config",
            t=prog.at_point([v / TPROC_MHZ for v in (3.2, 6.3, 1.1)]),
        )
        prog.trigger(
            [0],
            timeline="default",
            tag="edge",
            t=2.2 / TPROC_MHZ,
            width=prog.at_point([v / TPROC_MHZ for v in (2.1, 1.1, 5.3)]),
        )
        prog.send_readoutconfig(
            0, "ro", timeline="default", tag="next", t=1.2 / TPROC_MHZ
        )

    starts = {"zero": [0, 0, 0], "linear": [10, 20, 30], "table": [13, 57, 33]}[origin]
    prog = HandWritten(body, reps=2)
    config = np.array(starts) + [4, 7, 2]
    edge = config + 3
    width = np.array([3, 2, 6])
    for tag, name, expected in (
        ("config", "t", config),
        ("edge", "t", edge),
        ("edge", "width", width),
        ("next", "t", edge + width + 2),
    ):
        actual = prog.get_time_param(tag, name, as_array=True)
        assert np.ravel(actual) * TPROC_MHZ == pytest.approx(expected)
    assert prog.ro_chs[0]["trigs"] == 1
    assert_written_points(body, reps=2)


def test_linear_trigger_start_and_table_width_advance_to_each_falling_edge() -> None:
    def body(prog: HandWritten) -> None:
        t = (
            QickSweep1D("point", 10 / TPROC_MHZ, 30 / TPROC_MHZ)
            if prog.point is None
            else (10 + 10 * prog.point) / TPROC_MHZ
        )
        prog.trigger([0], t=t, width=prog.cycles([3, 2, 6]), timeline="default")

    assert_written_points(body)


def test_a_window_accepts_a_table_start_and_width() -> None:
    def body(prog: HandWritten) -> None:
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

    assert_written_points(body)


def test_an_undeclared_pulse_is_named_even_at_a_table_start() -> None:
    def body(prog: HandWritten) -> None:
        prog.append_macro(Pulse(ch=1, name="missing", t=prog.cycles([20, 31, 47])))

    with pytest.raises(RuntimeError, match="missing"):
        HandWritten(body)


def test_tag_queries_belong_to_the_compiled_occurrence() -> None:
    played = Pulse(ch=1, name="x", t=0, tag="start")

    def body(prog: HandWritten | NativeLow) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.append_macro(played)

    for program in (HandWritten, NativeLow):
        played.t = QickSweep1D("point", 20 / TPROC_MHZ, 40 / TPROC_MHZ)
        first = program(body)
        played.t = 80 / TPROC_MHZ
        second = program(body)
        assert second.get_time_param("start", "t") * TPROC_MHZ == pytest.approx(80)
        values = first.get_time_param("start", "t", as_array=True)
        assert np.ravel(values) * TPROC_MHZ == pytest.approx([20, 30, 40])
        recompile(first)
        assert first.get_time_param("start", "t") * TPROC_MHZ == pytest.approx(80)
        assert np.ravel(values) * TPROC_MHZ == pytest.approx([20, 30, 40])


def test_one_pulse_object_keeps_its_sweep_in_every_build() -> None:
    played = Pulse(ch=1, name="pending", t=TableParam("point", [0.1, 0.5, 0.3]))

    def body(prog: HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.append_macro(played)
        played.name = "x"

    prog = HandWritten(body)
    first = analyze(prog)
    recompile(prog)
    assert analyze(prog) == first


def test_a_pulse_object_may_change_until_the_program_is_built() -> None:
    def body(prog: HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        played = Pulse(ch=1, name="x", t=0)
        prog.append_macro(played)
        played.t = 20 / TPROC_MHZ

    for shot in analyze(HandWritten(body)).shots:
        (start,) = [e.cycle - shot.start_cycle for e in shot.events]
        assert start == 20


@pytest.mark.parametrize("swept", ["origin", "offset"])
def test_a_zero_table_keeps_the_rounding_of_a_window_tail(swept: str) -> None:
    """A tail of 1.4 cycles after a whole start rounds down, as for one point."""

    def body(prog: HandWritten) -> None:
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

    assert_written_points(body)


def _window(prog: HandWritten, words: Sequence[int]) -> None:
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

    def body(prog: HandWritten) -> None:
        prog.timeline_inc(prog.cycles(origin))
        _window(prog, offset)
        if later:
            prog.delay_by_timeline()
            prog.timeline_inc(prog.cycles(later))

    assert_written_points(body, reps=2)


def test_an_adc_tail_after_two_tables_still_rounds_up() -> None:
    """The documented rule for a trigger start that is no longer one table."""

    def body(prog: HandWritten) -> None:
        prog.timeline_inc(prog.cycles([20, 31, 47]))
        _window(prog, [0, 3, 5])

    def wait(prog: HandWritten) -> str:
        (literal,) = [i["TIME"] for i in prog.prog_list if i["CMD"] == "WAIT"]
        return str(literal)

    prog = HandWritten(body)
    for point, shot in enumerate(analyze(prog).shots):
        scalar = HandWritten(body, point=point)
        assert wait(prog) == wait(scalar)
        (expected,) = analyze(scalar).shots
        late = (shot.end_cycle - shot.start_cycle) - (
            expected.end_cycle - expected.start_cycle
        )
        assert late in (0, 1)


def test_events_farther_apart_than_an_instruction_literal_keep_their_times() -> None:
    gap = 2**24

    def body(prog: HandWritten) -> None:
        prog.add_pulse(
            ch=1, name="x", style="const", freq=80, phase=0, gain=0.2, length=0.1
        )
        prog.fork("default", into=["near", "far"])
        prog.timeline_inc(prog.cycles([20, 31, 47]), timeline="near")
        prog.timeline_inc(prog.cycles([w + gap for w in (20, 31, 47)]), timeline="far")
        prog.pulse(ch=1, name="x", t=0, timeline="near")
        prog.pulse(ch=1, name="x", t=0, timeline="far")

    assert_written_points(body)


@pytest.mark.parametrize("gap", [2**23 - 1, 2**23, 2**23 + 1])
def test_repeat_steps_back_by_about_an_instruction_literal(gap: int) -> None:
    """Channels interleave, so an event may lie far before the previous one."""
    starts = [(0, 100), (0, 5_000_000), (1, 5_000_000 - gap), (1, 100), (0, 5_000_100)]
    origins = [5_000_020, 5_000_031, 5_000_047]

    def body(prog: HandWritten) -> None:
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

    for origin, shot in zip(origins, analyze(HandWritten(body)).shots, strict=True):
        assert [
            e.cycle - shot.start_cycle for e in shot.events if e.kind == "wave"
        ] == [origin + turn * 5_000_143 + t for turn in range(2) for _ch, t in starts]
        assert shot.body_end_cycle - shot.start_cycle == origin + 2 * 5_000_143


@pytest.mark.parametrize("program", [HandWritten, NativeLow])
def test_a_table_time_beyond_the_cycle_counter_is_refused(
    program: type[HandWritten | NativeLow],
) -> None:
    """The second table lies 8 cycles after the first, and only it is too late."""

    def body(prog: HandWritten | NativeLow) -> None:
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

    def body(prog: NativeLow) -> None:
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
        NativeLow(body)
