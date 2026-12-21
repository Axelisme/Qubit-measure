"""Repeat boundaries through native compilation and linked timing analysis."""

from collections.abc import Callable
from contextlib import nullcontext
from math import ceil

import pytest
from qick.asm_v2 import Macro, Pulse, QickSweep1D, WriteReg
from zcu_tools.program.v2 import TableParam
from zcu_tools.program.v2.timeline import CycleBounds, TimelineProgramV2

from tests.program._profiles import GEN_MHZ, RO_MHZ, TPROC_MHZ, load_soccfg
from tests.program._timing_expectations import (
    generator_duration,
    runtime_cycles,
    tproc_ceil,
)
from tests.program.v2.timing_support import shots as _shots
from tests.program.v2.timing_support import waves as _waves

PROFILE = load_soccfg(2, 1)
PULSE_END = tproc_ceil(PROFILE, generator_duration(PROFILE, 25 / GEN_MHZ))
SHORT_END = tproc_ceil(PROFILE, generator_duration(PROFILE, 5 / GEN_MHZ))
LONG_END = tproc_ceil(PROFILE, generator_duration(PROFILE, 125 / GEN_MHZ))


def _program(
    body: Callable[[TimelineProgramV2], None],
    initialize: Callable[[TimelineProgramV2], None] | None = None,
    *,
    reps: int = 1,
    fabric_clock: float | None = None,
) -> TimelineProgramV2:
    class Program(TimelineProgramV2):
        def _initialize(self, cfg):
            for ch in range(2):
                self.declare_gen(ch, nqz=1)
                self.add_pulse(
                    ch,
                    f"p{ch}",
                    style="const",
                    freq=1000,
                    phase=0,
                    gain=0.5,
                    length=25 / GEN_MHZ,
                )
            if initialize is not None:
                initialize(self)

        def _body(self, cfg):
            body(self)

    profile = load_soccfg(2, 1)
    if fabric_clock is not None:
        profile["gens"][0]["f_fabric"] = fabric_clock
    return Program(profile, reps=reps, initial_delay=0, relax_delay=0)


class _CountRegister(Macro):
    def __init__(self, value: int):
        self.value = value

    def preprocess(self, prog):
        prog.add_reg("count")

    def translate(self, prog):
        WriteReg(dst="count", src=self.value).translate(prog)


def _register_initialize(prog: TimelineProgramV2, value: int = 3):
    prog.append_macro(_CountRegister(value))
    prog.add_pulse(
        0,
        "short",
        style="const",
        freq=1000,
        phase=0,
        gain=0.5,
        length=5 / GEN_MHZ,
    )


@pytest.mark.parametrize("tail_sync", [False, True])
@pytest.mark.parametrize("position", ["before_write", "after_zero_path", "branch_path"])
def test_repeat_table_definition_must_dominate_its_time_consumer(position, tail_sync):
    from zcu_tools.program.v2.modules import LoadValue

    loader = LoadValue("time", [5, 10], "r", "loaded")

    def initialize(prog):
        prog.add_reg("count")
        prog.add_loop("scan", 2)
        prog.declare(loader)

    def body(prog):
        prog.write_reg("count", 0)
        with prog.repeat("r", "count", range_hint=(0, 2)):
            if position == "before_write":
                prog.timeline_inc("loaded")
            if position == "branch_path":
                with (
                    prog.branch(by="scan", align_timeline=False) as branch,
                    branch.case(0),
                ):
                    prog.emit(loader)
                prog.timeline_inc("loaded")
            else:
                prog.emit(loader)
            if tail_sync:
                prog.delay_by_timeline()
        if position == "after_zero_path":
            prog.timeline_inc("loaded")

    with pytest.raises(ValueError, match="loaded.*unknown or uninitialized"):
        _program(body, initialize)


def test_repeat_table_index_proof_does_not_cover_the_final_counter_value():
    from zcu_tools.program.v2.modules import LoadValue

    loader = LoadValue("time", [5, 10], "r", "loaded")

    def body(prog):
        with prog.repeat("r", "count", range_hint=(2, 2)):
            prog.emit(loader)
            prog.timeline_inc("loaded")
            prog.delay_by_timeline()
        # The closing shell increments r to 2. Its body index proof cannot
        # justify another lookup into a two-element table after the loop.
        prog.emit(loader)
        prog.timeline_inc("loaded")

    def initialize(prog):
        _register_initialize(prog, value=2)
        prog.declare(loader)

    with pytest.raises(ValueError, match="r.*(uninitialized|index dependency)"):
        _program(body, initialize)


@pytest.mark.parametrize("invalid", ["index_range", "counter_writer"])
def test_repeat_table_index_keeps_range_and_writer_proof(invalid):
    from zcu_tools.program.v2.modules import LoadValue

    loader = LoadValue("time", [5, 10], "r", "loaded")

    class CounterWrite(Macro):
        def translate(self, prog):
            WriteReg(dst="r", src=0).translate(prog)

    def body(prog):
        with prog.repeat(
            "r", "count", range_hint=(0, 3 if invalid == "index_range" else 2)
        ):
            prog.emit(loader)
            prog.timeline_inc("loaded")
            if invalid == "counter_writer":
                prog.append_macro(CounterWrite())
            prog.delay_by_timeline()

    def initialize(prog):
        _register_initialize(prog, value=2)
        prog.declare(loader)

    error = (
        "loaded.*r.*allowed.*0.*1.*actual.*0.*2"
        if invalid == "index_range"
        else "r.*unregistered.*write at instruction"
    )
    with pytest.raises(ValueError, match=error):
        _program(body, initialize)


def test_register_repeat_uses_output_pointer_and_real_scheduling_window():
    def body(prog):
        with prog.repeat("r", "count", range_hint=(1, 10)):
            prog.pulse(0, "p0")
            prog.timeline_inc(12 / TPROC_MHZ)
        prog.pulse(1, "p1", timeline="default")

    prog = _program(body, _register_initialize, reps=2)
    assert [_waves(s) for s in _shots(prog)] == [
        [i * (PULSE_END + 12) for i in range(4)]
    ] * 2
    increments = [
        i
        for i in prog.prog_list
        if i.get("DST") == "s14" and i.get("OP") == f"s14 + #{PULSE_END + 12}"
    ]
    assert 1 <= len(increments) < 32
    for index, inst in enumerate(prog.prog_list):
        if inst in increments:
            assert prog.prog_list[index - 1]["CMD"] == "WPORT_WR"
    assert sum(i["CMD"] == "WPORT_WR" for i in prog.prog_list) < 33


@pytest.mark.parametrize("branch_after", [False, True])
@pytest.mark.parametrize("actual", [0, 3, 8])
@pytest.mark.parametrize("hint", [None, (0, 8)])
def test_external_timeline_places_at_actual_end_after_runtime_control(
    branch_after, actual, hint
):
    def initialize(prog):
        _register_initialize(prog, actual)
        prog.add_loop("scan", 3)

    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        with prog.repeat("r", "count", range_hint=hint):
            prog.timeline_inc(15 / TPROC_MHZ)
            prog.delay_by_timeline()
        if branch_after:
            with prog.branch(
                by="scan", align_timeline=False, timeline="external"
            ) as branch:
                with branch.case(0):
                    prog.timeline_inc(5 / TPROC_MHZ)
                with branch.case(2):
                    prog.timeline_inc(15 / TPROC_MHZ)
        prog.pulse(1, "p1", timeline="external")

    result = _shots(_program(body, initialize, reps=2))
    origin = max(100, actual * 15)
    offsets = [5, 0, 15] if branch_after else [0, 0, 0]
    assert [_waves(shot) for shot in result] == [[origin + t] for t in offsets] * 2
    assert [shot.body_end_cycle - shot.start_cycle for shot in result] == [
        origin + t + PULSE_END for t in offsets
    ] * 2


@pytest.mark.parametrize("branch_after", [False, True])
def test_external_placement_reuses_runtime_control_storage(branch_after):
    def initialize(prog):
        _register_initialize(prog)
        prog.add_loop("scan", 3)

    def build(place):
        def body(prog):
            prog.fork("default", into="external")
            prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
            with prog.repeat("r", "count", range_hint=(0, 8)):
                prog.timeline_inc(15 / TPROC_MHZ)
                prog.delay_by_timeline()
            if branch_after:
                with prog.branch(
                    by="scan", align_timeline=False, timeline="external"
                ) as branch:
                    with branch.case(0):
                        prog.timeline_inc(5 / TPROC_MHZ)
                    with branch.case(2):
                        prog.timeline_inc(15 / TPROC_MHZ)
            if place:
                prog.pulse(1, "p1", timeline="external")

        return _program(body, initialize, reps=2)

    unused, placed = build(False), build(True)
    assert len(placed.reg_dict) == len(unused.reg_dict) <= 16
    # Repeat unrolling and Branch may own dispatch words, never time tables.
    unused_data, placed_data = unused.compile_datamem(), placed.compile_datamem()
    assert (0 if unused_data is None else len(unused_data)) == (
        0 if placed_data is None else len(placed_data)
    )
    for prog, memory in ((unused, unused_data), (placed, placed_data)):
        if memory is not None:
            assert set(int(word) for word in memory) <= {
                int(str(address).lstrip("&")) for address in prog.labels.values()
            }


def test_repeat_fixed_point_matches_explicit_native_reference_loop():
    def body(prog):
        with prog.repeat("r", 2):
            prog.pulse(0, "p0")
            prog.timeline_inc(7 / TPROC_MHZ)
            prog.delay_by_timeline()
        prog.pulse(1, "p1", timeline="default")

    def native_body(prog):
        prog.open_loop(2, name="r")
        prog.pulse(0, "p0", timeline="default")
        prog.timeline_inc(7 / TPROC_MHZ)
        prog.delay_by_timeline()
        prog.close_loop()
        prog.pulse(1, "p1", timeline="default")

    actual = _program(body)
    expected = _program(native_body)
    (shot,) = _shots(actual)
    assert _waves(shot) == [i * (PULSE_END + 7) for i in range(3)]
    assert (shot.body_end_cycle, shot.end_cycle) == (3 * PULSE_END + 14,) * 2
    # Only the native reps/r counters need data registers, not an end carrier.
    assert len(actual.reg_dict) == len(expected.reg_dict) == 2
    assert [
        (inst["C_OP"], inst.get("LIT"))
        for inst in actual.prog_list
        if inst["CMD"] == "TIME"
    ] == [
        (inst["C_OP"], inst.get("LIT"))
        for inst in expected.prog_list
        if inst["CMD"] == "TIME"
    ]
    assert any(
        inst["CMD"] == "TIME"
        and inst["C_OP"] == "inc_ref"
        and inst.get("LIT") == f"#{PULSE_END + 7}"
        for inst in actual.prog_list
    )


@pytest.mark.parametrize("sync_in_middle", [False, True])
def test_repeat_nonfixed_tail_preserves_explicit_reference_position(sync_in_middle):
    def body(prog):
        with prog.repeat("r", 2):
            prog.pulse(0, "p0")
            if sync_in_middle:
                prog.delay_by_timeline()
            prog.timeline_inc(7 / TPROC_MHZ)
        # A native output exposes reference, not the accumulated timeline end.
        prog.pulse(1, "p1")

    prog = _program(body)
    (shot,) = _shots(prog)
    assert _waves(shot) == [
        0,
        PULSE_END + 7,
        2 * PULSE_END + 7 if sync_in_middle else 0,
    ]
    assert (shot.body_end_cycle, shot.end_cycle) == (
        (2 * (PULSE_END + 7), 3 * PULSE_END + 7)
        if sync_in_middle
        else (2 * (PULSE_END + 7),) * 2
    )
    assert len(prog.reg_dict) > 2


@pytest.mark.parametrize("shape", ["nested-scope", "other-timeline"])
def test_repeat_nested_or_other_timeline_sync_keeps_variable_tail(shape):
    def body(prog):
        with prog.repeat("r", 2):
            prog.fork("default", into="local")
            prog.pulse(0, "p0")
            if shape == "nested-scope":
                with prog.timeline("default"):
                    prog.delay_by_timeline()
            else:
                prog.join("default", into="local")
                prog.delay_by_timeline(timeline="local")
        prog.pulse(1, "p1")

    prog = _program(body)
    (shot,) = _shots(prog)
    assert _waves(shot) == [i * PULSE_END for i in range(3)]
    assert (shot.body_end_cycle, shot.end_cycle) == (2 * PULSE_END, 3 * PULSE_END)
    assert len(prog.reg_dict) > 2


def test_repeat_nonzero_entry_warns_without_inserting_reference_advance():
    def body(prog):
        prog.timeline_inc(7 / TPROC_MHZ)
        with prog.repeat("r", 2):
            # Direct native macro exposes the first entry reference.
            prog.append_macro(Pulse(ch=1, name="p1", t=0))
            prog.pulse(0, "p0")
            prog.delay_by_timeline()

    with pytest.warns(UserWarning, match=r"delay_by_timeline\(\).*before.*loop"):
        prog = _program(body)
    (shot,) = _shots(prog)
    assert _waves(shot) == [0, 7, PULSE_END + 7, PULSE_END + 7]
    assert (shot.body_end_cycle, shot.end_cycle) == (2 * PULSE_END + 7,) * 2
    assert len(prog.reg_dict) > 2


@pytest.mark.parametrize("actual", [0, 3])
@pytest.mark.parametrize("hint", [None, (0, 3)])
def test_variable_reference_repeat_resets_count_and_external_debit_each_shot(
    actual, hint
):
    def initialize(prog):
        prog.add_reg("count")

    def body(prog):
        prog.write_reg("count", actual)
        prog.fork("default", into="external")
        prog.timeline_inc(140 / TPROC_MHZ, timeline="external")
        with prog.repeat("r", "count", range_hint=hint):
            prog.pulse(0, "p0")
            prog.delay_by_timeline()
            prog.timeline_inc(7 / TPROC_MHZ)
        prog.join("external", into="default")
        prog.pulse(1, "p1", timeline="default")

    result = _shots(_program(body, initialize, reps=2))
    expected = [i * (PULSE_END + 7) for i in range(3)] + [140] if actual else [140]
    assert [_waves(shot) for shot in result] == [expected] * 2
    assert [shot.body_end_cycle - shot.start_cycle for shot in result] == [
        140 + PULSE_END
    ] * 2
    assert [shot.end_cycle - shot.start_cycle for shot in result] == [
        140 + PULSE_END
    ] * 2


@pytest.mark.parametrize("operation", ["delay_by_timeline", "delay", "delay_auto"])
def test_repeat_allows_explicit_reference_owner_advances_outside_case(operation):
    def body(prog):
        with prog.repeat("r", 2):
            prog.pulse(0, "p0")
            if operation == "delay_by_timeline":
                prog.delay_by_timeline()
            elif operation == "delay":
                prog.delay(PULSE_END / TPROC_MHZ)
            else:
                prog.delay_auto()
        prog.pulse(1, "p1")

    (shot,) = _shots(_program(body))
    assert _waves(shot) == [i * PULSE_END for i in range(3)]
    assert (shot.body_end_cycle, shot.end_cycle) == (2 * PULSE_END, 3 * PULSE_END)


@pytest.mark.parametrize("operation", ["delay_by_timeline", "delay", "delay_auto"])
@pytest.mark.parametrize("nested", [False, True])
def test_case_rejects_reference_owner_advances_through_repeat(operation, nested):
    def initialize(prog):
        prog.add_loop("scan", 2)

    def body(prog):
        with (
            prog.branch(by="scan", align_timeline=False) as cases,
            cases.case(0),
            prog.repeat("r", 2) if nested else nullcontext(),
        ):
            prog.timeline_inc(PULSE_END / TPROC_MHZ)
            if operation == "delay":
                prog.delay(PULSE_END / TPROC_MHZ)
            else:
                getattr(prog, operation)()

    with pytest.raises(ValueError, match="cannot advance reference"):
        _program(body, initialize)


def test_variable_repeat_shadows_default_without_advancing_reference():
    def body(prog):
        with prog.repeat("r", 2):
            prog.pulse(0, "p0")
        # Native, unscoped output still uses the original reference.
        prog.pulse(1, "p1")

    (shot,) = _shots(_program(body))
    assert _waves(shot) == [0, PULSE_END, 0]
    assert (shot.body_end_cycle, shot.end_cycle) == (2 * PULSE_END,) * 2


@pytest.mark.parametrize(
    "align,count,hint,outer",
    [
        (False, 2, None, 2),
        (True, 2, None, 2),
        (False, "count", None, 1),
        (True, "count", None, 1),
        (False, "count", (0, 3), 1),
        (True, "count", (0, 3), 1),
        (False, "count", None, 2),
        (False, "count", (0, 3), 2),
    ],
)
def test_variable_repeat_nested_in_case_preserves_path_times_and_shot_reset(
    align, count, hint, outer
):
    def initialize(prog):
        _register_initialize(prog)
        prog.add_loop("scan", 2)

    def body(prog):
        prog.timeline_inc(14 / TPROC_MHZ)
        with prog.branch(by="scan", align_timeline=align) as cases:
            with (
                cases.case(0),
                prog.repeat("outer", outer) if outer > 1 else nullcontext(),
                prog.repeat("inner", count, range_hint=hint),
            ):
                prog.pulse(0, "p0")
            with cases.case(1):
                prog.timeline_inc(PULSE_END / TPROC_MHZ)
        prog.pulse(1, "p1", timeline="default")

    shots = _shots(_program(body, initialize, reps=2))
    n = 2 if count == 2 else 3
    duration = PULSE_END * outer * n
    case0 = [14 + PULSE_END * i for i in range(outer * n)] + [14 + duration]
    case1 = [14 + (duration if align else PULSE_END)]
    assert [_waves(s) for s in shots] == [case0, case1] * 2
    assert [s.end_cycle - s.start_cycle for s in shots] == [
        14 + PULSE_END + duration,
        14 + PULSE_END + (duration if align else PULSE_END),
    ] * 2


@pytest.mark.parametrize("overlap", ["parallel", "backedge", "nested"])
def test_variable_repeat_proves_same_channel_and_backedge_overlap(overlap):
    def body(prog):
        with (
            prog.repeat("outer", 2),
            prog.repeat("inner", 2) if overlap == "nested" else nullcontext(),
        ):
            prog.fork("default", into="local")
            prog.pulse(0, "p0")
            if overlap == "parallel":
                prog.pulse(0, "p0", timeline="local")
            else:
                # Raw native timing can leave a tail beyond the managed end.
                prog.append_macro(Pulse(ch=0, name="p0", t=PULSE_END / TPROC_MHZ))

    with pytest.raises(ValueError, match="channel 0.*overlap"):
        _program(body)


def test_aligned_case_reconstructs_variable_repeat_with_pulse_and_delay():
    def initialize(prog):
        prog.add_loop("scan", 2)

    def body(prog):
        with prog.branch(by="scan", align_timeline=True) as cases:
            with cases.case(0), prog.repeat("r", 2):
                prog.pulse(0, "p0")
                prog.timeline_inc(5 / TPROC_MHZ)
            with cases.case(1):
                prog.timeline_inc(10 / TPROC_MHZ)
        prog.pulse(1, "p1", timeline="default")

    shots = _shots(_program(body, initialize))
    assert [_waves(s) for s in shots] == [
        [0, PULSE_END + 5, 2 * (PULSE_END + 5)],
        [2 * (PULSE_END + 5)],
    ]
    assert [s.end_cycle - s.start_cycle for s in shots] == [3 * PULSE_END + 10] * 2


@pytest.mark.parametrize("align", [False, True])
def test_branch_inside_variable_repeat_retains_iteration_origin(align):
    def initialize(prog):
        prog.add_loop("scan", 2)

    def body(prog):
        with (
            prog.repeat("r", 2),
            prog.branch(by="scan", align_timeline=align) as cases,
        ):
            for index in range(2):
                with cases.case(index):
                    prog.pulse(0, "p0")
                    prog.timeline_inc((5 + 5 * index) / TPROC_MHZ)
        prog.pulse(1, "p1", timeline="default")

    shots = _shots(_program(body, initialize))
    assert [_waves(s) for s in shots] == (
        [
            [0, PULSE_END + d, 2 * (PULSE_END + d)]
            for d in ([10, 10] if align else [5, 10])
        ]
    )


@pytest.mark.parametrize("safe", [False, True])
def test_outer_reference_repeat_protects_inner_variable_repeat_backedge(safe):
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("outer", 2):
            with prog.repeat("inner", 2):
                prog.pulse(0, "p0")
            if not safe:
                prog.append_macro(Pulse(ch=0, name="p0", t=112 / TPROC_MHZ))
            prog.delay_by_timeline()

    if not safe:
        with pytest.raises(ValueError, match="channel 0.*overlap"):
            _program(body)
    else:
        (shot,) = _shots(_program(body))
        assert _waves(shot) == [i * PULSE_END for i in range(4)]
        assert shot.end_cycle == 4 * PULSE_END


@pytest.mark.parametrize("sync_at_end", [False, True])
def test_repeat_preserves_swept_parent_and_cross_loop_long_pulse(sync_at_end):
    def initialize(prog):
        prog.add_loop("scan", 3)
        prog.add_pulse(
            1, "flux", style="const", freq=1000, phase=0, gain=0.5, length=125 / GEN_MHZ
        )

    def body(prog):
        prog.fork("default", into=["drive", "external"])
        prog.pulse(1, "flux", timeline="external")
        prog.timeline_inc(
            QickSweep1D("scan", 20 / TPROC_MHZ, 40 / TPROC_MHZ), timeline="drive"
        )
        with prog.timeline("drive"):
            if sync_at_end:
                prog.delay_by_timeline()
            with prog.repeat("r", 2):
                prog.pulse(0, "p0", timeline="drive")
                prog.timeline_inc(7 / TPROC_MHZ)
                if sync_at_end:
                    prog.delay_by_timeline()
            prog.pulse(0, "p0", timeline="drive")
        prog.join("external", into="default")
        prog.pulse(1, "p1", timeline="default")

    shots = _shots(_program(body, initialize, reps=2))
    assert [_waves(s) for s in shots] == [
        [0, t, t + PULSE_END + 7, t + 2 * (PULSE_END + 7), LONG_END]
        for t in [20, 30, 40]
    ] * 2
    assert [s.end_cycle - s.start_cycle for s in shots] == [LONG_END + PULSE_END] * 6


def test_zero_entry_synchronized_repeat_accepts_unbounded_selected_start():
    from zcu_tools.program.v2.modules import PulseCfg
    from zcu_tools.program.v2.modules.computed_pulse import ComputedPulse
    from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg

    drive = ComputedPulse(
        "selected",
        val_reg="scan",
        pulses=[
            PulseCfg(
                ch=0,
                nqz=1,
                freq=1000,
                gain=0.5,
                waveform=ConstWaveformCfg(length=n / GEN_MHZ),
            )
            for n in (7, 11)
        ],
    )

    def initialize(prog):
        prog.add_loop("scan", 2)
        prog.add_reg("duration")
        prog.declare(drive)

    def body(prog):
        prog.write_reg_op("duration", "scan", "+", 40)
        with prog.repeat("r", 2):
            prog.timeline_inc("duration")
            prog.emit(drive)
            prog.delay_by_timeline()
        prog.pulse(1, "p1", timeline="default")

    prog = _program(body, initialize, reps=2)
    assert [_waves(s) for s in _shots(prog)] == [
        [
            t,
            2 * t + ceil(runtime_cycles(PROFILE, n)),
            2 * (t + ceil(runtime_cycles(PROFILE, n))),
        ]
        for t, n in ((40, 7), (41, 11))
    ] * 2


@pytest.mark.parametrize("actual", [0, 2])
def test_unbounded_external_timeline_survives_synchronized_repeat(actual):
    def initialize(prog):
        _register_initialize(prog, actual)
        prog.add_loop("scan", 2)
        prog.add_reg("duration")

    def body(prog):
        prog.fork("default", into="external")
        prog.write_reg_op("duration", "scan", "+", 100)
        prog.timeline_inc("duration", timeline="external")
        with prog.repeat("r", "count", range_hint=(0, 3)):
            prog.timeline_inc(10 / TPROC_MHZ)
            prog.delay_by_timeline()
        prog.pulse(1, "p1", timeline="external")

    prog = _program(body, initialize, reps=2)
    assert [_waves(s) for s in _shots(prog)] == [[100], [101]] * 2


def test_variable_repeat_selected_cross_grid_lengths_and_runtime_getters():
    from zcu_tools.program.v2.modules import PulseCfg
    from zcu_tools.program.v2.modules.computed_pulse import ComputedPulse
    from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg

    drive = ComputedPulse(
        "selected",
        val_reg="scan",
        pulses=[
            PulseCfg(
                ch=0,
                nqz=1,
                freq=1000,
                gain=0.5,
                waveform=ConstWaveformCfg(length=n / GEN_MHZ),
            )
            for n in (7, 11)
        ],
    )

    def initialize(prog):
        prog.add_loop("scan", 2)
        prog.declare(drive)

    def body(prog):
        with prog.repeat("r", 2):
            prog.emit(drive, tag="inside")
        prog.timeline_inc(0, tag="after")
        prog.pulse(1, "p1", timeline="default")

    prog = _program(body, initialize)
    assert [_waves(s) for s in _shots(prog)] == [
        [0, ceil(runtime_cycles(PROFILE, n)), 2 * ceil(runtime_cycles(PROFILE, n))]
        for n in (7, 11)
    ]
    with pytest.raises(RuntimeError, match="runtime-only"):
        prog.get_time_param("inside", "t", as_array=True)
    assert prog.get_time_param(
        "after", "t", as_array=True
    ) * TPROC_MHZ == pytest.approx(
        [2 * ceil(runtime_cycles(PROFILE, n)) for n in (7, 11)]
    )


@pytest.mark.parametrize("parent", ["default", "drive"])
def test_repeat_synchronizes_parent_before_first_iteration_and_closes_each_iteration(
    parent,
):
    def body(prog):
        if parent != "default":
            prog.fork("default", into=parent)
        prog.pulse(0, "p0", timeline=parent)
        prog.delay_by_timeline(timeline=parent)
        with prog.repeat("repeat", 2, timeline=parent):
            prog.pulse(0, "p0", timeline=parent)
            prog.timeline_inc(7 / TPROC_MHZ, timeline=parent)
            prog.delay_by_timeline(timeline=parent)
        prog.pulse(0, "p0", timeline=parent)

    (shot,) = _shots(_program(body))
    assert _waves(shot) == [0, PULSE_END, 2 * PULSE_END + 7, 3 * PULSE_END + 14]
    assert (shot.body_end_cycle, shot.end_cycle) == (4 * PULSE_END + 14,) * 2


@pytest.mark.parametrize("advance", [0, 20])
def test_fixed_repeat_rebases_long_external_pulse_and_reuses_parent_and_local_names(
    advance,
):
    def initialize(prog):
        prog.add_loop("scan", 2)
        prog.add_pulse(
            1,
            "flux",
            style="const",
            freq=1000,
            phase=0,
            gain=0.5,
            length=125 / GEN_MHZ,
        )

    def body(prog):
        prog.fork("default", into="flux")
        prog.pulse(1, "flux", timeline="flux")
        prog.timeline_inc(advance / TPROC_MHZ)
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.fork("default", into=["a", "b"])
            prog.pulse(0, "p0", timeline="a")
            prog.timeline_inc(7 / TPROC_MHZ, timeline="a")
            prog.join("a", "b", into="default")
            prog.join("a", "b", into="default")
            prog.delay_by_timeline()
        prog.pulse(1, "p1", timeline="flux")
        prog.fork("default", into="a")
        prog.pulse(0, "p0", timeline="a")

    prog = _program(body, initialize, reps=2)
    shots = _shots(prog)
    assert [_waves(s) for s in shots] == [
        [0, advance, advance + PULSE_END + 7, LONG_END, advance + 2 * (PULSE_END + 7)]
    ] * 4
    assert [s.body_end_cycle - s.start_cycle for s in shots] == [
        LONG_END + PULSE_END
    ] * 4
    assert [s.end_cycle - s.start_cycle for s in shots] == [LONG_END + PULSE_END] * 4
    prog.compile()
    assert _shots(prog) == shots


@pytest.mark.parametrize("inner_parent", ["default", "local"])
def test_nested_repeat_syncs_chosen_parent_and_expires_inner_locals(inner_parent):
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("outer", 2):
            prog.fork("default", into="local")
            prog.timeline_inc(10 / TPROC_MHZ, timeline=inner_parent)
            prog.delay_by_timeline(timeline=inner_parent)
            with prog.repeat("inner", 2, timeline=inner_parent):
                prog.fork(inner_parent, into="inner_local")
                prog.pulse(0, "p0", timeline="inner_local")
                prog.join("inner_local", into=inner_parent)
                prog.delay_by_timeline(timeline=inner_parent)
            prog.fork(inner_parent, into="inner_local")
            prog.pulse(0, "p0", timeline=inner_parent)
            prog.join("local", "inner_local", into="default")
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body))
    assert _waves(shot) == [
        outer * (10 + 3 * PULSE_END) + 10 + inner * PULSE_END
        for outer in range(2)
        for inner in range(3)
    ]
    assert (shot.body_end_cycle, shot.end_cycle) == (2 * (10 + 3 * PULSE_END),) * 2


@pytest.mark.parametrize(
    "operation", ["pulse", "trigger", "delay", "delay_by_timeline", "join", "fork"]
)
def test_repeat_rejects_using_nonparent_external_timeline(operation):
    def body(prog):
        prog.fork("default", into="external")
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            if operation == "pulse":
                prog.pulse(0, "p0", timeline="external")
            elif operation == "trigger":
                prog.trigger(timeline="external")
            elif operation == "delay":
                prog.timeline_inc(0, timeline="external")
            elif operation == "delay_by_timeline":
                prog.delay_by_timeline(timeline="external")
            elif operation == "join":
                prog.join("external", into="default")
            else:
                prog.fork("external", into="local")
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match="external.*timeline"):
        _program(body)


def test_repeat_local_timeline_is_undeclared_after_exit():
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.fork("default", into="local")
            prog.pulse(0, "p0", timeline="local")
            prog.join("local", into="default")
            prog.delay_by_timeline()
        prog.delay_by_timeline(timeline="local")

    with pytest.raises(ValueError, match="local.*fork"):
        _program(body)


def test_fixed_repeat_swept_duration_debits_outer_end_at_each_scan_point():
    def initialize(prog):
        prog.add_loop("scan", 3)

    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.timeline_inc(QickSweep1D("scan", 10 / TPROC_MHZ, 20 / TPROC_MHZ))
            prog.pulse(0, "p0", timeline="default")
            prog.delay_by_timeline()
        prog.pulse(1, "p1", timeline="external")

    shots = _shots(_program(body, initialize, reps=2))
    assert [_waves(s) for s in shots] == [
        [t, 2 * t + PULSE_END, 100] for t in (10, 15, 20)
    ] * 2
    assert [s.body_end_cycle - s.start_cycle for s in shots] == [100 + PULSE_END] * 6
    assert [s.end_cycle - s.start_cycle for s in shots] == [100 + PULSE_END] * 6


def test_fixed_repeat_preserves_crossing_external_floor():
    def initialize(prog):
        prog.add_loop("scan", 3)

    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(30 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.timeline_inc(QickSweep1D("scan", 10 / TPROC_MHZ, 20 / TPROC_MHZ))
            prog.delay_by_timeline()

    result = _shots(_program(body, initialize))
    assert [s.body_end_cycle - s.start_cycle for s in result] == [30, 30, 40]


def test_zero_repeat_syncs_parent_but_does_not_execute_or_declare_body():
    def body(prog):
        prog.pulse(0, "p0", timeline="default")
        prog.delay_by_timeline()
        with prog.repeat("zero", 0):
            prog.fork("default", into="local")
            prog.pulse(1, "p1", timeline="local")
            prog.join("local", into="default")
            prog.delay_by_timeline()
        prog.fork("default", into="local")
        prog.pulse(0, "p0", timeline="local")

    (shot,) = _shots(_program(body))
    assert _waves(shot) == [0, PULSE_END]
    assert (shot.body_end_cycle, shot.end_cycle) == (2 * PULSE_END,) * 2


@pytest.mark.parametrize("count", [-1, True, False])
def test_repeat_rejects_invalid_integer_count(count):
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", count):
            pass
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match="nonnegative integer"):
        _program(body)


@pytest.mark.parametrize(
    "count,hint",
    [
        (2, (1, 3)),
        ("n", (-1, 3)),
        ("n", (3, 2)),
        ("n", (True, 3)),
    ],
)
def test_repeat_rejects_invalid_range_hint(count, hint):
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", count, range_hint=hint):
            pass
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match="range_hint"):
        _program(body)


def test_repeat_register_count_cannot_alias_its_counter():
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("same", "same", range_hint=(0, 3)):
            pass
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match="differ.*counter"):
        _program(body)


def _repeat_pair(
    second: TableParam,
    advance: int = 400,
    *,
    register: bool = False,
) -> TimelineProgramV2:
    def initialize(prog: TimelineProgramV2) -> None:
        prog.add_loop("point", 3)
        if second.loop != "point":
            prog.add_loop(second.loop, 3)
        if register:
            prog.add_reg("count")
        prog.add_pulse(
            0, "drive", style="const", freq=80, phase=0, gain=0.2, length=15 / TPROC_MHZ
        )

    def body(prog: TimelineProgramV2) -> None:
        if register:
            prog.write_reg("count", 2)
        with prog.repeat(
            "pair", "count" if register else 2, range_hint=(0, 2) if register else None
        ):
            prog.fork("default", into=["first", "second"])
            prog.pulse(
                0,
                "drive",
                t=TableParam("point", [20, 80, 150]) / TPROC_MHZ,
                timeline="first",
            )
            prog.pulse(
                0,
                "drive",
                t=second / TPROC_MHZ,
                timeline="second",
            )
            prog.timeline_inc(advance / TPROC_MHZ)
            prog.delay_by_timeline()

    return _program(body, initialize, reps=2, fabric_clock=TPROC_MHZ)


def test_repeat_checks_native_table_pulse_on_independent_length_axis() -> None:
    def initialize(prog: TimelineProgramV2) -> None:
        prog.add_loop("start", 2)
        prog.add_loop("width", 2)
        prog.add_pulse(
            0, "first", style="const", freq=80, phase=0, gain=0.2, length=15 / TPROC_MHZ
        )
        prog.add_pulse(
            0,
            "last",
            style="const",
            freq=80,
            phase=0,
            gain=0.2,
            length=TableParam("width", [15, 22]) / TPROC_MHZ,
        )

    def body(prog: TimelineProgramV2) -> None:
        with prog.repeat("pair", 2):
            prog.pulse(0, "first", t=20 / TPROC_MHZ, timeline="default")
            start = TableParam("start", [38, 39]) / TPROC_MHZ
            prog.append_macro(Pulse(ch=0, name="last", t=start))
            prog.delay_by_timeline()

    # The longest native pulse ends at 60 or 61, past the next start at 55.
    with pytest.raises(ValueError, match="channel 0.*overlap"):
        _program(body, initialize, fabric_clock=TPROC_MHZ)


def test_repeat_compares_pulse_tables_at_the_same_scan_point() -> None:
    result = _shots(_repeat_pair(TableParam("point", [40, 100, 170])))
    assert [_waves(shot) for shot in result] == [
        [20, 40, 420, 440],
        [80, 100, 480, 500],
        [150, 170, 550, 570],
    ] * 2
    assert [shot.body_end_cycle - shot.start_cycle for shot in result] == [800] * 6


@pytest.mark.parametrize("point", range(3))
def test_repeat_rejects_one_cycle_overlap_at_any_scan_point(point: int) -> None:
    starts = [40, 100, 170]
    starts[point] -= 6
    with pytest.raises(ValueError, match="channel 0 pulse overlap"):
        _repeat_pair(TableParam("point", starts))


def test_repeat_does_not_pair_independent_scan_axes() -> None:
    with pytest.raises(ValueError, match="channel 0 pulse overlap"):
        _repeat_pair(TableParam("other", [40, 100, 170]))


def test_register_repeat_allows_touching_within_and_between_iterations() -> None:
    prog = _repeat_pair(TableParam("point", [35, 95, 165]), 30, register=True)
    assert [_waves(shot) for shot in _shots(prog)] == [
        [20, 35, 50, 65],
        [80, 95, 110, 125],
        [150, 165, 180, 195],
    ] * 2


@pytest.mark.parametrize("register", [False, True])
def test_repeat_rejects_overlap_only_on_last_point_backedge(register: bool) -> None:
    with pytest.raises(ValueError, match="channel 0 pulse overlap"):
        _repeat_pair(TableParam("point", [40, 100, 171]), 35, register=register)


@pytest.mark.parametrize("register", [False, True])
def test_repeat_does_not_pair_local_counter_values_across_the_backedge(register):
    from zcu_tools.program.v2.modules import LoadValue

    loader = LoadValue("time", [100, 0], "r", "loaded")

    def initialize(prog):
        prog.declare(loader)
        if register:
            prog.add_reg("count")

    def body(prog):
        if register:
            prog.write_reg("count", 2)
        with prog.repeat(
            "r", "count" if register else 2, range_hint=(2, 2) if register else None
        ):
            prog.fork("default", into="drive")
            prog.emit(loader)
            prog.timeline_inc("loaded", timeline="drive")
            prog.pulse(0, "p0", timeline="drive")
            prog.timeline_inc(40 / TPROC_MHZ)
            prog.delay_by_timeline()

    # The second iteration starts its pulse at 40, before the first one at 100.
    with pytest.raises(ValueError, match="channel 0 pulse overlap"):
        _program(body, initialize)


@pytest.mark.parametrize("first_at_entry", [False, True])
def test_repeat_compares_managed_start_after_the_whole_native_prefix(first_at_entry):
    def initialize(prog):
        prog.add_pulse(
            0, "drive", style="const", freq=80, phase=0, gain=0.2, length=11 / GEN_MHZ
        )

    # Ceil the two consecutive physical lengths together, not separately.
    prefix = tproc_ceil(PROFILE, generator_duration(PROFILE, 22 / GEN_MHZ))
    step = prefix + PULSE_END

    def body(prog):
        if first_at_entry:
            prog.pulse(0, "drive", t=0)
        with prog.repeat("r", 2):
            if not first_at_entry:
                prog.fork("default", into="drive")
                prog.pulse(0, "drive", t=0, timeline="drive")
            prog.append_macro(Pulse(ch=0, name="drive", t="auto"))
            prog.timeline_inc(prefix / TPROC_MHZ)
            prog.pulse(0, "p0", timeline="default")
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body, initialize))
    second = round(11 * TPROC_MHZ / GEN_MHZ)
    starts = [0, second, prefix]
    starts.extend(
        [step + second, step + prefix]
        if first_at_entry
        else [step, step + second, step + prefix]
    )
    assert _waves(shot) == starts


def test_repeat_preserves_trigger_cycles_and_adc_window_closure():
    def initialize(prog):
        prog.declare_readout(0, length=25 / RO_MHZ)

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.trigger([0], t=5 / TPROC_MHZ, width=10 / TPROC_MHZ, timeline="default")
            prog.pulse(0, "p0", timeline="default")
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body, initialize))
    # The named trigger contributes its offset and width, not the ADC tail.
    iteration_end = 15 + PULSE_END
    assert [(e.cycle, e.value) for e in shot.events if e.kind == "data"] == [
        (5, 1),
        (15, 0),
        (iteration_end + 5, 1),
        (iteration_end + 15, 0),
    ]
    assert _waves(shot) == [15, iteration_end + 15]
    assert (shot.body_end_cycle, shot.end_cycle) == (2 * iteration_end,) * 2


@pytest.mark.parametrize("inner_parent", ["default", "local"])
def test_nested_repeat_cannot_use_outer_nonparent_timeline(inner_parent):
    other = "local" if inner_parent == "default" else "default"

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("outer", 2):
            prog.fork("default", into="local")
            prog.delay_by_timeline(timeline=inner_parent)
            with prog.repeat("inner", 2, timeline=inner_parent):
                prog.fork(other, into="forbidden")
                prog.join("forbidden", into=inner_parent)
                prog.delay_by_timeline(timeline=inner_parent)
            prog.join("local", into="default")
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match=f"{other}.*timeline"):
        _program(body)


@pytest.mark.parametrize("actual", [0, 3])
def test_unhinted_register_repeat_preserves_actual_external_end(actual):
    def initialize(prog):
        _register_initialize(prog, actual)

    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count"):
            prog.pulse(0, "short", timeline="default")
            prog.timeline_inc(9 / TPROC_MHZ)
            prog.delay_by_timeline()
        prog.join("external", into="default")
        prog.pulse(1, "p1", timeline="default")

    result = _shots(_program(body, initialize, reps=2))
    expected = [i * (SHORT_END + 9) for i in range(actual)] + [100]
    assert [_waves(s) for s in result] == [expected] * 2
    assert [s.body_end_cycle - s.start_cycle for s in result] == [100 + PULSE_END] * 2


@pytest.mark.parametrize("consumer", ["body", "join", "fork", "delay_by_timeline"])
def test_register_repeat_wait_consumers_use_actual_remaining_end(consumer):
    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(2, 4)):
            prog.pulse(0, "short", timeline="default")
            prog.timeline_inc(9 / TPROC_MHZ)
            prog.delay_by_timeline()
        if consumer == "join":
            prog.join("external", into="default")
            prog.pulse(1, "p1", timeline="default")
        elif consumer == "fork":
            prog.fork("external", into="derived")
            prog.pulse(1, "p1", timeline="derived")
        elif consumer == "delay_by_timeline":
            prog.delay_by_timeline(timeline="external")
            prog.pulse(1, "p1", timeline="external")

    shots = _shots(_program(body, _register_initialize, reps=2))
    # Each iteration advances by the quantized short playback plus nine cycles.
    expected = [i * (SHORT_END + 9) for i in range(3)]
    if consumer != "body":
        expected += [100]
    end = 100 if consumer == "body" else 100 + PULSE_END
    assert [_waves(s) for s in shots] == [expected] * 2
    assert [s.body_end_cycle - s.start_cycle for s in shots] == [end] * 2
    assert [s.end_cycle - s.start_cycle for s in shots] == [end] * 2


@pytest.mark.parametrize("operation", ["pulse", "trigger", "emit", "delay"])
@pytest.mark.parametrize("derive", ["none", "join", "fork"])
def test_register_repeat_external_source_allows_placement_after_deriving_point(
    operation, derive
):
    from zcu_tools.program.v2.modules.delay import SoftDelay

    delay = SoftDelay("delay", 0.01)

    def initialize(prog):
        _register_initialize(prog)
        prog.declare(delay)

    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(2, 4)):
            prog.timeline_inc(15 / TPROC_MHZ)
            prog.delay_by_timeline()
        if derive == "join":
            prog.join("external", into="default")
        elif derive == "fork":
            prog.fork("external", into="derived")
        if operation == "pulse":
            prog.pulse(1, "p1", timeline="external")
        elif operation == "trigger":
            prog.trigger(timeline="external")
        elif operation == "emit":
            prog.emit(delay, timeline="external")
        else:
            prog.timeline_inc(0, timeline="external")

    (shot,) = _shots(_program(body, initialize))
    assert _waves(shot) == ([100] if operation == "pulse" else [])
    expected_end = {
        "pulse": 100 + PULSE_END,
        "trigger": 110,
        "emit": 100 + tproc_ceil(PROFILE, 0.01),
        "delay": 100,
    }[operation]
    assert (shot.body_end_cycle, shot.end_cycle) == (expected_end, expected_end)


def _readout_register_initialize(prog: TimelineProgramV2):
    _register_initialize(prog)
    prog.declare_readout(0, length=0.4)
    prog.add_readoutconfig(0, "ro", freq=100)


def _repeat_with_external_wait(prog: TimelineProgramV2):
    prog.fork("default", into="external")
    prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
    prog.delay_by_timeline()
    with prog.repeat("r", "count", range_hint=(2, 4)):
        prog.timeline_inc(15 / TPROC_MHZ)
        prog.delay_by_timeline()


def _send_config(prog: TimelineProgramV2, offset: int, timeline: str | None):
    prog.send_readoutconfig(0, "ro", t=offset / TPROC_MHZ, timeline=timeline)


@pytest.mark.parametrize("offset", [0, 5])
@pytest.mark.parametrize("transition", ["none", "join", "fork", "partial-native"])
def test_register_repeat_external_source_allows_config_placement(offset, transition):
    def body(prog):
        _repeat_with_external_wait(prog)
        if transition == "join":
            prog.join("external", into="default")
        elif transition == "fork":
            prog.fork("external", into="derived")
        elif transition == "partial-native":
            prog.delay(20 / TPROC_MHZ)
        _send_config(prog, offset, "external")

    (shot,) = _shots(_program(body, _readout_register_initialize))
    assert _waves(shot) == [100 + offset]
    assert (shot.body_end_cycle, shot.end_cycle) == (100 + offset,) * 2


@pytest.mark.parametrize("offset", [0, 5])
@pytest.mark.parametrize("transition", ["join", "fork", "delay_by_timeline", "native"])
def test_register_repeat_ordinary_schedule_point_allows_config_placement(
    offset, transition
):
    def body(prog):
        _repeat_with_external_wait(prog)
        target = "external"
        if transition == "join":
            prog.join("external", into="default")
            target = "default"
        elif transition == "fork":
            prog.fork("external", into="derived")
            target = "derived"
        elif transition == "delay_by_timeline":
            prog.delay_by_timeline(timeline="external")
        else:
            prog.delay(70 / TPROC_MHZ)
        _send_config(prog, offset, target)
        prog.pulse(1, "p1", timeline=target)

    (shot,) = _shots(_program(body, _readout_register_initialize))
    # Sync/join/fork consume the actual remainder55. Native delay70 still
    # advances reference from45 to115. Config is instantaneous.
    origin = 115 if transition == "native" else 100
    assert _waves(shot) == [origin + offset, origin + offset]
    assert (shot.body_end_cycle, shot.end_cycle) == (origin + PULSE_END + offset,) * 2


@pytest.mark.parametrize("offset", [0, 5])
def test_register_repeat_native_config_does_not_place_on_wait_source(offset):
    def body(prog):
        _repeat_with_external_wait(prog)
        _send_config(prog, offset, None)
        prog.pulse(1, "p1", timeline="default")

    (shot,) = _shots(_program(body, _readout_register_initialize))
    assert _waves(shot) == [45 + offset, 45]
    assert (shot.body_end_cycle, shot.end_cycle) == (100, 100)


@pytest.mark.parametrize("actual", [0, 3])
def test_register_repeat_zero_minimum_preserves_parent_scheduling(actual):
    def initialize(prog):
        _register_initialize(prog, actual)

    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(0, 4)):
            prog.pulse(0, "short", timeline="default")
            prog.timeline_inc(9 / TPROC_MHZ)
            prog.delay_by_timeline()
        prog.pulse(0, "p0", timeline="default")

    (shot,) = _shots(_program(body, initialize))
    expected = [i * (SHORT_END + 9) for i in range(actual + 1)]
    assert _waves(shot) == expected
    assert (shot.body_end_cycle, shot.end_cycle) == (100, 100)


@pytest.mark.parametrize("advance", [20, 69])
def test_partial_native_advance_preserves_actual_external_placement(advance):
    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(2, 4)):
            prog.timeline_inc(15 / TPROC_MHZ)
            prog.delay_by_timeline()
        prog.delay(advance / TPROC_MHZ)
        prog.timeline_inc(0, timeline="external")
        prog.pulse(1, "p1", timeline="external")

    (shot,) = _shots(_program(body, _register_initialize))
    expected_start = max(100, 45 + advance)
    assert _waves(shot) == [expected_start]
    assert (shot.body_end_cycle, shot.end_cycle) == (expected_start + PULSE_END,) * 2


@pytest.mark.parametrize("consumer", ["delay_by_timeline", "native", "repeat"])
def test_consuming_full_bound_restores_original_timeline_for_placement(consumer):
    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(2, 4)):
            prog.timeline_inc(15 / TPROC_MHZ)
            prog.delay_by_timeline()
        if consumer == "delay_by_timeline":
            prog.delay_by_timeline(timeline="external")
        elif consumer == "native":
            prog.delay(70 / TPROC_MHZ)
        else:
            prog.delay_by_timeline(timeline="external")
            with prog.repeat("after", 2, timeline="external"):
                prog.pulse(1, "p1", timeline="external")
                prog.delay_by_timeline(timeline="external")
        prog.pulse(1, "p1", timeline="external")

    (shot,) = _shots(_program(body, _register_initialize))
    expected = (
        [100 + i * PULSE_END for i in range(3)]
        if consumer == "repeat"
        else [115 if consumer == "native" else 100]
    )
    end = (
        (100 + 3 * PULSE_END)
        if consumer == "repeat"
        else ((115 if consumer == "native" else 100) + PULSE_END)
    )
    assert _waves(shot) == expected
    assert (shot.body_end_cycle, shot.end_cycle) == (end, end)


def test_native_register_advance_consumes_wait_bound_before_restoring_placement():
    def initialize(prog):
        _register_initialize(prog)
        prog.add_pulse(
            1,
            "flux",
            style="const",
            freq=1000,
            phase=0,
            gain=0.5,
            length=125 / GEN_MHZ,
        )

    def body(prog):
        prog.fork("default", into="external")
        prog.pulse(1, "flux", timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(2, 4)):
            prog.pulse(0, "short", timeline="default")
            prog.timeline_inc(9 / TPROC_MHZ)
            prog.delay_by_timeline()
        prog.delay_reg_auto("count")
        prog.pulse(1, "p1", timeline="external")

    (shot,) = _shots(_program(body, initialize))
    # Consume the remaining physical native tail, then add the actual count.
    assert _waves(shot) == [0, 0, SHORT_END + 9, 2 * (SHORT_END + 9), LONG_END + 3]
    assert (shot.body_end_cycle, shot.end_cycle) == (LONG_END + 3 + PULSE_END,) * 2


def test_register_repeat_swept_duration_proves_latest_wait_at_each_point():
    def initialize(prog):
        _register_initialize(prog)
        prog.add_loop("scan", 3)

    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(2, 4)):
            prog.timeline_inc(QickSweep1D("scan", 10 / TPROC_MHZ, 20 / TPROC_MHZ))
            prog.delay_by_timeline()
        prog.join("external", into="default")
        prog.pulse(1, "p1", timeline="default")

    shots = _shots(_program(body, initialize, reps=2))
    assert [_waves(s) for s in shots] == [[100], [100], [100]] * 2
    assert [s.body_end_cycle - s.start_cycle for s in shots] == [100 + PULSE_END] * 6
    assert [s.end_cycle - s.start_cycle for s in shots] == [100 + PULSE_END] * 6


@pytest.mark.parametrize("consume_after", [False, True])
def test_register_repeat_clamps_crossing_wait_bound_or_partial_consumption(
    consume_after,
):
    def initialize(prog):
        _register_initialize(prog)
        prog.add_loop("scan", 3)

    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(
            (100 if consume_after else 30) / TPROC_MHZ, timeline="external"
        )
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(2, 4)):
            prog.timeline_inc(QickSweep1D("scan", 10 / TPROC_MHZ, 20 / TPROC_MHZ))
            prog.delay_by_timeline()
        if consume_after:
            prog.delay(75 / TPROC_MHZ)

    result = _shots(_program(body, initialize))
    expected = [105, 120, 135] if consume_after else [30, 45, 60]
    assert [s.body_end_cycle - s.start_cycle for s in result] == expected


def test_register_count_updates_and_resets_across_scan_and_shots():
    def initialize(prog):
        _register_initialize(prog)
        prog.add_loop("scan", 3)

    def body(prog):
        prog.write_reg_op("count", "scan", "+", 1)
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat("r", "count", range_hint=(1, 3)):
            prog.pulse(0, "short", timeline="default")
            prog.timeline_inc(9 / TPROC_MHZ)
            prog.delay_by_timeline()
        prog.join("external", into="default")
        prog.pulse(1, "p1", timeline="default")

    prog = _program(body, initialize, reps=2)
    shots = _shots(prog)
    assert [_waves(s) for s in shots] == [
        [i * (SHORT_END + 9) for i in range(count)] + [100] for count in (1, 2, 3)
    ] * 2
    assert [s.body_end_cycle - s.start_cycle for s in shots] == [100 + PULSE_END] * 6
    assert [s.end_cycle - s.start_cycle for s in shots] == [100 + PULSE_END] * 6
    prog.compile()
    assert _shots(prog) == shots


@pytest.mark.parametrize("register_outer", [False, True])
def test_nested_register_repeat_preserves_minimum_advance_for_outer_wait_bound(
    register_outer,
):
    def body(prog):
        prog.fork("default", into="external")
        prog.timeline_inc(100 / TPROC_MHZ, timeline="external")
        prog.delay_by_timeline()
        with prog.repeat(
            "outer",
            "count" if register_outer else 2,
            range_hint=(2, 4) if register_outer else None,
        ):
            prog.fork("default", into="local")
            prog.delay_by_timeline(timeline="local")
            with prog.repeat(
                "inner",
                2 if register_outer else "count",
                timeline="local",
                range_hint=None if register_outer else (2, 4),
            ):
                prog.timeline_inc(15 / TPROC_MHZ, timeline="local")
                prog.delay_by_timeline(timeline="local")
            prog.join("local", into="default")
            prog.delay_by_timeline()
        prog.join("external", into="default")
        prog.pulse(1, "p1", timeline="default")

    (shot,) = _shots(_program(body, _register_initialize))
    # Six actual iterations advance90; the runtime remainder is10.
    assert _waves(shot) == [100]
    assert (shot.body_end_cycle, shot.end_cycle) == (100 + PULSE_END,) * 2


def test_native_pulse_tail_after_last_repeat_iteration_is_not_debited_again():
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.append_macro(
                Pulse(ch=0, name="p0", t=0)
            )  # Native events do not advance default.
            prog.timeline_inc(10 / TPROC_MHZ)
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body))
    assert _waves(shot) == [0, 10]
    assert (shot.body_end_cycle, shot.end_cycle) == (20, 10 + PULSE_END)


@pytest.mark.parametrize("tail_sync", [False, True])
@pytest.mark.parametrize("external_end", [0, 100])
def test_repeat_allows_native_register_reference_advance(tail_sync, external_end):
    def initialize(prog):
        prog.add_reg("count")

    def body(prog):
        with prog.time_producer("count", CycleBounds(3, 3)):
            prog.write_reg("count", 3)
        prog.fork("default", into="external")
        prog.timeline_inc(external_end / TPROC_MHZ, timeline="external")
        with prog.repeat("r", 2):
            prog.pulse(0, "p0")
            prog.delay_reg_auto("count")
            if tail_sync:
                prog.delay_by_timeline()
        prog.join("external", into="default")
        prog.pulse(1, "p1", timeline="default")

    prog = _program(body, initialize)
    (shot,) = _shots(prog)
    # Each iteration consumes the native pulse end plus count=3 cycles.
    final_start = max(external_end, 2 * (PULSE_END + 3))
    assert _waves(shot) == [0, PULSE_END + 3, final_start]
    assert (shot.body_end_cycle, shot.end_cycle) == (final_start + PULSE_END,) * 2


def test_wrong_repeat_pulse_offset_is_detected_by_independent_timing_oracle():
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.pulse(0, "p0", t=1 / TPROC_MHZ, timeline="default")
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body))
    assert _waves(shot) == [1, PULSE_END + 2]
    with pytest.raises(AssertionError):
        assert _waves(shot) == [0, PULSE_END]


def test_nested_native_pulse_tails_survive_both_repeat_boundaries():
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("outer", 2):
            prog.delay_by_timeline()
            with prog.repeat("inner", 2):
                prog.append_macro(Pulse(ch=0, name="p0", t=0))
                prog.timeline_inc(10 / TPROC_MHZ)
                prog.delay_by_timeline()
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body))
    assert _waves(shot) == [0, 10, 20, 30]
    assert (shot.body_end_cycle, shot.end_cycle) == (40, 30 + PULSE_END)


@pytest.mark.parametrize(
    "count,hint", [(2, None), ("count", (0, 2)), ("count", (2, 2))]
)
@pytest.mark.parametrize("native_prefix", [False, True])
def test_repeat_rejects_managed_pulse_overlap_across_backedge(
    count, hint, native_prefix
):
    def initialize(prog):
        _register_initialize(prog, 2)

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", count, range_hint=hint):
            if native_prefix:
                prog.append_macro(Pulse(ch=0, name="p0", t=0))
                prog.timeline_inc(PULSE_END / TPROC_MHZ)
            prog.pulse(0, "p0", timeline="default")
            prog.append_macro(
                Pulse(
                    ch=0,
                    name="p0",
                    t=(2 * PULSE_END if native_prefix else PULSE_END) / TPROC_MHZ,
                )
            )
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match="channel 0.*overlap"):
        _program(body, initialize)


@pytest.mark.parametrize("outer,inner", [(2, 1), (1, 2), (2, 2)])
def test_nested_repeat_rejects_managed_pulse_overlap_at_either_backedge(outer, inner):
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("outer", outer):
            prog.delay_by_timeline()
            with prog.repeat("inner", inner):
                prog.pulse(0, "p0", timeline="default")
                prog.append_macro(Pulse(ch=0, name="p0", t=PULSE_END / TPROC_MHZ))
                prog.delay_by_timeline()
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match="channel 0.*overlap"):
        _program(body)


@pytest.mark.parametrize("count,hint", [(0, None), (1, None), ("count", (0, 1))])
def test_repeat_without_backedge_allows_native_tail_after_managed_pulse(count, hint):
    def initialize(prog):
        _register_initialize(prog, 1)

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", count, range_hint=hint):
            prog.pulse(0, "p0", timeline="default")
            prog.append_macro(Pulse(ch=0, name="p0", t=PULSE_END / TPROC_MHZ))
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body, initialize))
    assert _waves(shot) == ([] if count == 0 else [0, PULSE_END])
    assert (shot.body_end_cycle, shot.end_cycle) == (
        (0, 0) if count == 0 else (PULSE_END, 2 * PULSE_END)
    )


@pytest.mark.parametrize("register", [False, True])
def test_repeat_allows_managed_pulse_touching_previous_native_tail(register):
    def initialize(prog):
        _register_initialize(prog, 2)

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat(
            "r", "count" if register else 2, range_hint=(0, 2) if register else None
        ):
            prog.pulse(0, "p0", timeline="default")
            prog.append_macro(Pulse(ch=0, name="p0", t=PULSE_END / TPROC_MHZ))
            prog.timeline_inc(PULSE_END / TPROC_MHZ)
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body, initialize))
    assert _waves(shot) == [i * PULSE_END for i in range(4)]
    assert (shot.body_end_cycle, shot.end_cycle) == (4 * PULSE_END,) * 2


@pytest.mark.parametrize("actual", [0, 1, 2, 3, 4])
def test_nested_register_range_preserves_legal_interior_counts(actual):
    def initialize(prog):
        _register_initialize(prog, actual)

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("outer", 2):
            prog.delay_by_timeline()
            with prog.repeat("inner", "count", range_hint=(0, 4)):
                prog.append_macro(Pulse(ch=0, name="p0", t=0))
                prog.timeline_inc(PULSE_END / TPROC_MHZ)
                prog.pulse(0, "p0", timeline="default")
                prog.delay_by_timeline()
            prog.delay_by_timeline()

    (shot,) = _shots(_program(body, initialize))
    expected = [
        t
        for i in range(2 * actual)
        for t in (2 * PULSE_END * i, (2 * i + 1) * PULSE_END)
    ]
    assert _waves(shot) == expected
    assert (shot.body_end_cycle, shot.end_cycle) == (4 * PULSE_END * actual,) * 2


@pytest.mark.parametrize("register", [False, True])
@pytest.mark.parametrize("safe", [False, True])
def test_repeat_guard_proves_swept_native_prefix_at_every_scan_point(register, safe):
    def initialize(prog):
        _register_initialize(prog, 2)
        prog.add_loop("scan", 3)

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("outer", 2):
            prog.delay_by_timeline()
            with prog.repeat(
                "inner",
                "count" if register else 2,
                range_hint=(1, 3) if register else None,
            ):
                prog.append_macro(Pulse(ch=0, name="p0", t=0))
                prog.timeline_inc(
                    QickSweep1D(
                        "scan", PULSE_END / TPROC_MHZ, (PULSE_END + 10) / TPROC_MHZ
                    )
                )
                prog.pulse(0, "p0", timeline="default")
                prog.append_macro(
                    Pulse(
                        ch=0,
                        name="p0",
                        t=QickSweep1D(
                            "scan",
                            2 * PULSE_END / TPROC_MHZ,
                            (2 * PULSE_END + 10) / TPROC_MHZ,
                        ),
                    )
                )
                if safe:
                    prog.timeline_inc(PULSE_END / TPROC_MHZ)
                prog.delay_by_timeline()
            prog.delay_by_timeline()

    if not safe:
        with pytest.raises(ValueError, match="channel 0.*overlap"):
            _program(body, initialize)
        return
    shots = _shots(_program(body, initialize))
    expected = [
        [
            i * (3 * PULSE_END + offset) + delta
            for i in range(4)
            for delta in (0, PULSE_END + offset, 2 * PULSE_END + offset)
        ]
        for offset in (0, 5, 10)
    ]
    ends = [4 * (3 * PULSE_END + offset) for offset in (0, 5, 10)]
    assert [_waves(s) for s in shots] == expected
    assert [s.body_end_cycle - s.start_cycle for s in shots] == ends
    assert [s.end_cycle - s.start_cycle for s in shots] == ends


@pytest.mark.parametrize("register", [False, True])
def test_nested_native_sweep_can_cross_timestamp_floor_without_losing_managed_guard(
    register,
):
    def initialize(prog):
        _register_initialize(prog, 2)
        prog.add_loop("scan", 3)

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("outer", 2):
            prog.delay_by_timeline()
            with prog.repeat(
                "inner",
                "count" if register else 2,
                range_hint=(1, 3) if register else None,
            ):
                prog.append_macro(Pulse(ch=0, name="p0", t=0))
                prog.timeline_inc(QickSweep1D("scan", 20 / TPROC_MHZ, 40 / TPROC_MHZ))
                prog.delay_by_timeline()
            prog.pulse(0, "p0", t=30 / TPROC_MHZ, timeline="default")
            prog.delay_by_timeline()

    shots = _shots(_program(body, initialize))
    # Inner authored advances precede the managed start at reference plus 30.
    expected = [
        [
            outer * (2 * advance + 30 + PULSE_END) + offset
            for outer in range(2)
            for offset in (0, advance, 2 * advance + 30)
        ]
        for advance in (20, 30, 40)
    ]
    ends = [2 * (2 * advance + 30 + PULSE_END) for advance in (20, 30, 40)]
    assert [_waves(s) for s in shots] == expected
    assert [s.body_end_cycle - s.start_cycle for s in shots] == ends
    assert [s.end_cycle - s.start_cycle for s in shots] == ends


@pytest.mark.parametrize("native", ["macro", "auto"])
def test_repeat_guard_observes_native_pulse_entrypoints(native):
    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.pulse(0, "p0", timeline="default")
            if native == "macro":
                prog.append_macro(Pulse(ch=0, name="p0", t=PULSE_END / TPROC_MHZ))
            else:
                prog.append_macro(Pulse(ch=0, name="p0", t="auto"))
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match="channel 0.*overlap"):
        _program(body, _register_initialize)


def test_repeat_guard_protects_module_emission_after_native_tail():
    from zcu_tools.program.v2.modules import Pulse as ModulePulse
    from zcu_tools.program.v2.modules import PulseCfg
    from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg

    pulse = ModulePulse(
        "managed",
        PulseCfg(
            ch=0,
            nqz=1,
            freq=1000,
            gain=0.5,
            waveform=ConstWaveformCfg(length=25 / GEN_MHZ),
        ),
    )

    def initialize(prog):
        prog.declare(pulse)

    def body(prog):
        prog.delay_by_timeline()
        with prog.repeat("r", 2):
            prog.emit(pulse)
            prog.append_macro(Pulse(ch=0, name="p0", t=PULSE_END / TPROC_MHZ))
            prog.delay_by_timeline()

    with pytest.raises(ValueError, match="channel 0.*overlap"):
        _program(body, initialize)


def test_repeat_cannot_shadow_an_existing_external_name():
    def body(prog):
        prog.fork("default", into="external")
        with prog.repeat("r", 2):
            prog.fork("default", into="external")

    with pytest.raises(ValueError, match="new.*timeline"):
        _program(body)
