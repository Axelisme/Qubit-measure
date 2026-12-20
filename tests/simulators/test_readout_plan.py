"""Readout classification and waveform contents at the shared planning seam."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from zcu_tools.simulate import adc
from zcu_tools.simulate.boundary import (
    EventSlot,
    PulseEnvelope,
    ReadoutSlot,
    TimeBase,
    TimelineTemplate,
)
from zcu_tools.simulators import readout_plan

from tests.core._simulation import TIME_BASE, tick_array, ticks


def pulse(start_us: float, duration_us: float = 0.004) -> EventSlot:
    """One active calibrated-generator pulse at two points."""
    return EventSlot(
        0,
        "synthetic",
        (),
        tick_array(np.full(2, start_us)),
        tick_array(np.full(2, duration_us)),
        np.full(2, 6000.0),
        np.full(2, 30.0),
        np.full(2, -0.2),
        (None,),
        np.zeros(2, dtype=np.int64),
        np.ones(2, dtype=bool),
        ticks(0.001),
    )


def template(
    events: tuple[EventSlot, ...], triggers=(0.011, 0.031)
) -> TimelineTemplate:
    """Two points and one receiver with independent per-read demodulation."""
    shape = (2, len(triggers))
    window = ReadoutSlot(
        2,
        3,
        TIME_BASE.period_ticks(1000.0),
        tick_array(np.tile(triggers, (2, 1))),
        np.full(shape, 5900.0),
        np.full(shape, 45.0),
        np.zeros(shape, dtype=np.int64),
    )
    return TimelineTemplate(
        np.array([0, 1], dtype=np.int64),
        events,
        (window,),
        tick_array(np.full(2, 0.050)),
    )


def test_logical_contents_keep_unobserved_terminal_and_group_repeated_triggers() -> (
    None
):
    base = template((pulse(0.010), pulse(0.030)), (0.011, 0.015))
    contents = readout_plan.logical_event_contents(
        base,
        readout_plan.ReadoutDrive(0, 2.0),
        base.readouts[0],
        {},
        time_base=TIME_BASE,
    )
    assert len(contents) == 2
    for point in range(2):
        herald, terminal = (content.inverse[point] for content in contents)
        assert len(contents[0].grids[herald]) == 2
        assert contents[1].grids[terminal] == ()
        assert contents[1].pulses[terminal][0].start_ns == 30
        # Common-origin phases agree with the original pulse, not a second
        # pulse-local rephase. The program reference is one ns at six GHz.
        assert contents[1].pulses[terminal][0].phase_rad == pytest.approx(
            np.pi / 6 - 2 * np.pi * 6
        )


def test_event_contents_pair_each_trigger_with_its_own_point_local_pulse() -> None:
    first, second, terminal = pulse(0.010), pulse(0.020), pulse(0.030)
    shifts = tick_array([0.0, 0.002])
    events = tuple(
        replace(p, start_ticks=p.start_ticks + shifts)
        for p in (terminal, first, second)
    )
    base = template(events, (0.011, 0.021, 0.031))
    window = replace(
        base.readouts[0],
        trigger_ticks=base.readouts[0].trigger_ticks + shifts[:, None],
        frequency_mhz=np.tile([5800.0, 5900.0, 6000.0], (2, 1)),
        phase_deg=np.tile([0.0, 45.0, 90.0], (2, 1)),
    )
    contents = readout_plan.read_event_contents(
        replace(base, readouts=(window,)),
        readout_plan.ReadoutDrive(0, 2.0),
        window,
        {},
        time_base=TIME_BASE,
    )
    assert len(contents) == 3
    for read, content in enumerate(contents):
        np.testing.assert_array_equal(content.end_ns, [10 + 10 * read, 12 + 10 * read])
        for point, index in enumerate(content.inverse):
            pulses, grids = content.pulses[index], content.grids[index]
            assert len(pulses) == len(grids) == 1
            assert pulses[0].start_ns == 10 + 10 * read + 2 * point
            assert pulses[0].phase_rad == pytest.approx(np.pi / 6 - 2 * np.pi * 6)
            np.testing.assert_allclose(
                grids[0].times_ns,
                [
                    11 + 10 * read + 2 * point,
                    12 + 10 * read + 2 * point,
                    13 + 10 * read + 2 * point,
                ],
            )
            assert grids[0].demodulation_frequency_ghz == pytest.approx(
                5.8 + 0.1 * read
            )
            assert grids[0].phase_rad == pytest.approx(np.pi / 4 * read)


def test_partition_separates_triggered_read_from_cavity_drive_and_terminal() -> None:
    terminal, herald, cavity = pulse(0.030), pulse(0.010), pulse(0.0)
    plan = readout_plan.classify_readout(
        template((terminal, cavity, herald)),
        readout_plan.ReadoutDrive(0, 2.0),
        {},
        time_base=TIME_BASE,
    )
    assert [slot.active.tolist() for slot in plan.terminal_slots] == [
        [True, True],
        [False, False],
        [False, False],
    ]
    assert [[p.start_ns for p in point] for point in plan.cavity_drives] == [[0], [0]]
    assert tuple(map(len, plan.projective_reads)) == (1, 1)
    read = plan.projective_reads[0][0]
    assert read.start_ns == 10
    assert len(read.pulses) == 1
    assert read.pulses[0].amplitude == -0.4
    assert read.pulses[0].phase_rad == pytest.approx(np.pi / 6 - 2 * np.pi * 6 * 11)
    trigger = read.triggers[0]
    assert (trigger.channel, trigger.read_index, trigger.trigger_ns) == (2, 0, 11)
    assert trigger.frequency_ghz == 5.9
    assert trigger.phase_rad == pytest.approx(np.pi / 4)


def test_mux_block_projects_once_for_multiple_triggers_and_receivers() -> None:
    herald, terminal = pulse(0.010), pulse(0.030)
    other_tone = replace(herald, frequency_mhz=np.full(2, 6100.0))
    base = template((terminal, herald, other_tone), (0.011, 0.012, 0.031))
    second_receiver = replace(
        base.readouts[0],
        channel=3,
        trigger_ticks=tick_array(np.tile([0.0115, 0.031, 0.032], (2, 1))),
    )
    base = replace(base, readouts=(*base.readouts, second_receiver))
    drive = readout_plan.ReadoutDrive(0, 2.0, "mux")
    plan = readout_plan.classify_readout(base, drive, {}, time_base=TIME_BASE)
    assert tuple(map(len, plan.projective_reads)) == (1, 1)
    read = plan.projective_reads[0][0]
    assert [p.frequency_ghz for p in read.pulses] == [6.0, 6.1]
    assert [(t.channel, t.read_index) for t in read.triggers] == [
        (2, 0),
        (2, 1),
        (3, 0),
    ]
    assert plan.cavity_drives == ((), ())
    contents = readout_plan.read_event_contents(
        base, drive, base.readouts[0], {}, time_base=TIME_BASE
    )
    assert [len(c.pulses[0]) for c in contents] == [2, 2, 1]
    assert [c.grids[0][0].times_ns[0] for c in contents] == [11, 12, 31]


def test_partition_uses_active_point_windows_not_slot_order() -> None:
    herald, terminal = pulse(0.010), pulse(0.030)
    alternate = replace(herald, active=np.array([False, True]))
    herald = replace(herald, active=np.array([True, False]))
    base = template((terminal, alternate, herald))
    plan = readout_plan.classify_readout(
        base, readout_plan.ReadoutDrive(0, 1.0), {}, time_base=TIME_BASE
    )
    assert tuple(map(len, plan.projective_reads)) == (1, 1)
    assert plan.cavity_drives == ((), ())
    assert plan.projective_reads[1][0].start_ns == 10


@pytest.mark.parametrize(
    "second_triggers,difference",
    [
        ((0.031, 0.032, 0.033), "projective.*0.*1"),
        ((0.011, 0.031, 0.032), "ADC 2.*grid.*1.*2"),
    ],
)
def test_partition_rejects_point_with_different_logical_event_topology(
    second_triggers, difference
) -> None:
    base = template((pulse(0.010), pulse(0.030)), (0.011, 0.012, 0.031))
    window = replace(
        base.readouts[0],
        trigger_ticks=tick_array(np.array([[0.011, 0.012, 0.031], second_triggers])),
    )
    with pytest.raises(ValueError, match=rf"point 1.*{difference}"):
        readout_plan.classify_readout(
            replace(base, readouts=(window,)),
            readout_plan.ReadoutDrive(0, 1.0),
            {},
            time_base=TIME_BASE,
        )


def test_early_window_uses_an_unobserved_projection_to_match_other_points() -> None:
    base = template((pulse(0.010), pulse(0.030)), (0.011,))
    adc_b = replace(base.readouts[0], channel=3)
    adc_a = replace(base.readouts[0], trigger_ticks=tick_array([[0.001], [0.011]]))
    base = replace(base, readouts=(adc_a, adc_b))
    drive = readout_plan.ReadoutDrive(0, 1.0)
    memo = {}
    partition = readout_plan.classify_readout(base, drive, memo, time_base=TIME_BASE)
    assert [
        [read.start_ns for read in point] for point in partition.projective_reads
    ] == [[10], [10]]
    for window, expected_first_ns in ((adc_a, (1, 11)), (adc_b, (11, 11))):
        contents = readout_plan.logical_event_contents(
            base, drive, window, memo, time_base=TIME_BASE, partition=partition
        )
        np.testing.assert_array_equal(contents[0].end_ns, [10, 10])
        np.testing.assert_array_equal(contents[1].end_ns, [30, 30])
        mapped = readout_plan.map_readout_events(contents, 6.0)
        np.testing.assert_array_equal(mapped.output_order[mapped.inverse], [[0], [0]])
        for point, index in enumerate(mapped.inverse):
            herald, terminal = mapped.events[index]
            (grid,) = herald.grids
            np.testing.assert_array_equal(
                grid.times_ns, expected_first_ns[point] + np.arange(3)
            )
            assert terminal.grids == ()
            assert tuple(p.start_ns for p in herald.pulses) == (
                () if window is adc_a and point == 0 else (10,)
            )


def test_early_window_rejected_if_every_existing_event_has_field_grids() -> None:
    base = template((pulse(0.010), pulse(0.030)), (0.001, 0.011, 0.031))
    with pytest.raises(
        ValueError, match=r"ADC 2 trigger index=0.*needs an unobserved event"
    ):
        readout_plan.classify_readout(
            base, readout_plan.ReadoutDrive(0, 1.0), {}, time_base=TIME_BASE
        )


def test_terminal_only_event_contents_preserve_late_triggers_and_deduplication() -> (
    None
):
    base = template((pulse(0.030),), (0.031, 0.040))
    drive = readout_plan.ReadoutDrive(0, 2.0)
    window = base.readouts[0]
    combined = readout_plan.readout_contents(
        base, drive, window, {}, time_base=TIME_BASE
    )
    separated = readout_plan.read_event_contents(
        base, drive, window, {}, time_base=TIME_BASE
    )
    assert len(combined.pulses) == 1
    np.testing.assert_array_equal(combined.inverse, [0, 0])
    for read, content in enumerate(separated):
        np.testing.assert_array_equal(content.end_ns, combined.end_ns)
        np.testing.assert_array_equal(content.inverse, combined.inverse)
        assert content.pulses == combined.pulses
        np.testing.assert_array_equal(
            content.grids[0][0].times_ns, combined.grids[0][read].times_ns
        )


@pytest.mark.parametrize("trigger_us", [0.014, 0.017])
def test_ringdown_trigger_belongs_to_previous_block_until_next_start(
    trigger_us,
) -> None:
    base = template(
        (pulse(0.030), pulse(0.010), pulse(0.020)), (trigger_us, 0.021, 0.031)
    )
    drive = readout_plan.ReadoutDrive(0, 1.0)
    plan = readout_plan.classify_readout(base, drive, {}, time_base=TIME_BASE)
    assert [[r.start_ns for r in point] for point in plan.projective_reads] == [
        [10, 20],
        [10, 20],
    ]
    assert plan.projective_reads[0][0].triggers[0].trigger_ns == trigger_us * 1000
    assert plan.cavity_drives == ((), ())
    contents = readout_plan.read_event_contents(
        base, drive, base.readouts[0], {}, time_base=TIME_BASE
    )
    np.testing.assert_array_equal(contents[0].end_ns, [10, 10])


def test_trigger_at_next_start_pairs_with_that_block_not_the_previous_one() -> None:
    base = template((pulse(0.010), pulse(0.020), pulse(0.030)), (0.020, 0.030))
    drive = readout_plan.ReadoutDrive(0, 1.0)
    plan = readout_plan.classify_readout(base, drive, {}, time_base=TIME_BASE)
    assert [[r.start_ns for r in point] for point in plan.projective_reads] == [
        [20],
        [20],
    ]
    assert [[p.start_ns for p in point] for point in plan.cavity_drives] == [[10], [10]]
    contents = readout_plan.read_event_contents(
        base, drive, base.readouts[0], {}, time_base=TIME_BASE
    )
    np.testing.assert_array_equal(contents[0].end_ns, [20, 20])
    np.testing.assert_array_equal(contents[1].end_ns, [30, 30])


@pytest.mark.parametrize(
    ("events", "trigger_us", "samples", "delay_ns", "owner_ns", "members_ns"),
    [
        ((pulse(0.010),), 0.009, 3, 0.0, 10, (10,)),
        ((pulse(0.010), pulse(0.020), pulse(0.040)), 0.023, 9, 10.0, 20, (10, 20)),
        ((pulse(0.010), pulse(0.020), pulse(0.040)), 0.020, 3, 0.0, 20, (20,)),
        ((pulse(0.010), pulse(0.020), pulse(0.040)), 0.018, 3, 0.0, 20, (10, 20)),
        ((pulse(0.010), pulse(0.020), pulse(0.040)), 0.021, 3, 10.0, 10, (10,)),
    ],
    ids=("lookback", "in-flight", "disjoint", "crossing-from-ringdown", "short-window"),
)
def test_planner_pairs_the_adc_window_in_device_time(
    events, trigger_us, samples, delay_ns, owner_ns, members_ns
) -> None:
    terminal_trigger = 0.051 if delay_ns else 0.041
    trigger = (trigger_us,) if len(events) == 1 else (trigger_us, terminal_trigger)
    base = template(events, trigger)
    window = replace(base.readouts[0], samples=samples)
    base = replace(base, readouts=(window,))
    drive = readout_plan.ReadoutDrive(0, 1.0)
    memo = {}
    partition = readout_plan.classify_readout(
        base, drive, memo, time_base=TIME_BASE, receiver_delays_ns={2: delay_ns}
    )
    contents = readout_plan.logical_event_contents(
        base, drive, window, memo, time_base=TIME_BASE, partition=partition
    )
    for point in range(2):
        (owner,) = (c for c in contents if 0 in c.read_indices[c.inverse[point]])
        index = owner.inverse[point]
        assert owner.end_ns[point] == owner_ns
        assert tuple(sorted(p.start_ns for p in owner.pulses[index])) == members_ns
        assert owner.grids[index][0].times_ns[0] == pytest.approx(trigger_us * 1000)


def test_same_owner_windows_keep_own_intersections_and_share_member_pulse_history() -> (
    None
):
    # ADC A emits the later terminal read first. In device time its terminal
    # grids are [31, 33] and [28, 30]; B's grid [19, 31] also sees block 10.
    disjoint, herald, b_only, earlier, terminal = (
        pulse(t) for t in (0.002, 0.010, 0.020, 0.026, 0.030)
    )
    base = template(
        (disjoint, herald, b_only, earlier, terminal), (0.039, 0.019, 0.036)
    )
    adc_a = base.readouts[0]
    adc_b = replace(
        adc_a.subset(reads=slice(0, 1)),
        channel=3,
        samples=13,
        trigger_ticks=tick_array([[0.027], [0.027]]),
    )
    base = replace(base, readouts=(adc_a, adc_b))
    drive = readout_plan.ReadoutDrive(0, 1.0)
    model = adc.ReadoutModel(
        "fixed-state",
        ("g",),
        np.array([[6.0]]),
        6.0,
        np.array([0.1]),
        np.array([0.02]),
        np.zeros((1, 1)),
        receiver=adc.Receiver(time_of_flight_ns=8.0),
        mismatch_phase_rad=np.zeros(1),
    )
    solver = adc.ConditionalReadout(model)

    def plan(compiled: TimelineTemplate):
        memo = {}
        partition = readout_plan.classify_readout(
            compiled, drive, memo, time_base=TIME_BASE, receiver_delays_ns={2: 8, 3: 8}
        )
        a, b = (
            readout_plan.logical_event_contents(
                compiled, drive, window, memo, time_base=TIME_BASE, partition=partition
            )
            for window in compiled.readouts
        )
        return partition, a, b, readout_plan.map_readout_events(a, 6.0)

    partition, a, b, mapped = plan(base)
    for point, index in enumerate(mapped.inverse):
        (projection,) = partition.projective_reads[point]
        assert projection.start_ns == 10
        assert [t.read_index for t in projection.triggers] == [1]
        assert [
            (t.channel, t.read_index, t.incident_starts_ns)
            for t in partition.terminal_triggers[point]
        ] == [(2, 0, (30,)), (2, 2, (26, 30)), (3, 0, (10, 20, 26, 30))]
        np.testing.assert_array_equal(mapped.output_order[index], [1, 0, 2])
        assert a[-1].end_ns[point] == b[-1].end_ns[point] == 30
        assert sorted(p.start_ns for p in b[-1].pulses[b[-1].inverse[point]]) == [
            10,
            20,
            26,
            30,
        ]
        projective_event, terminal_event = mapped.events[index]
        assert tuple(p.start_ns for p in projective_event.pulses) == (10,)
        assert sorted(p.start_ns for p in terminal_event.pulses) == [26, 30]
        (herald_grid,) = projective_event.grids
        later_grid, crossing_grid = terminal_event.grids
        np.testing.assert_array_equal(herald_grid.times_ns, [19, 20, 21])
        np.testing.assert_array_equal(later_grid.times_ns, [39, 40, 41])
        np.testing.assert_array_equal(crossing_grid.times_ns, [36, 37, 38])

    def later_iq(mapping: readout_plan.ReadoutMapping):
        batch = adc.ReadoutBatch(
            model, mapping.events, mapping.inverse, output_order=mapping.output_order
        )
        result = solver.responses(batch)
        assert result.event_indices == (0, 1, 1)
        assert result.sums.shape == (2, 3, 1, 2)
        # Output column zero is the grid that only intersects terminal.
        return result.sums[mapping.inverse, result.column_order[mapping.inverse, 0], 0]

    quiet_earlier = replace(earlier, gain=np.zeros(2))
    quiet_disjoint = replace(disjoint, gain=np.zeros(2))
    _, _, _, without_tail = plan(
        replace(base, events=(disjoint, herald, b_only, quiet_earlier, terminal))
    )
    _, _, _, changed_nonmember = plan(
        replace(base, events=(quiet_disjoint, herald, b_only, earlier, terminal))
    )
    original = later_iq(mapped)
    assert np.all(np.linalg.norm(original - later_iq(without_tail), axis=-1) > 1e-4)
    np.testing.assert_array_equal(original, later_iq(changed_nonmember))


@pytest.mark.parametrize("kind", ["pulse", "mux"])
def test_readout_block_may_end_at_next_start_but_must_not_cross_it(kind) -> None:
    first, second, terminal = pulse(0.010, 0.010), pulse(0.020), pulse(0.030)
    base = template((terminal, second, first), (0.011, 0.021, 0.031))
    drive = readout_plan.ReadoutDrive(0, 2.0, kind)
    plan = readout_plan.classify_readout(base, drive, {}, time_base=TIME_BASE)
    assert [[r.start_ns for r in point] for point in plan.projective_reads] == [
        [10, 20],
        [10, 20],
    ]
    with pytest.raises(ValueError, match="cross|overlap"):
        readout_plan.classify_readout(
            replace(
                base,
                events=(
                    terminal,
                    second,
                    replace(first, duration_ticks=first.duration_ticks + 1),
                ),
            ),
            drive,
            {},
            time_base=TIME_BASE,
        )


def test_drive_support_preserves_native_gap_and_carrier_phase_relative_to_readout() -> (
    None
):
    time_base = TimeBase.from_clocks((430.08, 599.04, 307.2))
    tproc = time_base.period_ticks(430.08)
    fabric = time_base.period_ticks(599.04)
    readout_starts = np.array([23126, 59171], dtype=np.int64) * tproc
    readout = replace(
        pulse(0),
        start_ticks=readout_starts,
        duration_ticks=np.full(2, 1258 * fabric, dtype=np.int64),
        phase_reference_ticks=0,
    )
    probe = replace(
        pulse(0),
        gen_ch=2,
        start_ticks=readout_starts + 904 * tproc,
        duration_ticks=np.full(2, 599 * fabric, dtype=np.int64),
        frequency_mhz=np.full(2, 297.7419989),
        phase_reference_ticks=7 * tproc,
    )
    base = template((readout, probe), (0.011,))
    window = replace(
        base.readouts[0],
        trigger_ticks=readout_starts[:, None],
        sample_period_ticks=time_base.period_ticks(307.2),
    )
    contents = readout_plan.readout_contents(
        replace(
            base,
            readouts=(window,),
            duration_ticks=probe.start_ticks + probe.duration_ticks,
        ),
        readout_plan.ReadoutDrive(0, 1.0),
        window,
        {},
        time_base=time_base,
    )
    track = readout_plan.drive_track(probe, "qubit", {}, time_base=time_base)
    readout_ns = np.array([contents.pulses[i][0].start_ns for i in contents.inverse])

    # Translating the readout/probe pair does not change their 904 tProc cycles apart.
    np.testing.assert_allclose(
        track.start_ns - readout_ns, 904000 / 430.08, rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(track.duration_ns, 599000 / 599.04, rtol=0, atol=1e-9)
    # At the scheduled probe onset the 30-degree phase has advanced by the
    # elapsed carrier cycles since the explicit phase reference at tProc tick 7.
    expected_phase = np.pi / 6 + 2 * np.pi * 297.7419989 * (
        (np.array([23126, 59171]) + 904 - 7) / 430.08
    )
    np.testing.assert_allclose(track.phase_rad, [np.pi / 6] * 2, rtol=0, atol=1e-15)
    assert track.phase_reference_ns == Fraction(700000, 43008)
    onset_phase = track.phase_at_ns(track.start_ns, np.arange(2, dtype=np.int64))
    np.testing.assert_allclose(onset_phase, expected_phase, rtol=0, atol=1e-9)


def test_drive_phase_at_onset_subtracts_ticks_before_rounding() -> None:
    clock = TimeBase(Fraction(3000))
    event = replace(
        pulse(0),
        start_ticks=np.array([1, 2], dtype=np.int64),
        duration_ticks=np.full(2, 24, dtype=np.int64),
        frequency_mhz=np.full(2, 1000.0),
        phase_deg=np.zeros(2),
        phase_reference_ticks=0,
    )
    points = np.arange(2, dtype=np.int64)
    expected = 2 * np.pi * np.array([1 / 3, 2 / 3])
    for translation in (0, 3 * 2**41):
        shifted = replace(
            event,
            start_ticks=event.start_ticks + translation,
            phase_reference_ticks=translation,
        )
        track = readout_plan.drive_track(shifted, "qubit", {}, time_base=clock)
        np.testing.assert_allclose(
            track.phase_at_ns(track.start_ns, points), expected, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("scale", [1, 4])
def test_readout_grids_endpoints_and_corners_round_absolute_ticks_once(scale):
    base = TimeBase(Fraction(43008 * scale))
    event = replace(
        pulse(0),
        start_ticks=np.full(2, 2200 * scale, dtype=np.int64),
        duration_ticks=np.full(2, 1120 * scale, dtype=np.int64),
        phase_reference_ticks=0,
        envelopes=(PulseEnvelope(7 * scale, (0j, 1j, 0.3)),),
    )
    original = template((event,), (0.011,))
    window = replace(
        original.readouts[0],
        trigger_ticks=np.full((2, 1), 2300 * scale, dtype=np.int64),
        sample_period_ticks=140 * scale,
    )
    content = readout_plan.readout_contents(
        replace(original, readouts=(window,)),
        readout_plan.ReadoutDrive(0, 2),
        window,
        {},
        time_base=base,
    )
    expected = np.array([float(Fraction(t * 1000, 43008)) for t in (2300, 2440, 2580)])
    np.testing.assert_array_equal(
        content.grids[0][0].times_ns.view(np.uint64), expected.view(np.uint64)
    )
    planned = content.pulses[0][0]
    assert planned.start_ns == float(Fraction(2200 * 1000, 43008))
    assert planned.end_ns == float(Fraction(3320 * 1000, 43008))
    np.testing.assert_array_equal(
        planned.breakpoints_ns,
        [float(Fraction(t * 1000, 43008)) for t in (2207, 2214)],
    )
