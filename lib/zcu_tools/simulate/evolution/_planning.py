"""Vectorized event geometry for one acquire, without point-wise Python loops."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import copysign

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import CancellationQuery, Cancelled, TimeBase
from zcu_tools.simulate.compilation import warmup_njit

from ._carrier_fold import (
    CarrierGroup,
    CarrierRow,
    FoldedDrives,
    ToneColumns,
    fold_row,
    repeated_carrier_rows,
)
from ._inspection import RowKey
from ._routing_policy import Use
from ._validation import shape
from .engine import DriveTrack, EnvelopeSpec, PathDiagnostics, TimelineBatch
from .kernel import SegmentTable
from .secular import FluxWaveform, ModelSource, StarkOrderInversion


@dataclass(frozen=True)
class Geometry:
    """Segmented acquire supplied to dispatch and the engine scheduler.

    table contains global rows and optional engine-computed prefix certificates.
    points maps timeline indices to unique caller point IDs.
    flux_drive marks continuous motion and driven quantized flux changes.
    reject_jump_flux marks rows with explicit collapse operators
    whose timelines do not satisfy the fixed-flux, no-waveform requirement.
    prefix_paths maps computed prefix IDs to diagnostics adopted by timelines.
    initial_densities optionally supplies point-aligned DC input matrices; None
    uses the common source input and enables shared-prefix/input preparation.
    stark_order_inversions records shifted segments outside dispersive validity.
    routes is sparse and indexed by row within this geometry's table.
    plan(source, batches) constructs geometry without evolving a density.
    """

    table: SegmentTable
    points: NDArray[np.int64]
    flux_drive: NDArray[np.bool_]
    reject_jump_flux: NDArray[np.bool_]
    prefix_paths: Mapping[int, PathDiagnostics] = field(default_factory=dict)
    initial_densities: NDArray[np.complex128] | None = None
    stark_order_inversions: tuple[StarkOrderInversion, ...] = ()
    routes: Mapping[int, Use] = field(default_factory=dict)

    @property
    def resume_rows(self) -> NDArray[np.int64]:
        """Latest resolved prefix row per timeline, or -1 for source input."""
        resume = np.full(len(self.points), -1, dtype=np.int64)
        if self.table.prefix_group is not None:
            rows = np.array(
                [
                    i
                    for i, group in enumerate(self.table.prefix_group)
                    if group is not None and group in self.table.prefix_inputs
                ],
                dtype=np.int64,
            )
            np.maximum.at(resume, self.table.timeline[rows], rows)
        return resume

    @property
    def pending(self) -> NDArray[np.bool_]:
        """Rows after the adopted input, excluding already computed prefixes."""
        return (
            np.arange(len(self.table.timeline)) >= self.resume_rows[self.table.timeline]
        )


def _events(timeline, time):
    result = np.empty(np.shape(time), dtype=[("timeline", "i8"), ("time", "f8")])
    result["timeline"], result["time"] = timeline, time
    return result


type _Plateaus = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]
type _PlateauCache = dict[tuple[str, float], _Plateaus]


def _plateaus(envelope: EnvelopeSpec, duration: float) -> _Plateaus:
    """Return maximal equal-sample runs, including final-sample hold."""
    times = np.r_[envelope.sample_ns, max(duration, envelope.sample_ns[-1])]
    same = np.r_[envelope.samples[1:] == envelope.samples[:-1], True]
    edges = np.diff(np.r_[False, same, False].astype(np.int64))
    first, last = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    valid = times[last] - times[first] >= 10
    return times[first[valid]], times[last[valid]], envelope.samples[first[valid]]


@dataclass(frozen=True)
class _Support:
    """Absolute half-open support shared by event emission and membership."""

    active: NDArray[np.bool_]
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    ticks: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None

    def contains(self, point, start, end=None):
        """Select points inside support, optionally requiring a whole interval."""
        inside = (
            self.active[point]
            & (start >= self.start[point])
            & (start < self.end[point])
        )
        if end is not None:
            inside &= end <= self.end[point]
        return inside


@dataclass(frozen=True)
class _TrackGeometry:
    """Pulse and plateau endpoints, formed once in absolute lattice time."""

    pulse: _Support
    plateaus: tuple[tuple[_Support, complex], ...]
    clock: TimeBase | None


def _tick_support(
    clock: TimeBase,
    active: NDArray[np.bool_],
    start: NDArray[np.int64],
    end: NDArray[np.int64],
    *,
    start_ns: NDArray[np.float64] | None = None,
) -> _Support:
    return _Support(
        active,
        start_ns if start_ns is not None else clock.ns(np.where(active, start, 0)),
        clock.ns(np.where(active, end, 0)),
        (start, end),
    )


def _track_geometry(track: DriveTrack, plateau_cache: _PlateauCache) -> _TrackGeometry:
    active = track.active & (track.duration_ns > 0) & (track.amplitude != 0)
    timing = track.exact_timing
    if timing is None:
        pulse = _Support(active, track.start_ns, track.start_ns + track.duration_ns)
    else:
        pulse = _tick_support(
            timing.time_base,
            active,
            timing.start_ticks,
            timing.start_ticks + timing.duration_ticks,
            start_ns=track.start_ns,  # Already checked against these ticks by DriveTrack.
        )
    plateaus = []
    for index, envelope in enumerate(track.envelopes):
        selected = active & (track.envelope_index == index)
        if envelope.kind != "sampled" or not selected.any():
            continue
        maximum = float(track.duration_ns[selected].max())
        # Final-sample hold makes run lengths depend on playback duration too.
        key = (envelope.identity, maximum)
        if key not in plateau_cache:
            plateau_cache[key] = _plateaus(envelope, maximum)
        starts, ends, values = plateau_cache[key]
        for a, b, value in zip(starts, ends, values, strict=True):
            clipped_end = np.minimum(b, track.duration_ns)
            playing = selected & (clipped_end - a >= 10)
            period = (
                timing.sample_period_ticks[index]
                if timing and timing.sample_period_ticks
                else None
            )
            if timing is None or period is None:
                support = _Support(
                    playing, track.start_ns + a, track.start_ns + clipped_end
                )
            else:
                # Plateau offsets are original sample knots, except the held
                # last sample can reach the true per-point pulse end.
                left = int(np.searchsorted(envelope.sample_ns, a)) * period
                right_index = int(np.searchsorted(envelope.sample_ns, b))
                right = (
                    timing.duration_ticks
                    if right_index == len(envelope.sample_ns)
                    else np.minimum(right_index * period, timing.duration_ticks)
                )
                support = _tick_support(
                    timing.time_base,
                    playing,
                    timing.start_ticks + left,
                    timing.start_ticks + right,
                )
            plateaus.append((support, complex(value)))
    return _TrackGeometry(pulse, tuple(plateaus), timing.time_base if timing else None)


type _ExactBoundaries = dict[tuple[int, float], Fraction]


def _exact_boundaries(
    batch: TimelineBatch, tracks: Sequence[_TrackGeometry]
) -> _ExactBoundaries:
    """Attach source times to the merged geometry, rejecting lost event order."""
    values: _ExactBoundaries = {}
    # Sweep points often share the same edges. Project each tick once per clock.
    by_clock: dict[TimeBase, dict[int, Fraction]] = {}
    for track in tracks:
        clock = track.clock
        if clock is None:
            continue
        times_by_tick = by_clock.setdefault(clock, {})
        for support in (track.pulse, *(p for p, _ in track.plateaus)):
            if support.ticks is None:
                continue
            for times, ticks in zip(
                (support.start, support.end), support.ticks, strict=True
            ):
                for point in np.flatnonzero(support.active & (times <= batch.end_ns)):
                    time = float(times[point])
                    tick = int(ticks[point])
                    if tick not in times_by_tick:
                        times_by_tick[tick] = clock.exact_ns(tick)
                    exact = times_by_tick[tick]
                    if values.setdefault((int(point), time), exact) != exact:
                        raise ValueError(
                            f"distinct exact drive events share {time} ns at point {batch.points[point]}"
                        )
    return values


def _boundaries(batch: TimelineBatch, tracks: Sequence[_TrackGeometry]):
    n = len(batch.points)
    point = np.arange(n)
    flux_point = np.repeat(point, np.diff(batch.flux.offsets))
    events = [
        _events(point, np.zeros(n)),
        _events(point, batch.end_ns),
        _events(flux_point, batch.flux.start_ns),
    ]
    for point_index, times in enumerate(batch.segment_boundaries):
        events.append(_events(np.full(len(times), point_index), np.asarray(times)))
    for track in tracks:
        for support in (track.pulse, *(p for p, _ in track.plateaus)):
            for boundary in (support.start, support.end):
                events.append(_events(point[support.active], boundary[support.active]))
    merged = np.concatenate(events)
    merged = np.unique(
        merged[
            (merged["time"] >= 0) & (merged["time"] <= batch.end_ns[merged["timeline"]])
        ]
    )
    valid = (merged["timeline"][1:] == merged["timeline"][:-1]) & (
        np.diff(merged["time"]) > 0
    )
    return merged[:-1][valid], merged[1:]["time"][valid], flux_point


def _active_level_ports(
    source: ModelSource, level: NDArray[np.int64], active: NDArray[np.bool_]
) -> tuple[NDArray[np.int64], list[dict[str, int]]]:
    """Index each driven row's level and its model-local port names once."""
    level_index = np.full(len(level), -1, dtype=np.int64)
    ports = []
    if active.any():
        levels, level_index[active] = np.unique(
            level[active], axis=0, return_inverse=True
        )
        for lev in levels:
            model = source.model(tuple(int(v) for v in lev))
            ports.append(
                {drive.name: index for index, drive in enumerate(model.drives)}
            )
    return level_index, ports


@warmup_njit(
    "(boolean[::1], Array(float64, 1, 'C', readonly=True), float64[::1], "
    "int64[::1], float64[:], float64[::1])",
    "(boolean[::1], Array(float64, 1, 'C', readonly=True), float64[::1], "
    "int64[::1], float64[::1], float64[::1])",
)
def _support_rows(active, support_start, support_end, row_offsets, start, end):
    """Index half-open support in sorted per-point rows, retaining whole rows.

    Pulse/plateau endpoints already split the table. Binary searches avoid a
    full row-array scan for every historical pulse. Empty point spans and
    support beyond readout contribute no rows.
    """
    first = np.zeros(len(active), dtype=np.int64)
    last = np.zeros(len(active), dtype=np.int64)
    count = 0
    for point in range(len(active)):
        if not active[point]:
            continue
        base, stop = row_offsets[point], row_offsets[point + 1]
        times = start[base:stop]
        a = base + np.searchsorted(times, support_start[point])
        b = base + np.searchsorted(times, support_end[point])
        if b > a and end[b - 1] > support_end[point]:
            b -= 1
        first[point], last[point] = a, b
        count += b - a
    chosen = np.empty(count, dtype=np.int64)
    offset = 0
    for point in range(len(active)):
        for row in range(first[point], last[point]):
            chosen[offset] = row
            offset += 1
    return chosen


def _flatten_plateaus(
    columns: ToneColumns, geometry: _TrackGeometry, table, rows, slots, flat_scale
):
    """Use a plateau's complex value as gain and phase on constant rows."""
    point, start, end, _ = table
    for support, value in geometry.plateaus:
        flat = support.contains(point[rows], start[rows], end[rows])
        rr, cc = rows[flat], slots[flat]
        columns.envelope[rr, cc] = 0
        columns.amplitude[rr, cc] *= abs(value)
        columns.theta[rr, cc] += np.angle(value)
        columns.offset[rr, cc] = 0
        if flat_scale is not None:
            flat_scale[rr, cc] = value


def _drive_row_coordinates(
    track: DriveTrack,
    points: NDArray[np.int64],
    starts: NDArray[np.float64],
    exact: _ExactBoundaries,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    offset = np.maximum(starts - track.start_ns[points], 0)
    if not exact:
        return track.phase_at_ns(starts, points), offset

    # Evaluate each row once, using its source time whenever one is known.
    phase = np.empty_like(starts)
    floating: list[int] = []
    reference = track.phase_reference_ns
    for row, (point, start) in enumerate(zip(points, starts, strict=True)):
        known = exact.get((int(point), float(start)))
        if known is None:
            floating.append(row)
            continue
        frequency = track.frequency_ghz[point]
        elapsed = known - reference if reference else known
        elapsed_ns = float(elapsed)
        # On a long elapsed time, keep fractional cycles before forming radians.
        if abs(elapsed_ns * frequency) > 2**20:
            cycles = Fraction(float(frequency)) * elapsed
            phase[row] = track.phase_rad[point] + 2 * np.pi * float(
                cycles - round(cycles)
            )
        else:
            phase[row] = 2 * np.pi * frequency * elapsed_ns + track.phase_rad[point]
        if track.exact_timing is not None and start != track.start_ns[point]:
            onset = exact[int(point), float(track.start_ns[point])]
            offset[row] = float(known - onset)
    if floating:
        phase[floating] = track.phase_at_ns(starts[floating], points[floating])
    return phase, offset


@dataclass(frozen=True)
class _ToneProvenance:
    """Original per-row tone data retained only where folding is possible."""

    tracks: NDArray[np.int64]
    carrier_phase: NDArray[np.float64]
    flat_scale: NDArray[np.complex128]


def _tone_columns(batch, tracks, table, source, flux_point, exact):
    """Write only playing tones, in track order, folding phase and flux flags."""
    point, start, end, level = table
    rows = len(point)
    row_offsets = np.r_[0, np.cumsum(np.bincount(point, minlength=len(batch.points)))]
    track_rows = tuple(
        _support_rows(
            geometry.pulse.active,
            geometry.pulse.start,
            geometry.pulse.end,
            row_offsets,
            start,
            end,
        )
        for geometry in tracks
    )
    counts = np.zeros(rows, dtype=np.int64)
    for chosen in track_rows:
        counts[chosen] += 1
    width = int(counts.max(initial=0))
    port = np.full((rows, width), -1, dtype=np.int64)
    frequency, amplitude, theta, offset = (np.zeros((rows, width)) for _ in range(4))
    env_index = np.full((rows, width), -1, dtype=np.int64)
    columns = ToneColumns(port, frequency, amplitude, theta, env_index, offset)
    used = np.zeros(rows, dtype=np.int64)
    provenance = (
        _ToneProvenance(
            np.empty((rows, width), dtype=np.int64),
            np.empty((rows, width)),
            np.ones((rows, width), dtype=np.complex128),
        )
        if width > 1
        else None
    )
    envelopes = [EnvelopeSpec("constant")]
    flux_drive = np.zeros(rows, dtype=bool)
    complete = np.ones(rows, dtype=bool)
    change = np.ones(len(flux_point), dtype=bool)
    change[1:] = (flux_point[1:] == flux_point[:-1]) & np.any(
        batch.flux.level[1:] != batch.flux.level[:-1], axis=1
    )
    change[batch.flux.offsets[:-1]] = False
    level_index, ports = _active_level_ports(source, level, counts > 0)
    for track_index, (track, geometry, chosen) in enumerate(
        zip(batch.tracks, tracks, track_rows, strict=True)
    ):
        if not len(chosen):
            continue
        pulse_points = point[chosen]
        complete[chosen] &= (start[chosen] == geometry.pulse.start[pulse_points]) & (
            end[chosen] == geometry.pulse.end[pulse_points]
        )
        slot = used[chosen]
        used[chosen] += 1
        frequency[chosen, slot] = track.frequency_ghz[point[chosen]]
        amplitude[chosen, slot] = track.amplitude[point[chosen]]
        phase, local = _drive_row_coordinates(track, pulse_points, start[chosen], exact)
        theta[chosen, slot] = phase
        offset[chosen, slot] = local
        if provenance is not None:
            provenance.tracks[chosen, slot] = track_index
            provenance.carrier_phase[chosen, slot] = phase
        base = len(envelopes)
        envelopes.extend(track.envelopes)
        env_index[chosen, slot] = base + track.envelope_index[point[chosen]]
        _flatten_plateaus(
            columns,
            geometry,
            table,
            chosen,
            slot,
            provenance.flat_scale if provenance else None,
        )
        for index, lookup in enumerate(ports):
            same = level_index[chosen] == index
            if same.any():
                if track.port not in lookup:
                    raise ValueError(f"{track.port!r} is not in list")
                port[chosen[same], slot[same]] = lookup[track.port]
        changed_points = np.zeros(len(batch.points), dtype=bool)
        times = batch.flux.start_ns
        inside = (
            change
            & geometry.pulse.contains(flux_point, times)
            & (times > geometry.pulse.start[flux_point])
            & (times < batch.end_ns[flux_point])
        )
        np.logical_or.at(changed_points, flux_point, inside)
        flux_drive[chosen] |= changed_points[point[chosen]]
    return (
        counts,
        columns,
        tuple(envelopes),
        flux_drive,
        complete,
        provenance,
    )


def _fold_carriers(
    batch, counts, columns, provenance: _ToneProvenance | None, row_geometry, drives
):
    """Compact rows with repeated carriers and retain their channel provenance."""
    if provenance is None:
        return {}
    point, _, _, level = row_geometry
    groups = {}
    for row in repeated_carrier_rows(columns):
        original = CarrierRow(
            int(point[row]),
            tuple(int(v) for v in level[row]),
            provenance.tracks[row, : counts[row]],
            provenance.carrier_phase[row, : counts[row]],
            provenance.flat_scale[row, : counts[row]],
        )
        counts[row], groups[int(row)] = fold_row(
            batch, columns, int(row), original, drives
        )
    return groups


def _waveform_varies(batch: TimelineBatch, point, start, end):
    """Detect nonconstant interpolated sample intervals overlapping each row.

    Terminal samples hold DC after the model owner's tail truncation. Looking
    at sample slopes, not lattice switches, retains tails inside one level.
    """
    waveform = batch.flux_waveform
    if waveform is None:
        return np.zeros(len(point), dtype=bool)
    sample_point = np.repeat(np.arange(len(batch.points)), np.diff(waveform.offsets))
    sample_events = _events(sample_point, waveform.time_ns)
    varying = np.r_[
        (sample_point[1:] == sample_point[:-1])
        & np.any(waveform.flux[1:] != waveform.flux[:-1], axis=1),
        False,
    ]
    # Count varying intervals touching the open row support. Clamp at ragged
    # point edges so samples outside their span use the held endpoint value.
    first = np.maximum(
        np.searchsorted(sample_events, _events(point, start), side="right") - 1,
        waveform.offsets[point],
    )
    last = np.searchsorted(sample_events, _events(point, end), side="left")
    last = np.maximum(last, first)
    count = np.r_[0, np.cumsum(varying)]
    return count[last] > count[first]


def batch_boundaries(batch: TimelineBatch, plateau_cache: _PlateauCache):
    """Single authority for public queries and evolve event geometry."""
    tracks = tuple(_track_geometry(track, plateau_cache) for track in batch.tracks)
    _exact_boundaries(batch, tracks)
    return _boundaries(batch, tracks)


def _retained_boundaries(batch: TimelineBatch, tracks: Sequence[_TrackGeometry]):
    events, end, flux_point = _boundaries(batch, tracks)
    if batch.start_ns is not None:
        selected = events["time"] >= batch.start_ns[events["timeline"]]
        events, end = events[selected], end[selected]
    return events, end, flux_point


def validate_route_rows(
    batches: Sequence[TimelineBatch], keys: Collection[RowKey]
) -> None:
    """Reject unknown final rows before model building or capture starts."""
    counts: dict[int, dict[int, int]] = {}
    plateau_cache: _PlateauCache = {}
    for key in keys:
        index = key.batch_index
        if not 0 <= index < len(batches):
            raise ValueError(f"no segment matches {key}")
        if index not in counts:
            batch = batches[index]
            tracks = tuple(
                _track_geometry(track, plateau_cache) for track in batch.tracks
            )
            _exact_boundaries(batch, tracks)
            events, _, _ = _retained_boundaries(batch, tracks)
            counts[index] = dict(
                zip(
                    batch.points.tolist(),
                    np.bincount(
                        events["timeline"], minlength=len(batch.points)
                    ).tolist(),
                    strict=True,
                )
            )
        if not 0 <= key.segment_index < counts[index].get(key.point_id, 0):
            raise ValueError(f"no segment matches {key}")


def _batch_geometry(
    batch: TimelineBatch,
    source: ModelSource,
    plateau_cache: _PlateauCache,
    drives: FoldedDrives,
) -> Geometry:
    tracks = tuple(_track_geometry(track, plateau_cache) for track in batch.tracks)
    exact = _exact_boundaries(batch, tracks)
    events, end, flux_point = _retained_boundaries(batch, tracks)
    point, start = events["timeline"], events["time"]
    duration = end - start
    if exact:
        for row, (p, left, right) in enumerate(zip(point, start, end, strict=True)):
            exact_start = exact.get((int(p), float(left)))
            exact_end = exact.get((int(p), float(right)))
            if exact_start is not None and exact_end is not None:
                duration[row] = float(exact_end - exact_start)
    flux_events = _events(flux_point, batch.flux.start_ns)
    flux_row = np.searchsorted(flux_events, events, side="right") - 1
    level = batch.flux.level[flux_row]
    row_geometry = (point, start, end, level)
    tones, columns, envelopes, flux_drive, complete, provenance = _tone_columns(
        batch, tracks, row_geometry, source, flux_point, exact
    )
    groups = _fold_carriers(batch, tones, columns, provenance, row_geometry, drives)
    flux_drive |= _waveform_varies(batch, point, start, end)
    width = int(tones.max(initial=0))
    shift_content, inversions = _shift_contents(batch, point, start, level, source)
    levels, level_index = np.unique(level, axis=0, return_inverse=True)
    has_collapse_operators = np.array(
        [
            bool(source.model(tuple(int(v) for v in lev)).collapse_operators)
            for lev in levels
        ],
        dtype=bool,
    )[level_index]
    reject_jump_flux = np.zeros_like(has_collapse_operators)
    if np.any(has_collapse_operators):
        changed = (point[1:] == point[:-1]) & np.any(level[1:] != level[:-1], axis=1)
        moving_points = point[1:][changed]
        reject_jump_flux = has_collapse_operators & (
            flux_drive
            | (batch.flux_waveform is not None)
            | np.isin(point, moving_points)
        )
    table = SegmentTable(
        point,
        start,
        duration,
        level,
        tones,
        columns.port[:, :width],
        columns.frequency[:, :width],
        columns.amplitude[:, :width],
        columns.theta[:, :width],
        columns.envelope[:, :width],
        columns.offset[:, :width],
        envelopes,
        batch.flux_waveform,
        shift_content=shift_content,
        complete_pulses=complete,
        has_collapse_operators=has_collapse_operators,
        carrier_groups=groups,
    )
    return Geometry(
        table,
        batch.points,
        flux_drive,
        reject_jump_flux,
        stark_order_inversions=inversions,
    )


def _shift_contents(
    batch: TimelineBatch,
    point: NDArray[np.int64] | None,
    start: NDArray[np.float64],
    levels: NDArray[np.int64],
    source: ModelSource,
) -> tuple[NDArray[np.bytes_], tuple[StarkOrderInversion, ...]]:
    """Register every shift; point=None means one retained row per input point."""
    contents = np.zeros(len(start), dtype="S64")
    inversions: list[StarkOrderInversion] = []
    for index, shifts in enumerate(batch.segment_shifts):
        for shift in shifts:
            if point is None:
                rows = (index,) if start[index] == shift.start_ns else ()
            else:
                rows = np.flatnonzero((point == index) & (start == shift.start_ns))
            content = source.register_shift(shift)
            for selected in rows:
                contents[selected] = content
                # Validate shapes before preparing kernels. Inversions are report-only.
                level = tuple(int(v) for v in levels[selected])
                shifted = source.shifted_model(level, content)
                reversed_pairs = np.flatnonzero(np.diff(shifted.energies_ghz) < 0)
                if not len(reversed_pairs):
                    continue
                base = source.model(level).energies_ghz
                for state in reversed_pairs:
                    inversions.append(
                        StarkOrderInversion(
                            (int(state), int(state + 1)),
                            int(batch.points[index]),
                            (shift.start_ns, shift.end_ns),
                            float(base[state + 1] - base[state]),
                            float(
                                shift.energy_shift_ghz[state]
                                - shift.energy_shift_ghz[state + 1]
                            ),
                        )
                    )
    return contents, tuple(inversions)


def _single_dc_span(batch: TimelineBatch, start: NDArray[np.float64]) -> bool:
    """Check for a positive retained span at the round DC level at each point."""
    flux = batch.flux
    if (
        batch.tracks
        or batch.flux_waveform is not None
        or len(flux.start_ns) != len(start)
        or flux.level.any()
        or np.any(start >= batch.end_ns)
    ):
        return False
    # The schedule supplies one zero knot per point. Leave signed-zero event
    # ties to the general planner, which chooses the representative event.
    return not np.signbit(flux.start_ns).any() and not any(
        start[index] < time < batch.end_ns[index] or copysign(1.0, time) < 0
        for index, times in enumerate(batch.segment_boundaries)
        for time in times
    )


def _dc_continuation_starts(
    batches: Sequence[TimelineBatch],
) -> list[NDArray[np.float64]]:
    """Return point-aligned starts only when the whole acquire fits the fast path."""
    starts = []
    loops = batches[0].flux.level.shape[1]
    for batch in batches:
        start = batch.start_ns
        if (
            start is None
            or not len(start)
            or batch.flux.level.shape[1] != loops
            or not _single_dc_span(batch, start)
        ):
            return []
        starts.append(start)
    return starts


def _plan_dc_continuations(
    source: ModelSource,
    batches: Sequence[TimelineBatch],
    starts: Sequence[NDArray[np.float64]],
    cancel: CancellationQuery,
) -> Geometry:
    """Build one global table, with one un-driven continued row per point."""
    dc_level = (0,) * batches[0].flux.level.shape[1]
    shifts, collapses = [], []
    inversions = []
    for batch, start in zip(batches, starts, strict=True):
        content, observed = _shift_contents(
            batch, None, start, batch.flux.level, source
        )
        shifts.append(content)
        inversions.extend(observed)
        collapses.append(
            np.full(len(start), bool(source.model(dc_level).collapse_operators))
        )
        if cancel.is_set():
            raise Cancelled()
    points = _point_ids(batches)
    count = len(points)
    start = np.concatenate(starts)
    # The event at the shot origin is +0 even when continuation supplies -0.
    start[start == 0] = 0.0
    end = np.concatenate([batch.end_ns for batch in batches])
    empty_int = np.empty((count, 0), dtype=np.int64)
    empty_float = np.empty((count, 0), dtype=np.float64)
    table = SegmentTable(
        timeline=np.arange(count, dtype=np.int64),
        start_ns=start,
        duration_ns=end - start,
        level=np.zeros((count, len(dc_level)), dtype=np.int64),
        tones=np.zeros(count, dtype=np.int64),
        tone_port=empty_int,
        tone_frequency_ghz=empty_float,
        tone_amplitude=empty_float,
        tone_theta_rad=empty_float,
        tone_envelope=empty_int,
        tone_envelope_offset_ns=empty_float,
        envelopes=(EnvelopeSpec("constant"),),
        shift_content=np.concatenate(shifts),
        complete_pulses=np.ones(count, dtype=bool),
        has_collapse_operators=np.concatenate(collapses),
    )
    # There is no flux motion, and continuation inputs cannot share prefixes.
    return Geometry(
        table,
        points,
        np.zeros(count, dtype=bool),
        np.zeros(count, dtype=bool),
        initial_densities=_initial_densities(source, batches),
        stark_order_inversions=tuple(inversions),
    )


def plan(
    source: ModelSource,
    batches: Sequence[TimelineBatch],
    *,
    cancel: CancellationQuery,
    routes: Collection[tuple[RowKey, Use]] = (),
) -> tuple[Geometry, ModelSource]:
    """Build global geometry, binding validated routes; check cancellation between batches."""
    for batch in batches:
        if batch.initial_densities is not None:
            shape(
                batch.initial_densities,
                (len(batch.points), *source.initial_density.shape),
                "initial densities",
            )
    if batches and not routes and (starts := _dc_continuation_starts(batches)):
        return _plan_dc_continuations(source, batches, starts, cancel), source
    plateau_cache: _PlateauCache = {}
    drives = FoldedDrives(source)
    geometries = []
    for batch in batches:
        geometries.append(_batch_geometry(batch, source, plateau_cache, drives))
        if cancel.is_set():
            raise Cancelled()
    geometry = _merge_geometries(source, batches, geometries)
    if routes:
        timeline_for = {
            point: index for index, point in enumerate(geometry.points.tolist())
        }
        bound = {
            int(np.searchsorted(geometry.table.timeline, timeline_for[key.point_id]))
            + key.segment_index: use
            for key, use in routes
        }
        geometry = replace(geometry, routes=bound)
    # Prefix certificates and input bindings require a shared source density.
    if geometry.initial_densities is None:
        from ._prefix import certify

        geometry = replace(geometry, table=certify(geometry.table, geometry.routes))
    return geometry, drives.source(batches)


def _point_ids(batches: Sequence[TimelineBatch]) -> NDArray[np.int64]:
    points = np.concatenate([batch.points for batch in batches])
    if len(np.unique(points)) != len(points):
        raise ValueError("point indices must be unique across batches")
    return points


def _merge_geometries(
    source: ModelSource,
    batches: Sequence[TimelineBatch],
    geometries: Sequence[Geometry],
) -> Geometry:
    points = _point_ids(batches)
    tables = [g.table for g in geometries]
    width = max(table.tone_port.shape[1] for table in tables)
    columns = {
        name: []
        for name in SegmentTable.__dataclass_fields__
        if name
        not in (
            "envelopes",
            "flux_waveform",
            "flux_waveform_available",
            "prefix_group",
            "prefix_no_drive",
            "prefix_inputs",
            "carrier_groups",
        )
    }
    envelopes: list[EnvelopeSpec] = []
    envelope_ids: dict[str, int] = {}
    timeline_base = 0
    inversions: list[StarkOrderInversion] = []
    for geometry in geometries:
        table = geometry.table
        inversions.extend(geometry.stark_order_inversions)
        remap = np.empty(len(table.envelopes), dtype=np.int64)
        for index, envelope in enumerate(table.envelopes):
            if envelope.identity not in envelope_ids:
                envelope_ids[envelope.identity] = len(envelopes)
                envelopes.append(envelope)
            remap[index] = envelope_ids[envelope.identity]
        for name in columns:
            column = getattr(table, name)
            if name == "timeline":
                column = column + timeline_base
            if name.startswith("tone_"):
                pad = -1 if name in ("tone_port", "tone_envelope") else 0
                if name == "tone_envelope":
                    column = np.where(column >= 0, remap[np.maximum(column, 0)], -1)
                column = np.pad(
                    column, ((0, 0), (0, width - column.shape[1])), constant_values=pad
                )
            columns[name].append(column)
        timeline_base += len(geometry.points)
    waveform = _combine_waveforms(batches)
    combined = SegmentTable(
        timeline=np.concatenate(columns["timeline"]),
        start_ns=np.concatenate(columns["start_ns"]),
        duration_ns=np.concatenate(columns["duration_ns"]),
        level=np.concatenate(columns["level"]),
        tones=np.concatenate(columns["tones"]),
        shift_content=np.concatenate(columns["shift_content"]),
        complete_pulses=np.concatenate(columns["complete_pulses"]),
        has_collapse_operators=np.concatenate(columns["has_collapse_operators"]),
        tone_port=np.concatenate(columns["tone_port"]),
        tone_frequency_ghz=np.concatenate(columns["tone_frequency_ghz"]),
        tone_amplitude=np.concatenate(columns["tone_amplitude"]),
        tone_theta_rad=np.concatenate(columns["tone_theta_rad"]),
        tone_envelope=np.concatenate(columns["tone_envelope"]),
        tone_envelope_offset_ns=np.concatenate(columns["tone_envelope_offset_ns"]),
        envelopes=tuple(envelopes),
        carrier_groups=_merge_carrier_groups(tables),
        flux_waveform=waveform,
        flux_waveform_available=(
            np.concatenate(
                [
                    np.full(
                        len(batch.points), batch.flux_waveform is not None, dtype=bool
                    )
                    for batch in batches
                ]
            )
            if waveform is not None
            else None
        ),
    )
    return Geometry(
        combined,
        points,
        np.concatenate([g.flux_drive for g in geometries]),
        np.concatenate([g.reject_jump_flux for g in geometries]),
        initial_densities=_initial_densities(source, batches),
        stark_order_inversions=tuple(inversions),
    )


def _merge_carrier_groups(
    tables: Sequence[SegmentTable],
) -> dict[int, tuple[CarrierGroup, ...]]:
    """Translate per-batch sidecar rows into the complete table's row space."""
    groups = {}
    base = 0
    for table in tables:
        groups.update(
            {base + row: group for row, group in table.carrier_groups.items()}
        )
        base += len(table.timeline)
    return groups


def _initial_densities(
    source: ModelSource, batches: Sequence[TimelineBatch]
) -> NDArray[np.complex128] | None:
    if not any(batch.initial_densities is not None for batch in batches):
        return None
    return np.concatenate(
        [
            batch.initial_densities
            if batch.initial_densities is not None
            else np.repeat(source.initial_density[None], len(batch.points), axis=0)
            for batch in batches
        ]
    )


def _combine_waveforms(batches: Sequence[TimelineBatch]) -> FluxWaveform | None:
    """Concatenate ragged samples; absent batches get inert per-point samples.

    The availability mask keeps absent timelines distinguishable from physical
    zero flux so a continuous kernel can reject them explicitly.
    """
    if all(batch.flux_waveform is None for batch in batches):
        return None
    counts, times, values = [], [], []
    for batch in batches:
        waveform = batch.flux_waveform
        if waveform is None:
            counts.append(np.ones(len(batch.points), dtype=np.int64))
            times.append(np.zeros(len(batch.points)))
            values.append(np.zeros((len(batch.points), batch.flux.level.shape[1])))
        else:
            counts.append(np.diff(waveform.offsets))
            times.append(waveform.time_ns)
            values.append(waveform.flux)
    return FluxWaveform(
        np.r_[0, np.cumsum(np.concatenate(counts))],
        np.concatenate(times),
        np.concatenate(values),
    )
