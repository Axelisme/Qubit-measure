"""Shared physical path observations for integrated raw and batched traces."""

from collections.abc import Callable
from itertools import groupby
from math import prod
from threading import Lock
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import CancellationQuery, Cancelled, SamplingIdentity
from zcu_tools.simulate.compilation import warmup_njit

from ._chain_paths import EventDraw, event_states
from ._event_cache import EventPlanCache, FlatTables, event_key
from ._integrated_paths import DrivenGrid, FlatRawPaths, IntegratedPaths
from ._jump_paths import JumpPaths, PathRates, can_precompute_wait_scales
from ._noise import noise_root
from ._raw_line import RawLine
from ._sampling_rng import SamplingPurpose, sampling_rng
from ._time import adc_to_device_time_ns
from .model import RealArray
from .projection import ProjectionChain

if TYPE_CHECKING:
    from .raw import PreparedRawShots
    from .readout_batch import ReadoutBatch


type _EventPlans = dict[tuple[int, int], IntegratedPaths | FlatRawPaths]


class _FlatGroup(NamedTuple):
    """Call-local paths and locations for a post-noise rounding check."""

    plan: FlatRawPaths
    paths: JumpPaths
    jumped: NDArray[np.int64]
    points: NDArray[np.int64]
    offset: int
    content: int
    event_index: int


type _PointGroup = tuple[tuple[int, ...], NDArray[np.int64]]


class _Observation(NamedTuple):
    prepared: "PreparedRawShots"
    rng: np.random.Generator
    traces: bool
    output: dict[int, RealArray]
    offsets: dict[int, int]
    rounding: list[_FlatGroup]


class EventPlanMemo:
    """Publish deterministic event plans, driven coupling and CDFs for one live batch."""

    def __init__(self, cache: EventPlanCache | None) -> None:
        self._cache = cache
        self._lock = Lock()
        self._events: dict[int, _EventPlans] | None = {}
        self._chain_cdfs: dict[int, RealArray] | None = {}
        self._line: RawLine | None = None
        self._grid: DrivenGrid | None = {}

    def retire(self) -> None:
        """Disable reuse, including by in-flight builders that borrowed the line."""
        with self._lock:
            if self._line is not None:
                self._line.retire()
                self._line = None
            self._cache = None
            self._events = None
            self._chain_cdfs = None
            self._grid = None

    def plans(
        self, prepared: "PreparedRawShots", event_index: int, *, flat: bool
    ) -> _EventPlans:
        with self._lock:
            if self._events is not None and event_index in self._events:
                return self._events[event_index]
            grid = self._grid
            if flat and self._events is not None and self._line is None:
                self._line = RawLine(prepared.batches[0][1].model)
            line = self._line
            cache = self._cache
        build = EventPlanCache.EventBuild(cache) if cache is not None else None
        working_grid = None if not flat or grid is None else grid.copy()
        plans = _build_event_plans(
            prepared,
            event_index,
            flat=flat,
            line=line,
            driven_grid=working_grid,
            reuse=build if build is not None and build.enabled else None,
        )
        with self._lock:
            # A late solve uses its own result without refilling a retired memo
            # or overwriting another builder's sample table.
            if self._events is not None:
                if build is not None:
                    build.publish()
                if working_grid is not None and self._grid is grid:
                    self._grid = working_grid
                return self._events.setdefault(event_index, plans)
        return plans

    def chain_cdf(self, event_index: int, rows: Callable[[], RealArray]) -> RealArray:
        """Reuse deterministic conditional CDF rows only while the batch is live."""
        with self._lock:
            cdfs = self._chain_cdfs
            if cdfs is not None:
                if (cdf := cdfs.get(event_index)) is None:
                    cdf = cdfs[event_index] = rows().cumsum(axis=-1)
                return cdf
        return rows().cumsum(axis=-1)


def physical_shots(
    prepared: "PreparedRawShots",
    identity: SamplingIdentity,
    *,
    traces: bool = False,
    cancel: CancellationQuery | None = None,
    memo: EventPlanMemo | None = None,
) -> dict[int, RealArray]:
    """Observe one physical CTMC path per read event and shot.

    Return owned float64 (points,reps,reads[,samples],IQ) arrays. Within each
    event all ADCs and grids share initial states and paths. Each event has its
    own jump stream shared by all shots and point groups, and each ADC/read has
    its own noise stream. Traces require equal sample counts per ADC.
    For integrated raw, memo is the source's batch generation; traces omit it.
    Raise Cancelled at event or point-group checkpoints if cancel is set.
    """
    readout = prepared.readout
    point_dims = (
        readout.initial.shape[:-1]
        if isinstance(readout, ProjectionChain)
        else readout.weights.shape[:-1]
    )
    points_count = prod(point_dims)
    batches, reps = prepared.batches, prepared.reps
    output = _shot_arrays(prepared, points_count, traces=traces)
    if not batches or not reps or not points_count:
        return output
    flat = not traces and _flat_batch(prepared)
    groups = _point_groups(prepared, points_count)
    flat_groups: list[_FlatGroup] = []
    path_rates = None
    offsets = dict.fromkeys((channel for channel, _ in batches), 0)
    for event_index, draw in enumerate(
        event_states(readout, reps, identity, memo=memo, flat=flat)
    ):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        rng = sampling_rng(identity, SamplingPurpose.JUMP_PATH, event_index)
        observation = _Observation(prepared, rng, traces, output, offsets, flat_groups)
        plans = (
            _build_event_plans(prepared, event_index, flat=flat)
            if memo is None
            else memo.plans(prepared, event_index, flat=flat)
        )
        for group in groups:
            if flat:
                path_rates = _observe_flat_group(
                    observation, plans, event_index, draw, group, path_rates
                )
            else:
                _observe_general_group(observation, plans, event_index, draw, group)
            if cancel is not None and cancel.is_set():
                raise Cancelled()
        for channel, batch in batches:
            offsets[channel] += len(batch.events[0][event_index].grids)
    _add_receiver_noise(
        prepared, output, identity, traces=traces, flat_groups=flat_groups
    )
    for channel, batch in batches:
        if batch.output_order is None:
            continue
        order = batch.output_order[batch.content_index][:, None, :]
        if np.all(order == np.arange(order.shape[-1])):
            continue
        output[channel] = np.take_along_axis(
            output[channel],
            order[..., None, None] if traces else order[..., None],
            axis=2,
        )
    return output


def _observe_flat_group(
    observation: _Observation,
    plans: _EventPlans,
    event_index: int,
    draw: EventDraw,
    group: _PointGroup,
    path_rates: PathRates | None,
) -> PathRates | None:
    ((channel, batch),) = observation.prepared.batches
    (content,), points = group
    # Admission requires a pulse and grids in every content, including any
    # observers that declined the modal prefix.
    observer = plans[channel, content]
    offset = observation.offsets[channel]
    # With one observer and a float64 delay, the observer's emitted window
    # bounds all sampling. Other delay types can promote differently.
    end = observer.end
    if type(batch.model.receiver.time_of_flight_ns) not in (float, np.float64):
        end = max(end, _receiver_end(batch, content, event_index))
    rates = batch.model.rates_per_ns
    initial = draw.states[points].ravel()
    if isinstance(observer, FlatRawPaths):
        if path_rates is None:
            path_rates = PathRates.prepare(rates)
        values, paths, jumped = observer.draw_flat(
            initial, end, path_rates, observation.rng
        )
        if len(jumped):
            observation.rounding.append(
                _FlatGroup(
                    observer, paths, jumped, points, offset, content, event_index
                )
            )
    else:
        paths = JumpPaths.draw(initial, observer.start, end, rates, observation.rng)
        values = np.stack(observer.evaluate(paths), axis=1)
    _store_group_values(observation.output[channel], points, offset, values)
    draw.follow(points, paths, end)
    return path_rates


def _receiver_end(batch: "ReadoutBatch", content: int, event_index: int) -> float:
    grids = batch.events[content][event_index].grids
    return max(
        (
            adc_to_device_time_ns(
                float(grid.times_ns[-1]),
                time_of_flight_ns=batch.model.receiver.time_of_flight_ns,
            )
            for grid in grids
        ),
        default=-np.inf,
    )


def _observe_general_group(
    observation: _Observation,
    plans: _EventPlans,
    event_index: int,
    draw: EventDraw,
    group: _PointGroup,
) -> None:
    key, points = group
    prepared = observation.prepared
    batches = prepared.batches
    observers = [
        (channel, plans[channel, content])
        for (channel, _), content in zip(batches, key, strict=True)
        if (channel, content) in plans
    ]
    if not observers:
        return
    # Receiver-only windows still bound the shared physical event.
    end = max(
        max(observer.end for _, observer in observers),
        max(
            _receiver_end(batch, content, event_index)
            for (_, batch), content in zip(batches, key, strict=True)
        ),
    )
    paths = JumpPaths.draw(
        draw.states[points].ravel(),
        min(observer.start for _, observer in observers),
        end,
        batches[0][1].model.rates_per_ns,
        observation.rng,
    )
    for channel, observer in observers:
        assert isinstance(observer, IntegratedPaths)
        offset = observation.offsets[channel]
        values = np.stack(observer.evaluate(paths, traces=observation.traces), axis=1)
        _store_group_values(observation.output[channel], points, offset, values)
    draw.follow(points, paths, end)


def _store_group_values(
    output: RealArray, points: NDArray[np.int64], offset: int, values: RealArray
) -> None:
    if len(points) == 1:
        output[points[0], :, offset : offset + values.shape[1]] = values
        return
    output[points, :, offset : offset + values.shape[1]] = values.reshape(
        (len(points), output.shape[1], *values.shape[1:])
    )


def _shot_arrays(
    prepared: "PreparedRawShots", points_count: int, *, traces: bool
) -> dict[int, RealArray]:
    output = {}
    for channel, batch in prepared.batches:
        counts = tuple(
            len(grid.times_ns) for event in batch.events[0] for grid in event.grids
        )
        if traces and len(set(counts)) != 1:
            raise ValueError("trace reads of one ADC must have equal sample counts")
        if traces:
            output[channel] = np.zeros(
                (points_count, prepared.reps, len(counts), counts[0], 2)
            )
        else:
            # Both the path and noise passes write a complete read at a time.
            # Keep shots contiguous within each read, without changing axes.
            reads = np.zeros((len(counts), points_count, prepared.reps, 2))
            output[channel] = reads.transpose(1, 2, 0, 3)
        _fill_empty_events(batch, output[channel], traces=traces)
    return output


def _flat_batch(prepared: "PreparedRawShots") -> bool:
    if not isinstance(prepared.readout, ProjectionChain) or len(prepared.batches) != 1:
        return False
    batch = prepared.batches[0][1]
    return (
        batch.model.cavity_count in (1, 2)
        and all(
            event.grids and len(event.pulses) == 1 and event.pulses[0].envelope is None
            for events in batch.events
            for event in events
        )
        and can_precompute_wait_scales(batch.model.rates_per_ns)
    )


def _point_groups(prepared: "PreparedRawShots", points_count: int) -> list[_PointGroup]:
    # ADCs may deduplicate contents differently. Group by the complete tuple.
    keys = [
        tuple(int(batch.content_index[p]) for _, batch in prepared.batches)
        for p in range(points_count)
    ]
    ordered = sorted(range(points_count), key=keys.__getitem__)
    return [
        (key, np.array(list(group), dtype=np.int64))
        for key, group in groupby(ordered, key=keys.__getitem__)
    ]


def _build_event_plans(
    prepared: "PreparedRawShots",
    event_index: int,
    *,
    flat: bool,
    line: RawLine | None = None,
    driven_grid: DrivenGrid | None = None,
    reuse: EventPlanCache.EventBuild | None = None,
) -> _EventPlans:
    """Prepare noiseless observers for one logical event, keyed by ADC and content."""
    plans: _EventPlans = {}
    for channel, batch in prepared.batches:
        for content, events in enumerate(batch.events):
            event = events[event_index]
            if not event.grids or not event.pulses:
                continue
            inputs = (
                batch.model,
                event.pulses,
                event.grids,
                prepared.rtol,
                prepared.atol,
            )
            key = None
            cached = None
            if reuse is not None:
                key = event_key(
                    batch.model,
                    event.pulses,
                    event.grids,
                    (prepared.rtol, prepared.atol),
                    flat=flat,
                    modes=line.modes[0]
                    if line is not None and line.modes is not None
                    else None,
                )
                if key is not None:
                    cached = reuse.lookup(key)
            if flat:
                candidate = FlatRawPaths(*inputs, line=line)
                prefixes = cached if isinstance(cached, FlatTables) else None
                if candidate.prepare_prefixes(driven_grid, cached=prefixes):
                    plans[channel, content] = candidate
                    if reuse is not None and key is not None and cached is None:
                        reuse.pending.append(
                            (key, FlatTables(candidate.tables, candidate.means))
                        )
                    continue
            sums = None if isinstance(cached, FlatTables) else cached
            general = IntegratedPaths(*inputs, reuse=sums)
            if reuse is not None and key is not None and cached is None:
                reuse.pending.append((key, general.plans))
            plans[channel, content] = general
    return plans


@warmup_njit(
    "(float64[:, :, :, :], none, float64[::1], int64[::1], int64[::1], int64)",
    "(float64[:, :, :, :], float64[:, :, :, :], float64[::1], int64[::1], int64[::1], int64)",
    "(float64[:, :, :, ::1], none, float64[::1], int64[::1], int64[::1], int64)",
    "(float64[:, :, :, ::1], float64[:, :, :, ::1], float64[::1], int64[::1], int64[::1], int64)",
    nogil=True,
)
def _needs_rounding(clean, noise, margins, points, jumped, offset):
    eps = np.finfo(np.float64).eps
    for shot in jumped:
        point = points[shot // clean.shape[1]]
        rep = shot % clean.shape[1]
        for read in range(len(margins)):
            for iq in range(2):
                value = clean[point, rep, offset + read, iq]
                scale = abs(value)
                if noise is not None:
                    sample = noise[point, rep, offset + read, iq]
                    scale += abs(sample)
                    value += sample
                if not np.isfinite(value):
                    return True
                if 0.5 - abs(value - np.rint(value)) <= margins[read] + 4 * eps * scale:
                    return True
    return False


def _resolve_flat_rounding(
    prepared: "PreparedRawShots",
    shots: RealArray,
    noise: RealArray | None,
    groups: list[_FlatGroup],
) -> None:
    """Redo only ambiguous groups in the original arithmetic, with the same paths."""
    batch = prepared.batches[0][1]
    for group in groups:
        if not _needs_rounding(
            shots, noise, group.plan.margins, group.points, group.jumped, group.offset
        ):
            continue
        count = len(group.plan.grids)
        columns = slice(group.offset, group.offset + count)
        point = group.points[group.jumped // prepared.reps]
        rep = group.jumped % prepared.reps
        event = batch.events[group.content][group.event_index]
        observer = IntegratedPaths(
            batch.model,
            event.pulses,
            event.grids,
            prepared.rtol,
            prepared.atol,
            reuse=group.plan.line,
        )
        original = np.stack(observer.evaluate(group.paths), axis=1)
        shots[point, rep, columns] = original[group.jumped]


def _fill_empty_events(
    batch: "ReadoutBatch", shots: RealArray, *, traces: bool
) -> None:
    """Fill receiver-only windows without constructing physical path observers."""
    for content, events in enumerate(batch.events):
        offset = 0
        for event in events:
            if not event.pulses:
                for index, grid in enumerate(event.grids):
                    shots[batch.content_index == content, :, offset + index] = (
                        batch.model.receiver.offset
                        * (1 if traces else len(grid.times_ns))
                    )
            offset += len(event.grids)


def _add_receiver_noise(
    prepared: "PreparedRawShots",
    output: dict[int, RealArray],
    identity: SamplingIdentity,
    *,
    traces: bool,
    flat_groups: list[_FlatGroup],
) -> None:
    """Add the ADC's per-read noise in event-major order, in place."""
    for channel, batch in prepared.batches:
        root = noise_root(batch.model.receiver.noise_covariance)
        shots = output[channel]
        noise = None
        if np.any(root):
            noise = _receiver_noise(
                shots, batch, identity, channel, root, traces=traces
            )
        if flat_groups:
            _resolve_flat_rounding(prepared, shots, noise, flat_groups)
        if noise is not None:
            shots += noise


def _receiver_noise(
    shots: RealArray,
    batch: "ReadoutBatch",
    identity: SamplingIdentity,
    channel: int,
    root: RealArray,
    *,
    traces: bool,
) -> RealArray:
    """Assemble per-read draws in the shot layout used by the rounding fallback."""
    noise = np.empty_like(shots)
    read_shape = (*shots.shape[:2], *shots.shape[3:])
    grids = (grid for event in batch.events[0] for grid in event.grids)
    for read, grid in enumerate(grids):
        rng = sampling_rng(identity, SamplingPurpose.SHOT_NOISE, channel, read)
        values = rng.standard_normal(read_shape) @ root.T
        if not traces:
            values *= np.sqrt(len(grid.times_ns))
        noise[:, :, read] = values
    return noise
