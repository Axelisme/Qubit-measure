"""Shared physical path observations for integrated raw and batched traces."""

from collections.abc import Callable
from itertools import groupby
from math import prod
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import CancellationQuery, Cancelled, SamplingIdentity

from .._reuse import ReuseStore
from ..rebuild import current_trace, fingerprint
from ._chain_paths import EventDraw, event_states
from ._event_cache import EventPlanCache, FlatTables, Tables, event_key
from ._integrated_paths import DrivenGrid, FlatRawPaths, IntegratedPaths
from ._jump_paths import JumpPaths, PathRates, can_precompute_wait_scales
from ._noise import noise_root
from ._raw_line import RawLine
from ._sampling_rng import SamplingPurpose, sampling_rng
from ._time import adc_to_device_time_ns
from .model import RealArray
from .projection import ProjectionChain

if TYPE_CHECKING:
    from .model import ReadoutModel
    from .raw import PreparedRawShots
    from .readout_batch import ReadoutBatch, ReadoutEvent
    from .request import ReadoutPulse, SampleGrid


type _EventPlans = dict[tuple[int, int], IntegratedPaths | FlatRawPaths]
type _PointGroup = tuple[tuple[int, ...], NDArray[np.int64]]


class _Observation(NamedTuple):
    prepared: "PreparedRawShots"
    rng: np.random.Generator
    traces: bool
    output: dict[int, RealArray]
    offsets: dict[int, int]


class EventPlanMemo:
    """Publish deterministic event plans, driven coupling and CDFs for one live batch."""

    def __init__(
        self, cache: EventPlanCache | None, coupling_store: ReuseStore | None
    ) -> None:
        self._cache = cache
        self._coupling_store = coupling_store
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
            self._coupling_store = None
            self._events = None
            self._chain_cdfs = None
            self._grid = None

    def plans(
        self, prepared: "PreparedRawShots", event_index: int, *, flat: bool
    ) -> _EventPlans:
        with self._lock:
            if self._events is not None and event_index in self._events:
                if (trace := current_trace.get()) is not None:
                    trace.record("observer", "hit", event=event_index)
                return self._events[event_index]
            trace = current_trace.get()
            started = perf_counter() if trace is not None else 0.0
            retired = self._events is None
            grid = self._grid
            if flat and self._events is not None and self._line is None:
                self._line = RawLine(prepared.batches[0][1].model, self._coupling_store)
            line = self._line
            cache = self._cache
        build = EventPlanCache.EventBuild(cache) if cache is not None else None
        working_grid = None if not flat or grid is None else grid.copy()
        # One line/grid setup serves all ADC contents, including table hits.
        if trace is not None:
            trace.record(
                "observer_setup",
                "build",
                event=event_index,
                seconds=perf_counter() - started,
            )
        plans = _build_event_plans(
            prepared,
            event_index,
            flat=flat,
            line=line,
            driven_grid=working_grid,
            retention="retired" if retired else build,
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
    path_rates = None
    offsets = dict.fromkeys((channel for channel, _ in batches), 0)
    for event_index, draw in enumerate(
        event_states(readout, reps, identity, memo=memo, flat=flat)
    ):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        rng = sampling_rng(identity, SamplingPurpose.JUMP_PATH, event_index)
        observation = _Observation(prepared, rng, traces, output, offsets)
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
    _add_receiver_noise(prepared, output, identity, traces=traces)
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
    # observers that declined the modal tables.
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
        values, paths = observer.draw_flat(initial, end, path_rates, observation.rng)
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


type _Retention = EventPlanCache.EventBuild | Literal["retired"] | None


def _miss_reason(retention: _Retention, key: bytes | None, *, found: bool) -> str:
    if retention == "retired":
        return "retired"
    if retention is None or not retention.enabled:
        return "disabled"
    if key is None:
        return "unsupported"
    return "route_changed" if found else "unknown"


def _lookup_event(
    prepared: "PreparedRawShots",
    batch: "ReadoutBatch",
    event: "ReadoutEvent",
    reuse: EventPlanCache.EventBuild | None,
    line: RawLine | None,
    *,
    flat: bool,
) -> tuple[bytes | None, Tables | None, float]:
    """Return the actual key, retained tables and diagnostic lookup start."""
    key = None
    if reuse is not None:
        key = event_key(
            batch.model,
            event.pulses,
            event.grids,
            (prepared.rtol, prepared.atol),
            flat=flat,
            modes=line.modes if line is not None else None,
        )
    keyed = perf_counter() if current_trace.get() is not None else 0.0
    cached = reuse.lookup(key) if reuse is not None and key is not None else None
    return key, cached, keyed


def _assemble_observer(
    inputs: tuple[
        "ReadoutModel",
        tuple["ReadoutPulse", ...],
        tuple["SampleGrid", ...],
        float,
        float,
    ],
    line: RawLine | None,
    driven_grid: DrivenGrid | None,
    cached: Tables | None,
    *,
    flat: bool,
) -> tuple[FlatRawPaths | IntegratedPaths, bool]:
    """Return the chosen observer and whether it actually adopted cached tables."""
    if flat:
        candidate = FlatRawPaths(*inputs, line=line)
        tables = cached if isinstance(cached, FlatTables) else None
        if candidate.prepare_tables(driven_grid, cached=tables):
            return candidate, tables is not None
    sums = None if isinstance(cached, FlatTables) else cached
    return IntegratedPaths(*inputs, sums=sums), sums is not None


def _build_event_plans(
    prepared: "PreparedRawShots",
    event_index: int,
    *,
    flat: bool,
    line: RawLine | None = None,
    driven_grid: DrivenGrid | None = None,
    retention: _Retention = None,
) -> _EventPlans:
    """Prepare noiseless observers for one logical event, keyed by ADC and content."""
    reuse = (
        retention
        if isinstance(retention, EventPlanCache.EventBuild) and retention.enabled
        else None
    )
    trace = current_trace.get()
    plans: _EventPlans = {}
    for channel, batch in prepared.batches:
        for content, events in enumerate(batch.events):
            event = events[event_index]
            if not event.grids or not event.pulses:
                continue
            start = perf_counter() if trace is not None else 0.0
            inputs = (
                batch.model,
                event.pulses,
                event.grids,
                prepared.rtol,
                prepared.atol,
            )
            key, cached, keyed = _lookup_event(
                prepared, batch, event, reuse, line, flat=flat
            )
            looked = perf_counter() if trace is not None else 0.0
            before = trace.table_seconds if trace is not None else 0.0
            observer, adopted = _assemble_observer(
                inputs, line, driven_grid, cached, flat=flat
            )
            plans[channel, content] = observer
            if reuse is not None and key is not None and cached is None:
                tables = (
                    FlatTables(observer.tables, observer.means)
                    if isinstance(observer, FlatRawPaths)
                    else observer.plans
                )
                reuse.pending.append((key, tables))
            if trace is not None:
                elapsed = perf_counter() - looked
                build = trace.table_seconds - before
                reason = (
                    "hit"
                    if adopted
                    else _miss_reason(retention, key, found=cached is not None)
                )
                trace.record(
                    "event_table",
                    "hit" if adopted else "build",
                    reason=reason,
                    key=fingerprint(key) if key is not None else None,
                    channel=channel,
                    event=event_index,
                    content=content,
                    points=np.flatnonzero(batch.content_index == content).tolist(),
                    key_s=keyed - start,
                    lookup_s=looked - keyed if key is not None else None,
                    build_s=build,
                    observer_s=elapsed - build,
                )
    return plans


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
) -> None:
    """Add the ADC's per-read noise in event-major order, in place."""
    for channel, batch in prepared.batches:
        root = noise_root(batch.model.receiver.noise_covariance)
        if not np.any(root):
            continue
        shots = output[channel]
        read_shape = (*shots.shape[:2], *shots.shape[3:])
        grids = (grid for event in batch.events[0] for grid in event.grids)
        for read, grid in enumerate(grids):
            rng = sampling_rng(identity, SamplingPurpose.SHOT_NOISE, channel, read)
            noise = rng.standard_normal(read_shape) @ root.T
            if not traces:
                noise *= np.sqrt(len(grid.times_ns))
            shots[:, :, read] += noise
