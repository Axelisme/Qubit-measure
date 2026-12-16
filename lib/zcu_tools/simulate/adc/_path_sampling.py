"""Shared physical path observations for integrated raw and batched traces."""

from collections.abc import Iterator
from itertools import groupby
from math import prod
from struct import pack
from threading import Lock
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import CancellationQuery, Cancelled
from zcu_tools.simulate.compilation import warmup_njit

from ._integrated_paths import (
    DrivenCoupling,
    DrivenGrid,
    DrivenSolve,
    FlatRawPaths,
    IntegratedPaths,
    solve_driven_coupling,
)
from ._jump_paths import JumpPaths, PathRates, can_precompute_wait_scales
from ._noise import noise_root
from ._time import adc_to_device_time_ns
from .model import RealArray
from .projection import ProjectionChain, ProjectionReadout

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

    def __init__(self) -> None:
        self._lock = Lock()
        self._events: dict[int, _EventPlans] | None = {}
        self._chain_cdfs: dict[int, RealArray] | None = {}
        self._driven: dict[tuple[type, bytes], DrivenCoupling] | None = {}
        self._grid: DrivenGrid | None = {}

    def retire(self) -> None:
        with self._lock:
            self._events = None
            self._chain_cdfs = None
            self._driven = None
            self._grid = None

    def plans(
        self, prepared: "PreparedRawShots", event_index: int, *, flat: bool
    ) -> _EventPlans:
        with self._lock:
            if self._events is not None and event_index in self._events:
                return self._events[event_index]
            grid = self._grid
        working_grid = None if not flat or grid is None else grid.copy()
        plans = _build_event_plans(
            prepared,
            event_index,
            flat=flat,
            driven_solve=self._driven_coupling,
            driven_grid=working_grid,
        )
        with self._lock:
            # A late solve uses its own result without refilling a retired memo
            # or overwriting another builder's sample table.
            if self._events is not None:
                if working_grid is not None and self._grid is grid:
                    self._grid = working_grid
                return self._events.setdefault(event_index, plans)
        return plans

    def _driven_coupling(
        self, a: NDArray[np.complex128], v: NDArray[np.complex128], omega: float
    ) -> DrivenCoupling:
        # A flat batch has exactly one model. The guarded solve depends only
        # on its generator and the carrier detuning, not on pulse coordinates.
        if type(omega) not in (float, np.float64):
            return solve_driven_coupling(a, v, omega)
        key = type(omega), pack("!d", omega)
        with self._lock:
            if (
                self._driven is not None
                and (cached := self._driven.get(key)) is not None
            ):
                return cached
        coupling = solve_driven_coupling(a, v, omega)
        with self._lock:
            if self._driven is not None:
                return self._driven.setdefault(key, coupling)
        return coupling

    def chain_cdf(self, event_index: int, probabilities: RealArray) -> RealArray | None:
        """Get the event's row-wise CDF, or None if already retired on lookup."""
        with self._lock:
            cdfs = self._chain_cdfs
            if cdfs is None:
                return None
            if (cdf := cdfs.get(event_index)) is None:
                cdf = cdfs[event_index] = probabilities.cumsum(axis=-1)
            return cdf


def physical_shots(
    prepared: "PreparedRawShots",
    rng: np.random.Generator,
    *,
    traces: bool = False,
    cancel: CancellationQuery | None = None,
    memo: EventPlanMemo | None = None,
) -> dict[int, RealArray]:
    """Observe one outcome per shot, with an independent CTMC per read event.

    Return owned float64 (points,reps,reads[,samples],IQ) arrays. Within each
    event all ADCs and grids share initial states and paths; noise is independent
    per receiver/read/sample. Traces require equal sample counts per ADC.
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
    observation = _Observation(prepared, rng, traces, output, offsets, flat_groups)
    for event_index, states in enumerate(
        _event_states(readout, reps, rng, memo=memo, flat=flat)
    ):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        plans = (
            _build_event_plans(prepared, event_index, flat=flat)
            if memo is None
            else memo.plans(prepared, event_index, flat=flat)
        )
        for group in groups:
            if flat:
                path_rates = _observe_flat_group(
                    observation, plans, event_index, states, group, path_rates
                )
            else:
                _observe_general_group(observation, plans, event_index, states, group)
            if cancel is not None and cancel.is_set():
                raise Cancelled()
        for channel, batch in batches:
            offsets[channel] += len(batch.events[0][event_index].grids)
    _add_receiver_noise(prepared, output, rng, traces=traces, flat_groups=flat_groups)
    for channel, batch in batches:
        order = batch.column_order[batch.content_index][:, None, :]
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
    states: NDArray[np.int64],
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
    initial = states[points].ravel()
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
    states: NDArray[np.int64],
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
        states[points].ravel(),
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


def _store_group_values(
    output: RealArray, points: NDArray[np.int64], offset: int, values: RealArray
) -> None:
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
        shape = (points_count, prepared.reps, len(counts))
        output[channel] = np.zeros((*shape, *((counts[0],) if traces else ()), 2))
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
    driven_solve: DrivenSolve = solve_driven_coupling,
    driven_grid: DrivenGrid | None = None,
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
            if flat:
                candidate = FlatRawPaths(*inputs, driven_solve=driven_solve)
                if candidate.prepare_prefixes(driven_grid):
                    plans[channel, content] = candidate
                    continue
            plans[channel, content] = IntegratedPaths(*inputs)
    return plans


def _resolve_flat_rounding(
    prepared: "PreparedRawShots",
    shots: RealArray,
    noise: RealArray | None,
    groups: list[_FlatGroup],
) -> None:
    """Redo only ambiguous groups in the original arithmetic, with the same paths."""
    batch = prepared.batches[0][1]
    for group in groups:
        count = len(group.plan.grids)
        columns = slice(group.offset, group.offset + count)
        point = group.points[group.jumped // prepared.reps]
        rep = group.jumped % prepared.reps
        if not group.plan.needs_exact_rounding(
            shots[point, rep, columns],
            None if noise is None else noise[point, rep, columns],
        ):
            continue
        event = batch.events[group.content][group.event_index]
        observer = IntegratedPaths(
            batch.model, event.pulses, event.grids, prepared.rtol, prepared.atol
        )
        original = np.stack(observer.evaluate(group.paths), axis=1)
        shots[point, rep, columns] = original[group.jumped]


@warmup_njit(
    "(float64[:, :, ::1], float64[:, ::1], none)",
    "(float64[:, :, ::1], float64[:, ::1], int64[:, ::1])",
    nogil=True,
)
def _classify_chain_states(cdf, uniforms, previous):
    """Gather the CDF row inside the shot loop; ignore the final boundary."""
    states = np.empty(uniforms.shape, np.int64)
    for point in range(states.shape[0]):
        for shot in range(len(states[point])):
            row = 0 if previous is None else previous[point, shot]
            states[point, shot] = np.searchsorted(
                cdf[point, row, :-1], uniforms[point, shot], side="right"
            )
    return states


def _chain_event_states(
    readout: ProjectionChain,
    reps: int,
    rng: np.random.Generator,
    memo: EventPlanMemo | None,
    *,
    flat: bool,
) -> Iterator[NDArray[np.int64]]:
    """Draw successive projection states, reusing CDF rows only within the memo."""
    state_count = readout.initial.shape[-1]
    initial = readout.initial.reshape((-1, 1, state_count))
    shot_shape = (len(initial), reps)
    cdf = memo.chain_cdf(0, initial) if memo is not None else None
    if cdf is None:
        cdf = initial.cumsum(axis=-1)
    uniforms = rng.random(shot_shape)
    states = (
        _classify_chain_states(cdf, uniforms, None)
        if flat
        else np.sum(uniforms[..., None] >= cdf[..., :-1], axis=-1)
    )
    yield states
    points = np.arange(len(initial))[:, None]
    for event_index, transition in enumerate(readout.transitions, start=1):
        rows = transition.reshape((len(initial), state_count, state_count))
        cdf = memo.chain_cdf(event_index, rows) if memo is not None else None
        if flat:
            # Keep the event's uniform block in C order, before any CTMC waiting
            # or destination draws. Only CDF lookup, not random sampling, is JITed.
            states = _classify_chain_states(
                rows.cumsum(axis=-1) if cdf is None else cdf,
                rng.random(shot_shape),
                states,
            )
        else:
            # Cumulative addition order is the same before or after gathering.
            selected = (
                rows[points, states].cumsum(axis=-1)[..., :-1]
                if cdf is None
                else cdf[points, states, :-1]
            )
            states = np.sum(rng.random(shot_shape)[..., None] >= selected, axis=-1)
        yield states


def _event_states(
    readout: ProjectionReadout | ProjectionChain,
    reps: int,
    rng: np.random.Generator,
    *,
    memo: EventPlanMemo | None = None,
    flat: bool = False,
) -> Iterator[NDArray[np.int64]]:
    """Yield projection states, interleaving each event draw with its CTMC draws."""
    if isinstance(readout, ProjectionChain):
        yield from _chain_event_states(readout, reps, rng, memo, flat=flat)
    else:
        weights = readout.weights.reshape((-1, readout.weights.shape[-1]))
        if weights.shape[-1] == 1:
            outcomes = np.zeros((len(weights), reps), dtype=np.int64)
        else:
            outcomes = np.sum(
                rng.random((len(weights), reps))[..., None]
                >= weights.cumsum(axis=-1)[:, None, :-1],
                axis=-1,
            )
        for populations in readout.populations:
            probabilities = populations.reshape((len(weights), weights.shape[-1], -1))
            selected = probabilities[np.arange(len(weights))[:, None], outcomes]
            yield np.sum(
                rng.random((len(weights), reps))[..., None]
                >= selected.cumsum(axis=-1)[..., :-1],
                axis=-1,
            )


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
    rng: np.random.Generator,
    *,
    traces: bool,
    flat_groups: list[_FlatGroup],
) -> None:
    """Add independent receiver noise in ADC/read order, in place.

    Traces receive sample covariance; integrated values receive each window's
    sample-count-scaled covariance. Keep this phase after every event's paths so
    the unprojected stream retains its original state/path/noise draw order.
    """
    for channel, batch in prepared.batches:
        root = noise_root(batch.model.receiver.noise_covariance)
        shots = output[channel]
        noise = None
        if np.any(root):
            noise = rng.standard_normal(shots.shape) @ root.T
            if not traces:
                counts = np.array(
                    [
                        len(grid.times_ns)
                        for event in batch.events[0]
                        for grid in event.grids
                    ]
                )
                noise *= np.sqrt(counts)[None, None, :, None]
        if flat_groups:
            _resolve_flat_rounding(prepared, shots, noise, flat_groups)
        if noise is not None:
            shots += noise
