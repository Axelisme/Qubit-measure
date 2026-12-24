"""Sequential FTF density and dominant-branch cavity memory composition."""

from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate import routing
from zcu_tools.simulate.adc import (
    CavityAverageCache,
    ProjectionChain,
    ReadoutPulse,
    jump_transfer,
    normalize_populations,
)
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import (
    Basis,
    Cancelled,
    CaptureBuffer,
    Engine,
    EvolutionResult,
    FluxLevel,
    ModelSource,
    NoValidKernel,
    PathDiagnostics,
    SampledRWAProbeMemo,
    StarkOrderInversion,
    TimelineBatch,
    batch_populations,
    merge_path_diagnostics,
    segment_spans,
)
from zcu_tools.simulate.photon_transitions import apply_to_density
from zcu_tools.simulate.rebuild import current_trace
from zcu_tools.simulators.ftf.config import FTFSettings
from zcu_tools.simulators.ftf.environment._cavity_timeline import (
    CavityTimeline as _CavityTimeline,
)
from zcu_tools.simulators.ftf.environment._cavity_timeline import (
    control_boundaries,
)
from zcu_tools.simulators.ftf.environment._cavity_timeline import (
    drive_onsets as _drive_onsets,
)
from zcu_tools.simulators.ftf.environment._projected_levels import (
    needs_full_basis,
    prefix_batch,
    projected_levels,
)
from zcu_tools.simulators.ftf.environment._projective_capture import (
    ProjectiveCapture as ProjectiveCapture,
)
from zcu_tools.simulators.ftf.environment._span_mist import SpanMist
from zcu_tools.simulators.ftf.environment._triggered_mist import (
    ReadBoundary,
    TriggeredMist,
)
from zcu_tools.simulators.ftf.environment.numeric import EVOLUTION_BUDGET, resonators
from zcu_tools.simulators.ftf.environment.photon_limits import FTFPhotonMonitor
from zcu_tools.simulators.ftf.environment.template import FTFModelFacts, FTFTemplatePlan
from zcu_tools.simulators.ftf.physics import CavityDrive
from zcu_tools.simulators.readout_limits import OCCUPIED_POPULATION

_CAVITY_SPAN_CACHE_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class CavityMist:
    """One preparation's MIST integrators on either side of the read handoff."""

    triggered: TriggeredMist
    """Transfer before the handoff, using each triggered read's vacuum origin."""
    span: SpanMist
    """Transfer through an evolution span, including any incoming cavity field."""


@dataclass(frozen=True)
class OccupiedInversion:
    """A Stark order inversion that affects a level holding population.

    entry is the Engine's inversion, with point an acquisition point index.
    populations: the larger of the span's start and end populations for each of
    entry.states at the span's flux, summed over all projective histories. At
    least one reaches OCCUPIED_POPULATION.
    """

    entry: StarkOrderInversion
    populations: tuple[float, float]


@dataclass(frozen=True)
class CavityEvolutionOptions:
    """Controls shared by every span in one cavity composition.

    telemetry: Whether evolution collects per-family CPU and routing reports.
    families: Allowlist applied to every evolution span. None allows all families.
    cancel: Read-only query checked before each projective node advances and
        at Engine checkpoints, or None to disable Stop. Cancellation raises
        Cancelled and returns no partial composition.
    modeling: Scope around building physical models, not around reusing them.
    evolving: Scope around each routing.evolve, including failed calls.
    reading: Scope around cavity field propagation and population readout.
        All three scopes default to no observation and must not suppress errors.
    """

    telemetry: bool
    families: Collection[str] | None = None
    capture: CaptureBuffer | None = None
    """Acquire-owned buffer forwarded to every evolve, or None to disable recording."""
    cancel: CancellationQuery | None = None
    modeling: Callable[[], AbstractContextManager[None]] = nullcontext
    evolving: Callable[[], AbstractContextManager[None]] = nullcontext
    reading: Callable[[], AbstractContextManager[None]] = nullcontext
    round_index: int = 0
    projective_capture: ProjectiveCapture | None = None
    probe_memo: SampledRWAProbeMemo | None = None
    """Preparation-owned sampled guard memo, or None to use only evolve-local facts."""
    photon_monitor: FTFPhotonMonitor | None = None
    """Preparation-owned photon diagnostic, or None to skip early onset work."""
    occupied_inversions: list[OccupiedInversion] = field(default_factory=list)
    """Preparation-owned output: the inversions to warn about, in solve order."""

    def evolve_span(
        self,
        engine: Engine,
        source: ModelSource,
        batches: Sequence[TimelineBatch],
    ) -> EvolutionResult:
        """Evolve one span with this preparation's shared policy and controls.

        The caller owns timing and capture provenance around the call.
        """
        return routing.evolve(
            engine,
            source,
            batches,
            families=self.families,
            budget=EVOLUTION_BUDGET,
            cancel=self.cancel,
            telemetry=self.telemetry,
            capture=self.capture,
            probe_memo=self.probe_memo,
        )


def _span_populations(
    source: ModelSource,
    level: FluxLevel,
    start: NDArray[np.complex128],
    end: NDArray[np.complex128],
) -> NDArray[np.float64]:
    """Return each state's larger start or end population in one span.

    start and end are DC-basis densities (M, M). The states are those of the
    model at level, the span's flux, which also numbers Stark inversions. A flux
    pulse can swap them with respect to the DC states.
    """

    def basis(at: FluxLevel) -> Basis:
        labels = tuple(str(state) for state in range(len(start)))
        return Basis(str(at), labels, source.model(at).eigenvectors)

    dc = (0,) * len(level)
    populations = batch_populations(np.stack((start, end)), basis(dc), basis(level))
    return populations.max(axis=0)


def _occupied_inversions(
    inversions: Iterable[StarkOrderInversion],
    populations: Mapping[int, NDArray[np.float64]],
) -> Iterator[OccupiedInversion]:
    """Select one span's inversions with an occupied state.

    inversions locate acquisition points, not projective row IDs. populations
    maps each of those points to its _span_populations.
    """
    for entry in inversions:
        lower, upper = (float(populations[entry.point][s]) for s in entry.states)
        if max(lower, upper) >= OCCUPIED_POPULATION:
            yield OccupiedInversion(entry, (lower, upper))


def _point_paths(
    paths: PathDiagnostics, row_points: Mapping[int, int]
) -> PathDiagnostics:
    """Attribute row membership and warnings to acquisition points."""
    members = {
        name: tuple(sorted({row_points[row_id] for row_id in ids}))
        for name, ids in paths.point_members.items()
    }
    return replace(
        paths,
        points_by_class={name: len(ids) for name, ids in members.items()},
        point_members=members,
        stark_order_inversions=tuple(
            replace(entry, point=row_points[entry.point])
            for entry in paths.stark_order_inversions
        ),
    )


@dataclass(frozen=True)
class ProjectiveNodeSpan:
    """Engine diagnostics for one point and span of one logical event layer.

    point and span_ns locate the solve in caller coordinates. event_index is
    the zero-based source event, or None for the prefix before any projection.
    nodes maps Engine row IDs to DC energy states (None for the prefix).
    Membership and Stark inversions use those same Engine row IDs.
    """

    point: int
    span_ns: tuple[float, float]
    event_index: int | None
    nodes: tuple[tuple[int, int | None], ...]
    point_members: Mapping[str, tuple[int, ...]]
    stark_order_inversions: tuple[StarkOrderInversion, ...]


@dataclass(frozen=True)
class ProjectionChainEvolution:
    """FTF projective result in result.points order.

    result includes the full density at terminal read start before projection.
    readout includes the terminal event even if no ADC observes it.
    continued_states counts source states solved per point and interval.
    identity_weight records the marginal below the floor at first control.
    Both diagnostics are zero for uncontrolled intervals.
    spans gives provenance for each actual Engine solve.
    """

    result: EvolutionResult
    readout: ProjectionChain
    continued_states: tuple[tuple[int, ...], ...]
    identity_weight: tuple[tuple[float, ...], ...]
    spans: tuple[ProjectiveNodeSpan, ...]


@dataclass
class _NodeLayer:
    point: int
    event: int | None
    # Keyed by the Engine identity so returned row order is immaterial.
    nodes: Mapping[int, tuple[int | None, _CavityTimeline]]
    marginal: NDArray[np.float64] | None = None
    levels: dict[int, int] = field(default_factory=dict)

    def density(self) -> NDArray[np.complex128]:
        """Return the DC density summed over this layer's weighted histories."""
        if self.marginal is None:
            ((_, prefix),) = self.nodes.values()
            return prefix.density[0]
        # Continued mass evolves; the identity-floor mass stays in its source.
        total = np.diag(self.marginal).astype(np.complex128)
        for state, node in self.nodes.values():
            assert state is not None
            weight = self.marginal[state]
            total[state, state] -= weight
            total += weight * node.density[0]
        return total

    def onset_populations(self, *, at_start: bool) -> NDArray[np.float64]:
        if at_start and self.marginal is not None:
            return self.marginal
        return self.density().diagonal().real


@dataclass(frozen=True)
class _LayerWork:
    layer: _NodeLayer
    timeline: _CavityTimeline
    steps: range


@dataclass(frozen=True)
class _ReadySpan:
    """One point's next step, shared by scheduling and diagnostics."""

    layer: _NodeLayer
    timeline: _CavityTimeline
    step: int

    @property
    def bounds(self) -> tuple[float, float]:
        return self.timeline.spans[0][self.step]


def _trace_origins(active: list[_ReadySpan]) -> AbstractContextManager[None]:
    """Preserve hardware points when continuation states receive synthetic row IDs."""
    trace = current_trace.get()
    if trace is None:
        return nullcontext()
    return trace.projected(
        {row: item.layer.point for item in active for row in item.layer.nodes}
    )


def _projective_failure(
    active: Sequence[_ReadySpan], error: NoValidKernel
) -> NoValidKernel:
    """Translate only failing Engine rows to their acquisition points and states."""
    locations = {}
    for item in active:
        layer = item.layer
        states = [
            state for row, (state, _) in layer.nodes.items() if row in error.points
        ]
        if states:
            start, end = item.bounds
            locations[layer.point] = (
                f"FTF projective point {layer.point} span [{start:g}, {end:g}] ns "
                f"event {layer.event} states {states}"
            )
    return NoValidKernel(
        f"{'; '.join(locations.values())}: {error}",
        domain=error.domain,
        points=tuple(locations),
        segments=error.segments,
        attempted=error.attempted,
    )


@dataclass
class _ChainSolves:
    engine: Engine
    facts: FTFModelFacts
    options: CavityEvolutionOptions
    cache: CavityAverageCache
    mist: SpanMist
    floor: float
    jump_transitions: dict[float, NDArray[np.float64]] = field(default_factory=dict)
    paths: list[PathDiagnostics] = field(default_factory=list)
    spans: list[ProjectiveNodeSpan] = field(default_factory=list)
    identities: dict[int, tuple[int, int | None, int | None]] = field(
        default_factory=dict
    )

    def jump_transition(self, duration: float) -> NDArray[np.float64]:
        if duration not in self.jump_transitions:
            self.jump_transitions[duration] = jump_transfer(
                self.facts.readout.rates_per_ns, duration
            )
        return self.jump_transitions[duration]

    def row_id(self, point: int, event: int | None, state: int | None) -> int:
        identity = (point, event, state)
        coordinates = np.asarray(
            [item if item is not None else -1 for item in identity], dtype="<i8"
        )
        digest = sha256(b"ftf-projective-node\0" + coordinates.tobytes()).digest()
        row_id = int.from_bytes(digest[:8], "little") >> 1
        if self.identities.setdefault(row_id, identity) != identity:
            raise ValueError(f"FTF projective row ID collision for {identity}")
        return row_id

    def advance(self, work: Sequence[_LayerWork]) -> None:
        """Advance one ready span per point, waiting for all rows before the next."""
        monitor = self.options.photon_monitor
        if len(self.facts.source.initial_density) > 12:
            self._select_levels(work)
        for offset in range(max(len(item.steps) for item in work)):
            active = []
            for item in work:
                if offset >= len(item.steps):
                    continue
                layer, timeline = item.layer, item.timeline
                step = item.steps[offset]
                span = timeline.spans[0][step]
                if monitor is not None and (pulses := timeline.onsets[0].get(span[0])):
                    monitor.observe_drive(
                        pulses, layer.onset_populations(at_start=offset == 0)
                    )
                if layer.nodes:
                    active.append(_ReadySpan(layer, timeline, step))
            if active:
                self._advance_span(active)

    def _select_levels(self, work: Sequence[_LayerWork]) -> None:
        """Estimate a DC prefix once for all spans to the next projection."""
        for item in work:
            layer = item.layer
            if not item.steps or not layer.nodes or layer.marginal is None:
                continue
            if self.options.cancel is not None and self.options.cancel.is_set():
                raise Cancelled()
            timeline = item.timeline
            waveform = timeline.batch.flux_waveform
            if waveform is not None and np.any(
                waveform.flux != self.facts.joint.dc_flux
            ):
                continue
            if any(any(timeline.flux_level(0, step)) for step in item.steps):
                continue
            model = self.facts.source.model((0, 0, 0), building=self.options.modeling)
            with self.options.evolving():
                layer.levels.update(
                    projected_levels(
                        model,
                        timeline.batch,
                        timeline.spans[0][item.steps.start][0],
                        timeline.spans[0][item.steps.stop - 1][1],
                        layer.marginal,
                        self.floor,
                    )
                )

    def source_layer(
        self,
        timeline: _CavityTimeline,
        event: int,
        states: list[int],
        marginal: NDArray[np.float64],
        fields: NDArray[np.complex128],
    ) -> _NodeLayer:
        """Start each retained DC projector with its field at first control."""
        point = int(timeline.batch.points[0])
        nodes = {}
        for state in states:
            density = np.zeros_like(timeline.density)
            density[0, state, state] = 1
            nodes[self.row_id(point, event, state)] = (
                state,
                replace(
                    timeline, density=density, fields=fields[state : state + 1].copy()
                ),
            )
        return _NodeLayer(point, event, nodes, marginal)

    def _advance_span(self, active: list[_ReadySpan]) -> None:
        options = self.options
        upper = len(self.facts.source.initial_density)
        batches: dict[int, list[TimelineBatch]] = {}
        transfers = {}
        targets = {}
        before = {}
        with options.reading():
            for item in active:
                layer = item.layer
                before[layer.point] = layer.density()
                for row_id, (state, timeline) in layer.nodes.items():
                    if options.cancel is not None and options.cancel.is_set():
                        raise Cancelled()
                    targets[row_id] = timeline
                    transfers[row_id] = timeline.transfers(item.step, self.mist).get(0)
                    batch = timeline.advance(
                        item.step, points=np.array([row_id], dtype=np.int64)
                    )
                    size = upper if state is None else layer.levels.get(state, upper)
                    if size < upper and state is not None:
                        if needs_full_basis(batch, size, self.facts.joint.energies_ghz):
                            del layer.levels[state]
                            size = upper
                        else:
                            batch = prefix_batch(batch, size)
                    batches.setdefault(size, []).append(batch)
        paths = []
        for size, group in batches.items():
            result = self._solve_group(active, size, group)
            paths.append(result.paths)
            with options.reading():
                for row_id, density in zip(
                    result.points, result.densities, strict=True
                ):
                    target = targets[row_id]
                    if size < upper:
                        padded = np.zeros_like(target.density[0])
                        padded[:size, :size] = density
                        density = padded
                    target.density = apply_to_density(density, transfers[row_id])[None]
        self._record_paths(active, before, merge_path_diagnostics(paths))

    def _solve_group(
        self, active: list[_ReadySpan], size: int, batches: list[TimelineBatch]
    ) -> EvolutionResult:
        options = self.options
        source = self.facts.evolution_source(size, modeling=options.modeling)
        rows = {int(batch.points[0]) for batch in batches}
        recording = (
            nullcontext()
            if options.projective_capture is None
            else options.projective_capture.recording(
                options.round_index,
                self.floor,
                {
                    str(row): {
                        "point": item.layer.point,
                        "span_ns": item.bounds,
                        "event_index": item.layer.event,
                        "state": state,
                        "weight": 1.0
                        if state is None or item.layer.marginal is None
                        else float(item.layer.marginal[state]),
                    }
                    for item in active
                    for row, (state, _) in item.layer.nodes.items()
                    if row in rows
                },
            )
        )
        engine = self.engine
        with (
            _trace_origins(active),
            recording as record_cost,
            options.evolving(),
            engine.defer_stark_order_warnings(),
        ):
            measured = (
                options if record_cost is None else replace(options, telemetry=True)
            )
            try:
                result = measured.evolve_span(engine, source, batches)
            except Cancelled:
                raise
            except NoValidKernel as error:
                raise _projective_failure(active, error) from error
            except Exception as error:
                for item in active:
                    layer = item.layer
                    origins = {row: state for row, (state, _) in layer.nodes.items()}
                    error.add_note(
                        f"FTF projective point {layer.point} span {item.bounds} "
                        f"event {layer.event} row to state {origins}"
                    )
                raise
            if record_cost is not None:
                record_cost(result.paths)
        return result

    def _record_paths(
        self,
        active: list[_ReadySpan],
        before: Mapping[int, NDArray[np.complex128]],
        paths: PathDiagnostics,
    ) -> None:
        """Partition membership and inversion evidence by original point."""
        self.paths.append(paths)
        members: dict[int, dict[str, list[int]]] = {}
        for name, ids in paths.point_members.items():
            for row in ids:
                point = self.identities[row][0]
                members.setdefault(point, {}).setdefault(name, []).append(row)
        warnings: dict[int, list[StarkOrderInversion]] = {}
        for entry in paths.stark_order_inversions:
            warnings.setdefault(self.identities[entry.point][0], []).append(entry)
        for item in active:
            layer = item.layer
            point = layer.point
            inversions = tuple(warnings.get(point, ()))
            self.spans.append(
                ProjectiveNodeSpan(
                    point,
                    item.bounds,
                    layer.event,
                    tuple((row, state) for row, (state, _) in layer.nodes.items()),
                    {name: tuple(ids) for name, ids in members.get(point, {}).items()},
                    inversions,
                )
            )
            if inversions:
                populations = _span_populations(
                    self.facts.source,
                    item.timeline.flux_level(0, item.step),
                    before[point],
                    layer.density(),
                )
                self.options.occupied_inversions.extend(
                    _occupied_inversions(
                        (replace(entry, point=point) for entry in inversions),
                        {point: populations},
                    )
                )


@dataclass(frozen=True)
class _PointChain:
    initial: NDArray[np.float64]
    free_ns: tuple[float, ...]
    departures: tuple[NDArray[np.float64], ...]
    density: NDArray[np.complex128]
    continued: tuple[int, ...]
    skipped: tuple[float, ...]


def _project_chain_point(
    solves: _ChainSolves,
    timeline: _CavityTimeline,
    pulses: tuple[ReadoutPulse, ...],
    reads: tuple[ReadBoundary, ...],
) -> Iterator[_LayerWork | _PointChain]:
    """Yield one layer per read, then the chain assembled from completed layers."""
    spans = timeline.spans[0]
    end = reads[-1].start_ns
    indices = {start: step for step, (start, _) in enumerate(spans)}
    indices[end] = len(spans)
    point = int(timeline.batch.points[0])
    prefix_id = solves.row_id(point, None, None)
    yield _LayerWork(
        _NodeLayer(point, None, {prefix_id: (None, timeline)}),
        timeline,
        range(indices[reads[0].start_ns]),
    )
    with solves.options.reading():
        initial = normalize_populations(timeline.density[0].diagonal().real)
        if reads[0].mist.before is not None:
            initial = initial @ reads[0].mist.before
    marginal, density = initial, timeline.density[0]
    departures, free, continued, skipped = [], [], [], []
    onsets = timeline.onsets[0] if solves.options.photon_monitor is not None else {}
    for event, (read, next_read) in enumerate(zip(reads[:-1], reads[1:], strict=True)):
        if solves.options.cancel is not None and solves.options.cancel.is_set():
            raise Cancelled()
        start, control, stop = read.start_ns, read.control_ns, next_read.start_ns
        with solves.options.reading():
            duration, pending, bridge = read.propagate_free(
                marginal, solves.jump_transition, onsets, solves.options.photon_monitor
            )
            free.append(duration)
            departure = np.eye(len(initial))
        layer = _NodeLayer(point, event, {}, pending)
        if control < stop:
            states = [int(state) for state in np.flatnonzero(pending >= solves.floor)]
            with solves.options.reading():
                fields = (
                    solves.cache.span(
                        solves.facts.readout,
                        pulses,
                        start,
                        control,
                        initial_time_ns=start,
                    ).final_fields
                    if states and control > start
                    else np.zeros((len(initial), 2), dtype=np.complex128)
                )
            layer = solves.source_layer(timeline, event, states, pending, fields)
        yield _LayerWork(layer, timeline, range(indices[control], indices[stop]))
        outputs = {
            state: node.density[0]
            for state, node in layer.nodes.values()
            if state is not None
        }
        with solves.options.reading():
            leftover = pending.copy()
            for state, output in outputs.items():
                departure[state] = normalize_populations(output.diagonal().real)
                leftover[state] = 0
            continued.append(len(outputs))
            skipped.append(float(leftover.sum()) if control < stop else 0.0)
            if stop == end:
                density = np.diag(leftover).astype(np.complex128)
                for state, output in outputs.items():
                    density += pending[state] * output
            if next_read.mist.before is not None:
                departure = departure @ next_read.mist.before
            if stop != end:
                marginal = pending @ departure
            departures.append(departure if bridge is None else bridge @ departure)
    yield _PointChain(
        initial,
        tuple(free),
        tuple(departures),
        density,
        tuple(continued),
        tuple(skipped),
    )


def _solve_layers(
    solves: _ChainSolves, chains: Sequence[Iterator[_LayerWork | _PointChain]]
) -> list[_PointChain]:
    """Finish each layer across all points before resuming the point chains."""
    rows = []
    # Plan topology guarantees the same number of reads, not equal span counts.
    for wave in zip(*chains, strict=True):
        work = []
        for part in wave:
            if isinstance(part, _PointChain):
                rows.append(part)
            else:
                work.append(part)
        if work:
            solves.advance(work)
    return rows


def evolve_projection_chain(
    engine: Engine,
    plans: tuple[FTFTemplatePlan, ...],
    facts: FTFModelFacts,
    settings: FTFSettings,
    *,
    options: CavityEvolutionOptions,
    mist: CavityMist,
) -> ProjectionChainEvolution:
    """Evolve each point's ordered projective layers into ADC transition rows.

    Plans have a common topology with at least one nonterminal projection per
    point. Before the first control or nonzero probe after each read, propagate
    populations by DC jump rates and the borrowed MIST tables, and build the
    fields from vacuum in each state's branch. If control or a probe follows,
    evolve the states whose marginal at the handoff meets the floor. Skipped
    rows stay in the source state through the continuation. Terminal density
    retains the evolved coherences. No sampled ADC state feeds back into ensemble solves. Errors
    retain span and node context. Stop raises Cancelled without a partial result.
    Appends Stark inversions of occupied levels to options.occupied_inversions.
    """
    points = np.concatenate([plan.batch.points for plan in plans])
    cache = CavityAverageCache(max_bytes=_CAVITY_SPAN_CACHE_BYTES)
    solves = _ChainSolves(
        engine,
        facts,
        options,
        cache,
        mist.span,
        settings.numerics.projection_weight_floor,
    )
    chains = []
    try:
        pair = resonators(settings)
        for plan in plans:
            for point, reads in enumerate(plan.projective_reads):
                batch = plan.batch.select_points([point])
                pulses = (
                    *plan.cavity_drives[point],
                    *(p for read in reads for p in read.pulses),
                )
                starts = tuple(read.start_ns for read in reads)
                batch, controls = control_boundaries(
                    batch, starts, facts.joint.dc_flux, plan.cavity_drives[point]
                )
                timeline = _CavityTimeline(
                    batch,
                    segment_spans(batch),
                    (CavityDrive(facts.joint, pair, pulses, cache=cache),),
                    facts.source.initial_density[None].copy(),
                    np.zeros((1, 2), dtype=np.complex128),
                    (_drive_onsets(plan.cavity_drives[point]),)
                    if options.photon_monitor is not None
                    else (),
                    (pulses,),
                )
                with options.reading():
                    boundaries = mist.triggered.boundaries(plan, point, controls)
                chains.append(
                    _project_chain_point(
                        solves,
                        timeline,
                        pulses,
                        boundaries,
                    )
                )
        rows = _solve_layers(solves, chains)
    finally:
        cache.clear()
    paths = _point_paths(
        merge_path_diagnostics(solves.paths),
        {row_id: identity[0] for row_id, identity in solves.identities.items()},
    )
    return ProjectionChainEvolution(
        EvolutionResult(
            points,
            np.stack([row.density for row in rows]),
            paths,
        ),
        ProjectionChain(
            np.stack([row.initial for row in rows]),
            facts.readout.rates_per_ns,
            tuple(
                np.array(layer)
                for layer in zip(*(row.free_ns for row in rows), strict=True)
            ),
            tuple(
                np.stack(layer)
                for layer in zip(*(row.departures for row in rows), strict=True)
            ),
        ),
        tuple(row.continued for row in rows),
        tuple(row.skipped for row in rows),
        tuple(solves.spans),
    )


def evolve_plans(
    engine: Engine,
    plans: tuple[FTFTemplatePlan, ...],
    facts: FTFModelFacts,
    settings: FTFSettings,
    *,
    options: CavityEvolutionOptions,
    mist: SpanMist,
) -> EvolutionResult:
    """Advance cavity-driven templates through evolution-owned final spans.

    plans share facts.source and contain absolute common-origin numeric controls.
    settings supplies the resonator parameters used by facts. options supplies
    the routing policy, telemetry switch and read-only cancel query. Each span
    receives the preceding DC density after any span-end MIST kick. All cavity
    branches start from the previous main branch's final field. The main branch
    is the maximum span-start population, ties choosing the lowest DC energy. This is a
    semiclassical approximation, not quantum cavity-state entanglement.

    With no cavity drives, retains the original single evolve call without
    continuation inputs. Undriven templates in mixed acquires also evolve once.
    Returns the final point-aligned EvolutionResult with merged diagnostics.
    Propagation and density validation failures pass through unchanged; no
    normalization, clipping or solver correction is performed.
    No engine model source, drive phase, envelope origin or flux is rebuilt.
    options.cancel is forwarded to every evolution span's chunk checkpoints; None
    disables cancellation. Cancelled propagates without a partial result.
    Appends Stark inversions of occupied levels to options.occupied_inversions.
    One byte-bounded ADC memo for moments and all-state end fields serves all
    g/e points in this composition serially. Return and exception paths release
    its contents. The engine and long-lived acquisition source retain no owner.
    """
    if not any(any(plan.cavity_drives) for plan in plans):
        with options.evolving():
            return options.evolve_span(
                engine,
                facts.source,
                tuple(plan.batch for plan in plans),
            )
    # ADR-0078: this composition alone owns the ADC memo's lifetime.
    cache = CavityAverageCache(max_bytes=_CAVITY_SPAN_CACHE_BYTES)
    try:
        pair = resonators(settings)
        timelines = [
            _CavityTimeline(
                plan.batch,
                segment_spans(plan.batch),
                tuple(
                    CavityDrive(facts.joint, pair, pulses, cache=cache)
                    for pulses in plan.cavity_drives
                ),
                np.repeat(
                    facts.source.initial_density[None], len(plan.batch.points), axis=0
                ),
                np.zeros((len(plan.batch.points), 2), dtype=np.complex128),
                tuple(_drive_onsets(pulses) for pulses in plan.cavity_drives)
                if options.photon_monitor is not None
                else (),
                plan.cavity_drives,
            )
            for plan in plans
            if any(plan.cavity_drives)
        ]
        return _evolve_cavities(
            engine, plans, facts, timelines, options=options, mist=mist
        )
    finally:
        cache.clear()


def _inverted_populations(
    source: ModelSource,
    timelines: list[_CavityTimeline],
    starts: list[NDArray[np.complex128]],
    step: int,
    inversions: Iterable[StarkOrderInversion],
) -> dict[int, NDArray[np.float64]]:
    """Map each inverted acquisition point to its _span_populations at this step.

    starts holds each timeline's densities before the step; the timelines hold
    those after it.
    """
    inverted = {entry.point for entry in inversions}
    return {
        int(point): _span_populations(
            source, timeline.flux_level(row, step), before[row], timeline.density[row]
        )
        for timeline, before in zip(timelines, starts, strict=True)
        for row, point in enumerate(timeline.batch.points)
        if point in inverted
    }


def _evolve_cavities(
    engine: Engine,
    plans: tuple[FTFTemplatePlan, ...],
    facts: FTFModelFacts,
    timelines: list[_CavityTimeline],
    *,
    options: CavityEvolutionOptions,
    mist: SpanMist,
) -> EvolutionResult:
    plain = tuple(plan.batch for plan in plans if not any(plan.cavity_drives))
    paths = []
    output_points = []
    output_densities = []
    if plain:
        with options.evolving():
            result = options.evolve_span(engine, facts.source, plain)
        paths.append(result.paths)
        output_points.append(result.points)
        output_densities.append(result.densities)
    points = np.concatenate([plan.batch.points for plan in plans])
    steps = max(
        (len(spans) for timeline in timelines for spans in timeline.spans), default=0
    )
    for step in range(steps):
        starts = [timeline.density for timeline in timelines]
        with options.reading():
            transfers = [timeline.transfers(step, mist) for timeline in timelines]
            batches = tuple(
                timeline.advance(step, photon_monitor=options.photon_monitor)
                for timeline in timelines
            )
        with options.evolving(), engine.defer_stark_order_warnings():
            result = options.evolve_span(engine, facts.source, batches)
        paths.append(result.paths)
        offset = 0
        with options.reading():
            for timeline, kicks in zip(timelines, transfers, strict=True):
                count = len(timeline.batch.points)
                densities = result.densities[offset : offset + count]
                if kicks:
                    densities = densities.copy()
                    for point, transfer in kicks.items():
                        densities[point] = apply_to_density(densities[point], transfer)
                timeline.density = densities
                offset += count
        if inversions := result.paths.stark_order_inversions:
            populations = _inverted_populations(
                facts.source, timelines, starts, step, inversions
            )
            options.occupied_inversions.extend(
                _occupied_inversions(inversions, populations)
            )
    output_points.extend(timeline.batch.points for timeline in timelines)
    output_densities.extend(timeline.density for timeline in timelines)
    played_points = np.concatenate(output_points)
    order = np.argsort(played_points)
    positions = order[np.searchsorted(played_points[order], points)]
    return EvolutionResult(
        points,
        np.concatenate(output_densities)[positions],
        merge_path_diagnostics(paths),
    )
