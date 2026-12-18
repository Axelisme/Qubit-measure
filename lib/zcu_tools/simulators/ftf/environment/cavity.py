"""Sequential FTF density and dominant-branch cavity memory composition."""

from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate import routing
from zcu_tools.simulate.adc import (
    CavityAverageCache,
    ProjectionChain,
    ProjectionReadout,
    ReadoutPulse,
    jump_transfer,
    normalize_populations,
)
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import (
    Cancelled,
    CaptureBuffer,
    Engine,
    EvolutionResult,
    FluxSchedule,
    FluxWaveform,
    ModelSource,
    NoValidKernel,
    PathDiagnostics,
    RoutingFacts,
    SampledRWAProbeMemo,
    StarkOrderInversion,
    TimelineBatch,
    merge_path_diagnostics,
    read_capture_metadata,
    segment_spans,
)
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
from zcu_tools.simulators.ftf.environment._triggered_mist import ReadMist, TriggeredMist
from zcu_tools.simulators.ftf.environment.numeric import EVOLUTION_BUDGET, resonators
from zcu_tools.simulators.ftf.environment.photon_limits import FTFPhotonMonitor
from zcu_tools.simulators.ftf.environment.template import FTFModelFacts, FTFTemplatePlan
from zcu_tools.simulators.ftf.physics import CavityDrive

_CAVITY_SPAN_CACHE_BYTES = 512 * 1024**2


class ProjectiveCapture:
    """FTF-owned provenance alongside a single acquire's Engine recordings."""

    def __init__(self, buffer: CaptureBuffer) -> None:
        self._buffer = buffer
        self.spans: dict[str, object] = {}

    @contextmanager
    def recording(
        self,
        round_index: int,
        point: int,
        span: tuple[float, float],
        provenance: dict[str, object],
    ) -> Generator[None]:
        """Associate one routing.evolve's recording with its FTF origin.

        round_index is the zero-based software round. point is the original
        flattened C-order acquisition index. span gives the absolute start and
        end in ns.

        provenance uses decimal-string Engine row IDs. The history route maps
        them to tuples of DC state indices under histories. The chain route
        supplies a zero-based event_index and maps them to DC state indices
        under nodes. Before the first projection, the event and node state
        are both None.

        On exit, including failure, use the capture ID from the first row
        appended in this scope. With no new row, write nothing. The explicit
        round_index, point and span_ns take precedence over provenance keys.
        """
        before = len(self._buffer.records)
        try:
            yield
        finally:
            records = self._buffer.records
            if len(records) > before:
                capture_id = read_capture_metadata(records[before])["capture_id"]
                self.spans[capture_id] = {
                    **provenance,
                    "round_index": round_index,
                    "point": point,
                    "span_ns": span,
                }


@dataclass(frozen=True)
class CavityEvolutionOptions:
    """Controls shared by every span in one cavity composition.

    telemetry: Whether evolution collects per-family CPU and routing reports.
    families: Allowlist applied to every evolution span. None allows all families.
    cancel: Read-only query checked before each projective node advances and
        at Engine checkpoints, or None to disable Stop. Cancellation raises
        Cancelled and returns no partial composition.
    evolving: Scope around each routing.evolve, including failed calls.
    reading: Scope around cavity field propagation and population readout.
        Both scopes default to no observation and must not suppress errors.
    """

    telemetry: bool
    families: Collection[str] | None = None
    capture: CaptureBuffer | None = None
    """Acquire-owned buffer forwarded to every evolve, or None to disable recording."""
    cancel: CancellationQuery | None = None
    evolving: Callable[[], AbstractContextManager[None]] = nullcontext
    reading: Callable[[], AbstractContextManager[None]] = nullcontext
    round_index: int = 0
    projective_capture: ProjectiveCapture | None = None
    probe_memo: SampledRWAProbeMemo | None = None
    """Preparation-owned sampled guard memo, or None to use only evolve-local facts."""
    photon_monitor: FTFPhotonMonitor | None = None
    """Preparation-owned photon diagnostic, or None to skip early onset work."""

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


@dataclass
class _Outcome:
    timeline: _CavityTimeline
    weight: float
    history: tuple[int, ...]


@dataclass(frozen=True)
class ProjectiveSpan:
    """One solved absolute span and its rows in caller and Engine coordinates.

    point is the original acquisition point. histories pairs each Engine point
    ID with its ordered projected states. Membership and Stark inversions use
    those same Engine IDs, independently of batch or result row order.
    """

    point: int
    span_ns: tuple[float, float]
    histories: tuple[tuple[int, tuple[int, ...]], ...]
    point_members: Mapping[str, tuple[int, ...]]
    stark_order_inversions: tuple[StarkOrderInversion, ...]


@dataclass(frozen=True)
class _ProjectiveSpanResult:
    routing_facts: tuple[RoutingFacts, ...]
    paths: PathDiagnostics
    diagnostic: ProjectiveSpan


@dataclass(frozen=True)
class ProjectionEvolution:
    """FTF outcome continuation products in result.points order.

    result: final density mixtures and merged evolution diagnostics.
    readout: normalized weights and conditional populations for every ordered
        logical event, including an unobserved terminal event.
    outcomes: retained history count per point, including zeros when floor=0.
    pruned_weight: cumulative removed probability per point before redistribution.
    spans: author diagnostics for every completed span, with Engine row IDs.
    """

    result: EvolutionResult
    readout: ProjectionReadout
    outcomes: tuple[int, ...]
    pruned_weight: tuple[float, ...]
    spans: tuple[ProjectiveSpan, ...]


def _point_batch(batch: TimelineBatch, point: int) -> TimelineBatch:
    row = slice(point, point + 1)
    flux_rows = slice(batch.flux.offsets[point], batch.flux.offsets[point + 1])
    flux = FluxSchedule(
        np.array([0, flux_rows.stop - flux_rows.start], dtype=np.int64),
        batch.flux.start_ns[flux_rows],
        batch.flux.level[flux_rows],
    )
    waveform = batch.flux_waveform
    if waveform is not None:
        samples = slice(waveform.offsets[point], waveform.offsets[point + 1])
        waveform = FluxWaveform(
            np.array([0, samples.stop - samples.start], dtype=np.int64),
            waveform.time_ns[samples],
            waveform.flux[samples],
        )
    return replace(
        batch,
        points=batch.points[row],
        end_ns=batch.end_ns[row],
        tracks=tuple(
            replace(
                track,
                start_ns=track.start_ns[row],
                duration_ns=track.duration_ns[row],
                frequency_ghz=track.frequency_ghz[row],
                phase_rad=track.phase_rad[row],
                amplitude=track.amplitude[row],
                envelope_index=track.envelope_index[row],
                active=track.active[row],
            )
            for track in batch.tracks
        ),
        flux=flux,
        flux_waveform=waveform,
        segment_boundaries=(batch.segment_boundaries[point],),
    )


def _project_outcomes(
    outcomes: list[_Outcome], floor: float
) -> tuple[list[_Outcome], float]:
    expanded = []
    removed = 0.0
    for outcome in outcomes:
        timeline = outcome.timeline
        probabilities = normalize_populations(timeline.density[0].diagonal().real)
        for state, probability in enumerate(probabilities):
            weight = outcome.weight * float(probability)
            if weight < floor:
                removed += weight
                continue
            density = np.zeros_like(timeline.density)
            density[0, state, state] = 1
            expanded.append(
                _Outcome(
                    replace(
                        timeline, density=density, fields=np.zeros_like(timeline.fields)
                    ),
                    weight,
                    (*outcome.history, state),
                )
            )
    if not expanded:
        point = outcomes[0].timeline.batch.points[0]
        raise ValueError(
            f"point {point}: projection_weight_floor {floor} removed every FTF outcome"
        )
    retained = sum(outcome.weight for outcome in expanded)
    for outcome in expanded:
        outcome.weight /= retained
    return expanded, removed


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


@dataclass
class _ProjectionState:
    floor: float
    identities: dict[int, tuple[int, tuple[int, ...]]] = field(default_factory=dict)

    def row_id(self, point: int, history: tuple[int, ...]) -> int:
        # Keep all history lengths representable without truncating state indices.
        identity = np.asarray((point, *history), dtype="<i8")
        digest = sha256(b"ftf-projective-row\0" + identity.tobytes()).digest()
        row_id = int.from_bytes(digest[:8], "little") >> 1
        key = (point, history)
        if self.identities.setdefault(row_id, key) != key:
            raise ValueError(f"FTF projective row ID collision for {key}")
        return row_id


def _evolve_outcomes(
    engine: Engine,
    outcomes: list[_Outcome],
    facts: FTFModelFacts,
    read_starts: tuple[float, ...],
    projection: _ProjectionState,
    *,
    options: CavityEvolutionOptions,
) -> tuple[list[_Outcome], list[_ProjectiveSpanResult], float]:
    results = []
    survival = 1.0
    point = int(outcomes[0].timeline.batch.points[0])
    for step, span in enumerate(outcomes[0].timeline.spans[0]):
        start, end = span
        if start in read_starts:
            with options.reading():
                outcomes, removed = _project_outcomes(outcomes, projection.floor)
            survival *= 1 - removed
        # Engine owns routing usage and results (ADR-0078). Rows have caller
        # identities; the outcome list keeps its original sampling order.
        rows: dict[int, _Outcome] = {}
        with options.reading():
            batches = []
            for outcome in outcomes:
                if options.cancel is not None and options.cancel.is_set():
                    raise Cancelled()
                row_id = projection.row_id(point, outcome.history)
                rows[row_id] = outcome
                batches.append(
                    outcome.timeline.advance(
                        step, points=np.array([row_id], dtype=np.int64)
                    )
                )
        histories = tuple((row_id, outcome.history) for row_id, outcome in rows.items())
        recording = (
            nullcontext()
            if options.projective_capture is None
            else options.projective_capture.recording(
                options.round_index,
                point,
                span,
                {"histories": {str(row_id): states for row_id, states in histories}},
            )
        )
        with recording, options.evolving(), engine.defer_stark_order_warnings():
            try:
                result = options.evolve_span(engine, facts.source, batches)
            except Cancelled:
                raise
            except NoValidKernel as error:
                rejected = [
                    rows[row_id].history for row_id in error.points if row_id in rows
                ]
                raise NoValidKernel(
                    f"FTF projective point {point} span [{start:g}, {end:g}] ns "
                    f"histories {rejected}: {error}",
                    domain=error.domain,
                    points=(point,),
                    segments=error.segments,
                    attempted=error.attempted,
                ) from error
            except Exception as error:
                error.add_note(
                    f"FTF projective point {point} span [{start:g}, {end:g}] ns "
                    f"batch histories {[history for _, history in histories]}"
                )
                raise
        for row_id, density in zip(result.points, result.densities, strict=True):
            rows[row_id].timeline.density = density[None]
        results.append(
            _ProjectiveSpanResult(
                result.routing_facts,
                result.paths,
                ProjectiveSpan(
                    point,
                    span,
                    histories,
                    result.paths.point_members,
                    result.paths.stark_order_inversions,
                ),
            )
        )
    return outcomes, results, 1 - survival


def evolve_projective_plans(
    engine: Engine,
    plans: tuple[FTFTemplatePlan, ...],
    facts: FTFModelFacts,
    settings: FTFSettings,
    *,
    options: CavityEvolutionOptions,
) -> ProjectionEvolution:
    """Project at each read start and continue each history through cavity spans.

    Plans use one common ordered event topology. Each outcome owns its DC
    density and semiclassical dominant-state cavity field; herald pulses drive
    those fields on the same span path as untriggered cavity pulses. Rank-1
    projection uses retained DC energy states, not IQ clusters. ADC CTMC jumps
    affect IQ only and never feed back into this continuation.

    Low-weight histories are pruned at settings.numerics.projection_weight_floor
    and retained weights redistributed proportionally after each projection.
    A zero floor retains even zero-weight histories. Removing every outcome
    raises ValueError naming its point and floor. Engine failures include the
    original point, absolute span, and history context. Cancellation is checked
    before advancing each outcome during span assembly and at Engine checkpoints.
    Cancellation raises Cancelled; no partial result is returned. Each evolve
    batches the current absolute span of one point. A row ID identifies the
    original point and history across spans and rounds. Densities return by ID
    before the next span.
    One acquire-local ADC cache shares flat second moments and all-state end
    fields across matching spans. It is cleared on success or failure.
    """
    points = np.concatenate([plan.batch.points for plan in plans])
    count = facts.source.initial_density.shape[0]
    rows = []
    spans = []
    pruned = []
    projection = _ProjectionState(settings.numerics.projection_weight_floor)
    cache = CavityAverageCache(max_bytes=_CAVITY_SPAN_CACHE_BYTES)
    try:
        pair = resonators(settings)
        for plan in plans:
            for point in range(len(plan.batch.points)):
                batch = _point_batch(plan.batch, point)
                reads = plan.projective_reads[point]
                pulses = (
                    *plan.cavity_drives[point],
                    *(p for read in reads for p in read.pulses),
                )
                timeline = _CavityTimeline(
                    batch,
                    segment_spans(batch),
                    (CavityDrive(facts.joint, pair, pulses, cache=cache),),
                    facts.source.initial_density[None].copy(),
                    np.zeros((1, 2), dtype=np.complex128),
                )
                outcomes, results, removed = _evolve_outcomes(
                    engine,
                    [_Outcome(timeline, 1.0, ())],
                    facts,
                    tuple(read.start_ns for read in reads),
                    projection,
                    options=options,
                )
                rows.append(outcomes)
                spans.extend(results)
                pruned.append(removed)
    finally:
        cache.clear()
    width = max(map(len, rows))
    weights = np.zeros((len(rows), width))
    events = len(rows[0][0].history) + 1
    populations = [np.zeros((len(rows), width, count)) for _ in range(events)]
    for values in populations:
        values[..., 0] = 1  # Valid populations for zero-weight padding.
    densities = np.zeros((len(rows), count, count), dtype=np.complex128)
    for point, outcomes in enumerate(rows):
        for index, outcome in enumerate(outcomes):
            weights[point, index] = outcome.weight
            for event, state in enumerate(outcome.history):
                populations[event][point, index] = np.eye(count)[state]
            with options.reading():
                populations[-1][point, index] = normalize_populations(
                    outcome.timeline.density[0].diagonal().real
                )
            densities[point] += outcome.weight * outcome.timeline.density[0]
    paths = _point_paths(
        merge_path_diagnostics([span.paths for span in spans]),
        {row_id: identity[0] for row_id, identity in projection.identities.items()},
    )
    return ProjectionEvolution(
        EvolutionResult(
            points,
            densities,
            paths,
            tuple(record for span in spans for record in span.routing_facts),
        ),
        ProjectionReadout(weights, tuple(populations)),
        tuple(map(len, rows)),
        tuple(pruned),
        tuple(span.diagnostic for span in spans),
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

    def onset_populations(self, *, at_start: bool) -> NDArray[np.float64]:
        if self.marginal is None:
            ((_, prefix),) = self.nodes.values()
            return prefix.density[0].diagonal().real
        if at_start:
            return self.marginal
        # Continued mass evolves; the identity-floor mass stays in its source.
        populations = self.marginal.copy()
        for state, node in self.nodes.values():
            assert state is not None
            weight = self.marginal[state]
            populations[state] -= weight
            populations += weight * node.density[0].diagonal().real
        return populations


@dataclass
class _ChainSolves:
    engine: Engine
    facts: FTFModelFacts
    options: CavityEvolutionOptions
    cache: CavityAverageCache
    jump_transitions: dict[float, NDArray[np.float64]] = field(default_factory=dict)
    routing_facts: list[RoutingFacts] = field(default_factory=list)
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

    def advance(
        self, layer: _NodeLayer, timeline: _CavityTimeline, steps: range
    ) -> None:
        monitor = self.options.photon_monitor
        onsets = timeline.onsets[0] if monitor is not None else {}
        if not layer.nodes and not onsets:
            return  # All rows are identity; there is nothing to solve or observe.
        for step in steps:
            span = timeline.spans[0][step]
            if monitor is not None and (pulses := onsets.get(span[0])):
                monitor.observe_drive(
                    pulses, layer.onset_populations(at_start=step == steps.start)
                )
            if layer.nodes:
                self._advance_span(layer, step, span)

    def continue_sources(
        self,
        timeline: _CavityTimeline,
        event: int,
        steps: range,
        states: list[int],
        marginal: NDArray[np.float64],
        fields: NDArray[np.complex128],
    ) -> dict[int, NDArray[np.complex128]]:
        """Continue each retained DC projector from its field at first control."""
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
        self.advance(_NodeLayer(point, event, nodes, marginal), timeline, steps)
        return {state: node.density[0] for state, node in nodes.values()}

    def _advance_span(
        self, layer: _NodeLayer, step: int, span: tuple[float, float]
    ) -> None:
        options = self.options
        point = layer.point
        nodes = tuple((row_id, state) for row_id, (state, _) in layer.nodes.items())
        batches = []
        with options.reading():
            for row_id, (_, timeline) in layer.nodes.items():
                if options.cancel is not None and options.cancel.is_set():
                    raise Cancelled()
                batches.append(
                    timeline.advance(step, points=np.array([row_id], dtype=np.int64))
                )
        start, end = span
        recording = (
            nullcontext()
            if options.projective_capture is None
            else options.projective_capture.recording(
                options.round_index,
                point,
                span,
                {
                    "event_index": layer.event,
                    "nodes": {str(row_id): state for row_id, state in nodes},
                },
            )
        )
        engine = self.engine
        location = f"FTF projective point {point} span [{start:g}, {end:g}] ns event {layer.event}"
        with recording, options.evolving(), engine.defer_stark_order_warnings():
            try:
                result = options.evolve_span(engine, self.facts.source, batches)
            except Cancelled:
                raise
            except NoValidKernel as error:
                states = [state for row_id, state in nodes if row_id in error.points]
                raise NoValidKernel(
                    f"{location} states {states}: {error}",
                    domain=error.domain,
                    points=(point,),
                    segments=error.segments,
                    attempted=error.attempted,
                ) from error
            except Exception as error:
                error.add_note(
                    f"{location} batch states {[state for _, state in nodes]}"
                )
                raise
        for row_id, density in zip(result.points, result.densities, strict=True):
            layer.nodes[row_id][1].density = density[None]
        self.routing_facts.extend(result.routing_facts)
        self.paths.append(result.paths)
        self.spans.append(
            ProjectiveNodeSpan(
                point,
                span,
                layer.event,
                nodes,
                result.paths.point_members,
                result.paths.stark_order_inversions,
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


@dataclass(frozen=True)
class _ReadBoundary:
    start_ns: float
    control_ns: float
    mist: ReadMist


def _free_interval(
    solves: _ChainSolves,
    read: _ReadBoundary,
    marginal: NDArray[np.float64],
    onsets: Mapping[float, tuple[ReadoutPulse, ...]],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64] | None]:
    """Return the CTMC duration, control-onset populations and optional bridge."""
    start, control, kick = read.start_ns, read.control_ns, read.mist.after
    free_end = control if kick is None else read.mist.window_end_ns
    duration = free_end - start
    pending = marginal @ solves.jump_transition(duration)
    if (monitor := solves.options.photon_monitor) is not None:
        for onset, tones in onsets.items():
            if start <= onset < control:
                if kick is not None and onset >= free_end:
                    weights = pending @ kick @ solves.jump_transition(onset - free_end)
                else:
                    weights = marginal @ solves.jump_transition(onset - start)
                monitor.observe_drive(tones, weights)
    if kick is None:
        return duration, pending, None
    bridge = kick @ solves.jump_transition(control - free_end)
    return duration, pending @ bridge, bridge


def _project_chain_point(
    solves: _ChainSolves,
    timeline: _CavityTimeline,
    pulses: tuple[ReadoutPulse, ...],
    reads: tuple[_ReadBoundary, ...],
    floor: float,
) -> _PointChain:
    spans = timeline.spans[0]
    end = reads[-1].start_ns
    indices = {start: step for step, (start, _) in enumerate(spans)}
    indices[end] = len(spans)
    point = int(timeline.batch.points[0])
    prefix_id = solves.row_id(point, None, None)
    solves.advance(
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
            duration, pending, bridge = _free_interval(solves, read, marginal, onsets)
            free.append(duration)
            departure = np.eye(len(initial))
        outputs = {}
        if control < stop:
            states = [int(state) for state in np.flatnonzero(pending >= floor)]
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
            outputs = solves.continue_sources(
                timeline,
                event,
                range(indices[control], indices[stop]),
                states,
                pending,
                fields,
            )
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
    return _PointChain(
        initial,
        tuple(free),
        tuple(departures),
        density,
        tuple(continued),
        tuple(skipped),
    )


def evolve_projection_chain(
    engine: Engine,
    plans: tuple[FTFTemplatePlan, ...],
    facts: FTFModelFacts,
    settings: FTFSettings,
    *,
    options: CavityEvolutionOptions,
    mist: TriggeredMist,
) -> ProjectionChainEvolution:
    """Evolve each point's ordered projective layers into ADC transition rows.

    Plans have a common topology with at least one nonterminal projection per
    point. Before the first control after each read, propagate populations by
    DC jump rates and the borrowed MIST tables, and build the fields from vacuum
    in each state's branch. If control follows, evolve the states whose control-onset marginal meets the
    floor; skipped rows are identity. Terminal density retains the evolved
    coherences. No sampled ADC state feeds back into ensemble solves. Errors
    retain span and node context. Stop raises Cancelled without a partial result.
    """
    points = np.concatenate([plan.batch.points for plan in plans])
    cache = CavityAverageCache(max_bytes=_CAVITY_SPAN_CACHE_BYTES)
    solves = _ChainSolves(engine, facts, options, cache)
    rows = []
    try:
        pair = resonators(settings)
        for plan in plans:
            for point, reads in enumerate(plan.projective_reads):
                batch = _point_batch(plan.batch, point)
                pulses = (
                    *plan.cavity_drives[point],
                    *(p for read in reads for p in read.pulses),
                )
                starts = tuple(read.start_ns for read in reads)
                batch, controls = control_boundaries(batch, starts, facts.joint.dc_flux)
                timeline = _CavityTimeline(
                    batch,
                    segment_spans(batch),
                    (CavityDrive(facts.joint, pair, pulses, cache=cache),),
                    facts.source.initial_density[None].copy(),
                    np.zeros((1, 2), dtype=np.complex128),
                    (_drive_onsets(plan.cavity_drives[point]),)
                    if options.photon_monitor is not None
                    else (),
                )
                end = float(batch.end_ns[0])
                with options.reading():
                    boundaries = tuple(
                        _ReadBoundary(
                            start,
                            control,
                            mist.read(plan, point, event, until_ns=control),
                        )
                        # After first control, its evolution spans take over the residual field.
                        for event, (start, control) in enumerate(
                            zip(starts, controls, strict=True)
                        )
                    ) + (_ReadBoundary(end, end, mist.read(plan, point, len(reads))),)
                rows.append(
                    _project_chain_point(
                        solves,
                        timeline,
                        pulses,
                        boundaries,
                        settings.numerics.projection_weight_floor,
                    )
                )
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
            tuple(solves.routing_facts),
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
) -> EvolutionResult:
    """Advance cavity-driven templates through evolution-owned final spans.

    plans share facts.source and contain absolute common-origin numeric controls.
    settings supplies the resonator parameters used by facts. options supplies
    the routing policy, telemetry switch and read-only cancel query. Each span
    receives the preceding DC density unchanged and all cavity branches start
    from the previous main branch's final field. The main branch is the maximum
    span-start population, ties choosing the lowest DC energy. This is a
    semiclassical approximation, not quantum cavity-state entanglement.

    With no cavity drives, retains the original single evolve call without
    continuation inputs. Undriven templates in mixed acquires also evolve once.
    Returns the final point-aligned EvolutionResult with merged author diagnostics
    and routing facts in evolution order. Pass the facts to routing.reuse with
    the same allowlist before reusing a retained result. Propagation and density
    validation failures pass through
    unchanged; no normalization, clipping or solver correction is performed.
    No engine model source, drive phase, envelope origin or flux is rebuilt.
    options.cancel is forwarded to every evolution span's chunk checkpoints; None
    disables cancellation. Cancelled propagates without a partial result.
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
            )
            for plan in plans
            if any(plan.cavity_drives)
        ]
        return _evolve_cavities(engine, plans, facts, timelines, options=options)
    finally:
        cache.clear()


def _evolve_cavities(
    engine: Engine,
    plans: tuple[FTFTemplatePlan, ...],
    facts: FTFModelFacts,
    timelines: list[_CavityTimeline],
    *,
    options: CavityEvolutionOptions,
) -> EvolutionResult:
    plain = tuple(plan.batch for plan in plans if not any(plan.cavity_drives))
    paths = []
    routing_facts = []
    output_points = []
    output_densities = []
    if plain:
        with options.evolving():
            result = options.evolve_span(engine, facts.source, plain)
        paths.append(result.paths)
        routing_facts.extend(result.routing_facts)
        output_points.append(result.points)
        output_densities.append(result.densities)
    points = np.concatenate([plan.batch.points for plan in plans])
    steps = max(
        (len(spans) for timeline in timelines for spans in timeline.spans), default=0
    )
    for step in range(steps):
        with options.reading():
            batches = tuple(
                timeline.advance(step, photon_monitor=options.photon_monitor)
                for timeline in timelines
            )
        with options.evolving(), engine.defer_stark_order_warnings():
            result = options.evolve_span(engine, facts.source, batches)
        paths.append(result.paths)
        routing_facts.extend(result.routing_facts)
        offset = 0
        for timeline in timelines:
            count = len(timeline.batch.points)
            timeline.density = result.densities[offset : offset + count]
            offset += count
    output_points.extend(timeline.batch.points for timeline in timelines)
    output_densities.extend(timeline.density for timeline in timelines)
    played_points = np.concatenate(output_points)
    order = np.argsort(played_points)
    positions = order[np.searchsorted(played_points[order], points)]
    return EvolutionResult(
        points,
        np.concatenate(output_densities)[positions],
        merge_path_diagnostics(paths),
        tuple(routing_facts),
    )
