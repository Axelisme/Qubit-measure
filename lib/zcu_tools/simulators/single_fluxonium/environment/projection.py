"""DC rank-1 projection chains with jump-only and controlled spans."""

from collections.abc import Collection
from dataclasses import dataclass, replace
from itertools import pairwise
from math import prod
from time import monotonic

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate import routing
from zcu_tools.simulate.adc import ProjectionChain, jump_transfer, normalize_populations
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import (
    Basis,
    CaptureBuffer,
    Engine,
    ModelSource,
    PathDiagnostics,
    RoutingFacts,
    TimelineBatch,
    batch_populations,
    first_control_ns,
    merge_path_diagnostics,
)
from zcu_tools.simulators.single_fluxonium.environment._mist import (
    CavityMist,
    control_onsets,
)
from zcu_tools.simulators.single_fluxonium.environment.template import (
    SingleFluxoniumPlan,
)


@dataclass(frozen=True)
class ProjectionDiagnostics:
    """Author-only projection approximation and work, not measured IQ.

    points: flat request point IDs, in the same order as the following rows.
    continued_states: per-point counts of solved source rows for each transition,
        including solves that return identity.
    uncontinued_probability: per-point source marginal mass below the floor at
        control onset. Its row sum bounds path total variation.
    Both rows have reads-1 entries, excluding prefix and anything after terminal.
    Transitions without control report zero in both rows and do not prune.
    evolution_calls: actual routing.evolve calls, including prefixes. A call
        for one source state can continue multiple points.
    """

    points: tuple[int, ...]
    continued_states: tuple[tuple[int, ...], ...]
    uncontinued_probability: tuple[tuple[float, ...], ...]
    evolution_calls: int


@dataclass(frozen=True)
class ProjectionEvolution:
    """Noiseless projection chain and evolution/reuse diagnostics.

    readout: first-event probabilities and subsequent [source,target] rows.
    paths: merged engine diagnostics from all prefixes and continuations.
    routing_facts: ordered routing records for the prefixes and continuations;
        pass them to routing.reuse with the same allowlist before reuse.
    diagnostics: per-point transition approximation and actual work counts.
    """

    readout: ProjectionChain
    paths: PathDiagnostics
    routing_facts: tuple[RoutingFacts, ...]
    diagnostics: ProjectionDiagnostics


class ProjectionRunner:
    """Prepare DC-energy Markov chains without enumerating outcome histories.

    engine/source are the source-owned evolution resources. basis is the same
    retained DC energy basis as source densities and ADC labels. floor is the
    finite threshold in [0,1) for the source marginal at control onset. Only
    controlled points need solver rows; rows below floor remain identity.
    cancel is forwarded unchanged. capture is the acquire-owned CaptureBuffer
    forwarded to every prefix and controlled continuation; None disables recording.
    One runner serves one preparation. The chain exposes the jump-only time
    separately so the ADC can carry sampled states from one read to the next.
    paths retains completed span diagnostics even when prepare raises.
    evolve_wall_s sums every Engine call's wall seconds, including a failed call.
    It is None until the first timed call.
    """

    def __init__(
        self,
        engine: Engine,
        source: ModelSource,
        basis: Basis,
        floor: float,
        cancel: CancellationQuery | None,
        *,
        capture: CaptureBuffer | None = None,
    ) -> None:
        self.engine, self.source, self.basis = engine, source, basis
        self.floor, self.cancel = floor, cancel
        self.capture = capture

        self.paths: list[PathDiagnostics] = []
        self.evolve_wall_s: float | None = None
        self._routing_facts: list[RoutingFacts] = []

    def _advance(
        self,
        batch: TimelineBatch,
        families: Collection[str] | None,
    ) -> NDArray[np.complex128]:
        started = monotonic()
        try:
            result = routing.evolve(
                self.engine,
                self.source,
                (batch,),
                families=families,
                cancel=self.cancel,
                telemetry=True,
                capture=self.capture,
            )
        finally:
            self.evolve_wall_s = (self.evolve_wall_s or 0.0) + (monotonic() - started)
        self._routing_facts.extend(result.routing_facts)
        self.paths.append(result.paths)
        indices = {int(point): index for index, point in enumerate(result.points)}
        order = [indices[int(point)] for point in batch.points]
        return result.densities[order]

    def _departures(
        self,
        batch: TimelineBatch,
        controls: NDArray[np.float64],
        stops: NDArray[np.float64],
        adopted: NDArray[np.bool_],
        families: Collection[str] | None,
    ) -> NDArray[np.float64]:
        points, states = adopted.shape
        rows = np.broadcast_to(np.eye(states), (points, states, states)).copy()
        for state in np.flatnonzero(adopted.any(axis=0)):
            selected = np.flatnonzero(adopted[:, state])
            subset = (
                batch
                if len(selected) == points
                else batch.select_points(selected.tolist())
            )
            projected = np.zeros((len(selected), states, states), dtype=np.complex128)
            projected[:, state, state] = 1
            span = _read_span(subset, stops[selected], controls[selected], projected)
            rows[selected, state] = self._populations(self._advance(span, families))
        return rows

    def _populations(self, density: NDArray[np.complex128]) -> NDArray[np.float64]:
        return normalize_populations(batch_populations(density, self.basis, self.basis))

    def prepare(
        self,
        plans: tuple[SingleFluxoniumPlan, ...],
        point_dims: tuple[int, ...],
        *,
        dc_flux: NDArray[np.float64],
        mist: CavityMist | None = None,
        families: Collection[str] | None = None,
    ) -> ProjectionEvolution:
        """Evolve plans into one immutable chain in C-order point_dims layout.

        Plans cover every request point once and share a chronological event
        count. dc_flux is the finite (loops,) absolute DC bias in Phi0 used to
        build the plans. families limits every evolution call to the same
        allowlist; None allows all families. Pass mist for driven cavity transfers,
        or omit it for the bare DC jump chain. Prefix evolution gives the first
        event's populations. At a projection only the diagonal survives, so
        applying the span transfer to populations is equivalent to applying
        the full density kick immediately before projection. Only controlled points with population
        at least floor for a given source state enter that state's solve. Zero
        floor includes even unpopulated states on controlled points. Invalid
        control inputs, numerical errors and cancellation propagate without a result.
        """
        states, size = len(self.basis.labels), prod(point_dims)
        events = len(plans[0].read_events)
        rates = self.source.model((0,)).rates_per_ns
        initial = np.empty((size, states))
        free_ns = [np.empty(size) for _ in range(events - 1)]
        departures = [np.empty((size, states, states)) for _ in range(events - 1)]
        continued: list[tuple[int, ...]] = [()] * size
        uncontinued: list[tuple[float, ...]] = [()] * size
        for template, plan in enumerate(plans):
            points = plan.batch.points
            reads = tuple(read.end_ns for read in plan.read_events)
            prefix = _read_span(plan.batch, reads[0])
            marginal = self._populations(self._advance(prefix, families))
            boundaries = [
                control_onsets(
                    plan,
                    event,
                    first_control_ns(plan.batch, start, stop, dc_flux=dc_flux),
                )
                for event, (start, stop) in enumerate(pairwise(reads))
            ]
            effects = None
            if mist is not None:
                effects = mist.read(template, 0, boundaries[0])
                incoming = mist.prefix(template) @ effects.before
                marginal = np.einsum("ps,pst->pt", marginal, incoming)
            initial[points] = marginal
            counts = np.empty((len(points), events - 1), dtype=np.int64)
            losses = np.empty((len(points), events - 1))
            for event, (start, stop) in enumerate(pairwise(reads)):
                controls = boundaries[event]
                free = controls - start if effects is None else effects.free_ns
                free_ns[event][points] = free
                at_control = np.einsum(
                    "ps,pst->pt", marginal, jump_transfer(rates, free)
                )
                if effects is not None:
                    at_control = np.einsum("ps,pst->pt", at_control, effects.bridge)
                controlled = (controls < stop)[:, None]
                adopted = controlled & (at_control >= self.floor)
                counts[:, event] = np.count_nonzero(adopted, axis=-1)
                losses[:, event] = np.where(controlled & ~adopted, at_control, 0).sum(
                    axis=-1
                )
                rows = self._departures(plan.batch, controls, stop, adopted, families)
                if effects is not None and mist is not None:
                    onset = (
                        boundaries[event + 1] if event + 1 < len(boundaries) else None
                    )
                    following = mist.read(template, event + 1, onset)
                    rows = rows @ effects.span @ following.before
                    departures[event][points] = effects.bridge @ rows
                    effects = following
                else:
                    departures[event][points] = rows
                marginal = np.einsum("ps,pst->pt", at_control, rows)
            for index, point in enumerate(points):
                continued[point] = tuple(int(value) for value in counts[index])
                uncontinued[point] = tuple(float(value) for value in losses[index])
        return ProjectionEvolution(
            ProjectionChain(
                initial.reshape((*point_dims, states)),
                rates,
                tuple(values.reshape(point_dims) for values in free_ns),
                tuple(
                    values.reshape((*point_dims, states, states))
                    for values in departures
                ),
            ),
            merge_path_diagnostics(self.paths),
            tuple(self._routing_facts),
            ProjectionDiagnostics(
                tuple(range(size)),
                tuple(continued),
                tuple(uncontinued),
                len(self.paths),
            ),
        )


def _read_span(
    batch: TimelineBatch,
    end: NDArray[np.float64],
    start: NDArray[np.float64] | None = None,
    densities: NDArray[np.complex128] | None = None,
) -> TimelineBatch:
    cuts = batch.segment_boundaries or ((),) * len(end)
    if start is not None:
        # A filtered ramp may leave DC inside an existing segment.
        cuts = tuple(
            tuple(sorted(set(times).union((float(onset),))))
            for times, onset in zip(cuts, start, strict=True)
        )
    return replace(
        batch,
        end_ns=end,
        segment_boundaries=tuple(
            tuple(t for t in times if t <= stop)
            for times, stop in zip(cuts, end, strict=True)
        ),
        start_ns=start,
        initial_densities=densities,
    )
