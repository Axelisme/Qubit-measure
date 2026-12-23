"""Default routing and read-only dispatch inspection for segment evolution."""

from __future__ import annotations

import time
import warnings
from collections.abc import Collection, Mapping, Sequence
from contextlib import closing, nullcontext
from dataclasses import replace
from threading import Event
from typing import TypedDict, Unpack

import numpy as np

from .boundary import CancellationQuery, Cancelled
from .evolution import (
    CaptureBuffer,
    DispatchCandidate,
    DispatchInspection,
    Engine,
    EvolutionResult,
    ModelSource,
    PathDiagnostics,
    RoutingFacts,
    RowKey,
    SampledRWAProbeMemo,
    TimelineBatch,
)
from .evolution._capture import CaptureRun, record_guard_counts
from .evolution._deferred_dispatch import TimelineSelector
from .evolution._dispatch import classify, populate_work_plan
from .evolution._dop853_dispatch import with_opencl
from .evolution._input_key import input_key
from .evolution._inspection import report
from .evolution._parallel import execution_pool, native_limit
from .evolution._planning import Geometry, plan, validate_route_rows
from .evolution._prefix import PrefixResolver
from .evolution._routing_facts import build_routing_facts, reuse_routing_facts
from .evolution._routing_policy import RoutingPolicy, Use
from .evolution._schedule import Schedule
from .evolution._validation import project_readout_densities
from .evolution.kernel import KernelContext
from .evolution.routing_history import RoutingHistory
from .evolution.telemetry import warn_stark_order
from .evolution.workplan import WorkPlan

__all__ = [
    "RoutingHistory",
    "RowKey",
    "Use",
    "evolve",
    "inspect_dispatch",
    "resolve_families",
    "reuse",
]


def resolve_families(families: Collection[str] | None) -> frozenset[str] | None:
    """Validate and return an immutable copy of the requested family allowlist.

    None means unrestricted. An empty collection permits no families.
    Raise ValueError for unknown family names. No Engine is needed.
    """
    return RoutingPolicy.resolve(families).families


class _RouteOptions(TypedDict, total=False):
    routes: Mapping[RowKey, Use] | None


class _EvolveOptions(_RouteOptions, total=False):
    cancel: CancellationQuery | None
    capture: CaptureBuffer | None
    probe_memo: SampledRWAProbeMemo | None


def _cancel_query(cancel: CancellationQuery | None) -> CancellationQuery:
    return Event() if cancel is None else cancel


def _check_ready(budget: float, cancel: CancellationQuery) -> None:
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("budget must be finite and positive")
    if cancel.is_set():
        raise Cancelled()


def _workers(engine: Engine, geometry: Geometry) -> int:
    return (
        engine.workers
        if len(geometry.points) > 1 and len(geometry.table.timeline)
        else 1
    )


def _checked_floquet_pins(routes: Mapping[int, Use]) -> frozenset[int]:
    return frozenset(
        row
        for row, use in routes.items()
        if use.family == "floquet" and use.check_guard
    )


def evolve(
    engine: Engine,
    source: ModelSource,
    batches: Sequence[TimelineBatch],
    *,
    families: Collection[str] | None = None,
    budget: float = 1e-3,
    telemetry: bool = False,
    **options: Unpack[_EvolveOptions],
) -> EvolutionResult:
    """Evolve all batches to readout, forwarding per-segment budget to kernels.

    engine: open Engine supplying execution resources.
    source: this round's model cache and initial DC density. batches: all
    template batches for the acquire. families: hard allowlist of production
    family names for this call, including prefixes and deferred rows. None
    allows all families. An empty collection permits no nonempty domain.
    Unknown names raise ValueError at entry.
    routes: sparse per-segment instructions keyed by RowKey within these batches.
    None or an empty mapping keeps default selection for every segment. Unknown
    rows, unsupported families or instructions outside the allowlist raise
    ValueError before preparing work. Unchecked routes still validate inputs
    and build playback data. An exhausted row executes the earliest offered
    family that only failed accuracy, or raises NoValidKernel if none can run.
    A successful evolve warns once for all checked accuracy failures. The
    guard counts cover logical segments even when telemetry is disabled.
    A successful evolve with points returns one routing record. Save it with
    any retained result and pass it to reuse() to validate current routing.
    Calls with no points return no routing records.
    budget: finite positive absolute population and low-four error allowance;
    otherwise raises ValueError. It also bounds the maximum absolute entry
    change when repairing a readout density. A closed engine raises RuntimeError.
    cancel: read-only is_set query, or None to disable. Raises Cancelled
    without partial results when set at a check, including between batches
    and after geometry before building the WorkPlan or recording routing usage.
    capture: caller-owned CaptureBuffer, or None. Records frozen batch inputs,
    actual routes and sampled RWA spot decisions/errors, not probe states.
    Success marks records complete; exceptions leave them incomplete. Concurrent
    use raises ValueError at entry. No file I/O; OpenCL builds may use the user cache.
    probe_memo: optional caller-owned SampledRWAProbeMemo for exact sampled
    multitone guard comparisons only. Lend it within one FTF preparation
    and close it after the calls drain. Hits still route, record and evolve
    the supplied timelines. None uses only evolve-local guard facts.
    telemetry enables per-family calling-thread CPU and routing accounting
    without I/O; False avoids CPU clock reads and returns empty routing.
    Unknown keyword options raise TypeError. Model ValueErrors propagate;
    a kernel numerical failure raises
    RuntimeError naming the point and segment. Results do not depend on chunking or
    worker width except for floating-point rounding. Classification may
    borrow this call's worker pool for eight or more shared prepare keys.
    Local guards run in timeline workers and hand their tables to apply.
    Guard decisions remain independent of worker width and execution order.
    A shifted segment with reversed adjacent energies keeps its input state
    order. Inversions remain in paths.stark_order_inversions and produce a
    UserWarning per affected pair on success unless the caller defers reporting.
    Post-apply accuracy exceedances stay in paths.exceeded_by_kernel and
    produce exactly one RuntimeWarning per call, without retry. Readout
    densities must meet the same invariants as continuation inputs. The
    engine projects invalid outputs after basis conversion, or raises
    RuntimeError naming the point if the repair fails or exceeds budget.
    """
    if unexpected := options.keys() - _EvolveOptions.__annotations__.keys():
        raise TypeError(f"unknown evolve keyword arguments: {sorted(unexpected)}")
    policy = RoutingPolicy.resolve(families, routes=options.get("routes"))
    if policy.routes:
        validate_route_rows(batches, tuple(key for key, _ in policy.routes))
    cancel = _cancel_query(options.get("cancel"))
    capture = options.get("capture")
    recording_scope = (
        nullcontext()
        if capture is None
        else capture.recording(source, batches, budget, policy.families)
    )
    with (
        recording_scope as captured,
        engine.execution_session() as execution,
        native_limit.acquire(),
    ):
        _check_ready(budget, cancel)
        if not batches or not any(len(batch.points) for batch in batches):
            size = source.initial_density.shape[0]
            paths = PathDiagnostics()
            record_guard_counts(captured, paths)
            return EvolutionResult(
                np.empty(0, dtype=np.int64),
                np.empty((0, size, size), dtype=np.complex128),
                paths,
            )
        frontend_started = time.thread_time() if telemetry else 0.0
        geometry, planned = plan(source, batches, cancel=cancel, routes=policy.routes)
        if cancel.is_set():
            raise Cancelled()
        content_key = input_key(source, batches, budget, geometry.table)
        inversions = geometry.stark_order_inversions
        capture_run = (
            None if captured is None else CaptureRun(geometry, batches, captured)
        )
        workers = _workers(engine, geometry)
        # Drain workers before releasing evolve-local ownership.
        with closing(
            WorkPlan(
                complete_table=geometry.table,
                content_key=content_key,
                prefilter_single_gate=policy.can_prefilter_single_gate(
                    execution.kernels
                ),
                unchecked_rows=frozenset(
                    row for row, use in geometry.routes.items() if not use.check_guard
                ),
            )
        ) as work_plan:
            work_plan.routing.enabled = telemetry
            populate_work_plan(
                geometry.table, planned, work_plan, budget, cancel=cancel
            )
            frontend_cpu_s = time.thread_time() - frontend_started if telemetry else 0.0
            context = KernelContext(
                planned,
                budget,
                work_plan,
                policy.families,
                workers=workers,
                capture=capture_run,
                probe_memo=options.get("probe_memo"),
                checked_floquet_pins=_checked_floquet_pins(geometry.routes),
            )
            facts = build_routing_facts(geometry.table, context, source, policy)
            kernels = execution.kernels
            context = with_opencl(context, execution.opencl)
            with execution_pool(workers) as pool:
                geometry = PrefixResolver(
                    geometry, kernels, context, cancel, capture=capture_run
                ).resolve(pool, execution.chunks)
                dispatch = classify(
                    geometry,
                    kernels,
                    context,
                    pool=pool,
                    trace=None if capture_run is None else capture_run.round(geometry),
                )
                schedule = Schedule(
                    geometry,
                    dispatch,
                    context,
                    cancel,
                    TimelineSelector(geometry, kernels, context, capture_run),
                )
                output, paths = schedule.run(
                    kernels,
                    pool,
                    execution.chunks,
                    workers=workers,
                    inventory_chunks=execution.inventory_chunks,
                )
        project_readout_densities(output, geometry.points, budget)
        if telemetry or inversions:
            paths = replace(
                paths, frontend_cpu_s=frontend_cpu_s, stark_order_inversions=inversions
            )
        result = EvolutionResult(geometry.points, output, paths, (facts,))
        if cancel.is_set():
            raise Cancelled()
        _warn_guard_failures(paths.guard_failed_by_family)
        paths.warn_exceeded(stacklevel=3)
        if inversions and not execution.defer_stark_order:
            warn_stark_order(inversions)
        record_guard_counts(captured, paths)
        return result


def _warn_guard_failures(counts: Mapping[str, int]) -> None:
    if counts:
        details = ", ".join(
            f"{name}: {count}" for name, count in sorted(counts.items())
        )
        warnings.warn(
            f"accuracy guard failed; using executable approximation ({details})",
            RuntimeWarning,
            stacklevel=3,
        )


def inspect_dispatch(
    engine: Engine,
    source: ModelSource,
    batches: Sequence[TimelineBatch],
    *,
    families: Collection[str] | None = None,
    budget: float = 1e-3,
    cancel: CancellationQuery | None = None,
) -> DispatchInspection:
    """Inspect the shared classifier without evolving the user's timeline.

    engine, source, batches, families, budget and cancel have the same meaning
    as evolve. Rows use
    batch/point/split-segment coordinates documented by RowKey. Only selected
    rows have a final family. Some timeline-local guards run before
    scheduling for shared preparation. Other rows remain deferred if a
    timeline worker must finish routing. Inspection starts no workers.
    Rows requiring a driven prefix density report needs_prefix_input
    instead of computing the prefix. Floquet rows awaiting the actual input
    report needs_state without a family. Guards may evolve their own probes:
    Floquet integrates its one-period propagator and sampled multitone RWA
    compares fixed probe endpoints. If OpenCL availability could change
    sampled RWA pricing, inspection uses DOP853's lazy device check,
    including its self-test and machine-level detection/program caches.
    It does not compile a workload point variant. CPU-only engines do not
    check a device. Numerical preparation and model errors propagate as
    in evolve. A closed Engine or invalid budget raises before planning;
    cancellation raises Cancelled without a result.
    Callers serialize operations sharing a source/history, as for evolve.
    Does not modify routing history: usage, content membership and
    generation stay unchanged. Pricing uses the same complete inventory as
    evolve, independently of earlier calls. Does not register or
    change routing-reuse facts. Guard preparations expire on return, not retained
    in Engine caches. Subsequent evolve routing and densities are unchanged.
    Source model caches and shift registrations may be populated.
    """
    policy = RoutingPolicy.resolve(families)
    cancel = _cancel_query(cancel)
    with engine.execution_session() as execution, native_limit.acquire():
        _check_ready(budget, cancel)
        if not batches or not any(len(batch.points) for batch in batches):
            return DispatchInspection(())
        geometry, planned = plan(source, batches, cancel=cancel)
        if cancel.is_set():
            raise Cancelled()
        trace: dict[int, dict[str, DispatchCandidate]] = {}
        with closing(
            WorkPlan(
                complete_table=geometry.table,
                content_key=input_key(source, batches, budget, geometry.table),
                history_mode="inspect",
                prefilter_single_gate=policy.can_prefilter_single_gate(
                    execution.kernels
                ),
            )
        ) as work_plan:
            populate_work_plan(
                geometry.table, planned, work_plan, budget, cancel=cancel
            )
            context = with_opencl(
                KernelContext(
                    planned,
                    budget,
                    work_plan,
                    policy.families,
                    workers=_workers(engine, geometry),
                ),
                execution.opencl,
            )
            dispatch = classify(geometry, execution.kernels, context, trace=trace)
            if cancel.is_set():
                raise Cancelled()
            return report(geometry, batches, dispatch, trace)


def reuse(
    source: ModelSource,
    facts: Sequence[RoutingFacts],
    *,
    families: Collection[str] | None = None,
    budget: float = 1e-3,
    cancel: CancellationQuery | None = None,
    **options: Unpack[_RouteOptions],
) -> bool:
    """Validate routing before reusing a caller-owned exact-content result.

    Pass the saved facts in evolve order, with the original source instance,
    budget and effective families. Supply the same routes by value, including
    each Use.check_guard; None and an empty mapping are equivalent. The caller
    must discard saved results on physical input or Engine changes.

    True means every record matches and its usage has been recorded.
    A different source, budget or policy, or cleared history returns False
    at the first mismatch. Earlier successful checks still count; identical
    content is not counted twice. Later usage cannot change a saved route.
    Serialize checks and evolves sharing a source or RoutingHistory.

    Empty facts, unknown families or a route specifying a family outside the
    allowlist raise ValueError. Unknown keyword options raise TypeError. A set
    cancel query raises Cancelled before the next record; None disables it.
    """
    if unexpected := options.keys() - _RouteOptions.__annotations__.keys():
        raise TypeError(f"unknown reuse keyword arguments: {sorted(unexpected)}")
    if not facts:
        raise ValueError("reuse requires routing facts")
    policy = RoutingPolicy.resolve(families, routes=options.get("routes"))
    for record in facts:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if not reuse_routing_facts(record, source, budget, policy):
            return False
    return True
