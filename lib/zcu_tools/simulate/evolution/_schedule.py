"""Evolve-local shared preparations and independent chunk-local apply waves."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from joblib import delayed
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import CancellationQuery, Cancelled

from ._dispatch_guard import prepare
from ._dispatch_plan import Dispatch
from ._dispatch_plan import diagnostics as dispatch_diagnostics
from ._dop853_dispatch import opencl_preferred
from ._gain_plan import admit_shared_builds
from ._parallel import Executor, timeline_layout
from ._planning import Geometry
from ._prepare_keys import bindable_input, group_keys
from .engine import PathDiagnostics
from .kernel import (
    ApplyContext,
    ApplyResult,
    Kernel,
    KernelContext,
    Prepared,
    RowPlan,
    SegmentTable,
)
from .state import transform_density

if TYPE_CHECKING:
    from ._deferred_dispatch import TimelineSelector
    from .kernels._dop853_opencl import OpenCLDOP853


@dataclass(frozen=True)
class _Entries:
    kernel: Kernel
    keys: NDArray[np.void]
    representative: NDArray[np.int64]
    rows: NDArray[np.int64]
    inverse: NDArray[np.int64]
    shared: NDArray[np.bool_]
    counts: NDArray[np.int64]


@dataclass(frozen=True)
class _Payload:
    """One evolve's immutable whole preparation and its kernel-ordered keys."""

    prepared: Prepared
    keys: tuple[bytes, ...]


@dataclass(frozen=True)
class _Binding:
    kernel: Kernel
    payload: _Payload
    rows: NDArray[np.int64]
    indices: NDArray[np.int64]
    plan: RowPlan | None = None
    chain: NDArray[np.int64] | None = None


@dataclass(frozen=True)
class _ChunkResult:
    points: NDArray[np.int64]
    states: NDArray[np.complex128]
    exceeded_by_kernel: Counter[str]
    reselected_by_family: Counter[str]


@dataclass(frozen=True)
class _OpenCLWave:
    chunk: _Chunk
    slots: NDArray[np.int64]


@dataclass(frozen=True)
class _ChunkProgress:
    completed: list[_ChunkResult]
    ready: list[_OpenCLWave]

    @classmethod
    def collect(cls, parts: Iterable[object]) -> _ChunkProgress:
        completed: list[_ChunkResult] = []
        ready: list[_OpenCLWave] = []
        for part in parts:
            # Joblib's result type also exposes its internal start signal.
            if not isinstance(part, _ChunkProgress):
                raise TypeError("executor returned an invalid chunk result")
            completed.extend(part.completed)
            ready.extend(part.ready)
        return cls(completed, ready)


def _deduplicate(
    table: SegmentTable,
    dispatch: Dispatch,
    kernels: Mapping[str, Kernel],
    context: KernelContext,
) -> list[_Entries]:
    entries: list[_Entries] = []
    for name in np.unique(dispatch.names[dispatch.names != ""]):
        kernel = kernels[str(name)]
        rows = np.flatnonzero(dispatch.names == name)
        groups = group_keys(kernel, table, rows, context)
        entries.append(
            _Entries(
                kernel,
                groups.keys,
                groups.representative,
                rows,
                groups.inverse,
                groups.shared,
                groups.counts,
            )
        )
    return entries


def _build(
    entry: _Entries,
    selection: NDArray[np.int64],
    table: SegmentTable,
    context: KernelContext,
    cancel: CancellationQuery,
) -> _Payload:
    if cancel.is_set():
        raise Cancelled()
    keys = entry.keys[selection]
    prepared = prepare(
        entry.kernel, keys, table, entry.representative[selection], context
    )
    return _Payload(prepared, tuple(key.tobytes() for key in keys))


def _bind(
    entry: _Entries,
    payload: _Payload,
    eligible: NDArray[np.bool_],
    dispatch: Dispatch,
) -> _Binding:
    positions = {key: i for i, key in enumerate(payload.keys)}
    chosen = np.flatnonzero(eligible)
    needed, inverse = np.unique(entry.inverse[chosen], return_inverse=True)
    lookup = np.array(
        [positions.get(entry.keys[index].tobytes(), -1) for index in needed],
        dtype=np.int64,
    )
    indices = lookup[inverse]
    present = indices >= 0
    return _Binding(
        entry.kernel,
        payload,
        entry.rows[chosen[present]],
        indices[present],
        dispatch.plans.get(entry.kernel.name),
        dispatch.chain,
    )


def _guard_bindings(entry: _Entries, dispatch: Dispatch) -> list[_Binding]:
    """Bind each selected key once, even across checked and unchecked offers."""
    keys = tuple(key.tobytes() for key in entry.keys)
    remaining = set(keys)
    bindings = []
    for preparation in dispatch.preparations.get(entry.kernel.name, ()):
        payload = _Payload(
            preparation.prepared, tuple(key.tobytes() for key in preparation.keys)
        )
        if remaining.isdisjoint(payload.keys):
            continue
        eligible = np.array([key in remaining for key in keys], dtype=bool)
        bindings.append(_bind(entry, payload, eligible[entry.inverse], dispatch))
        remaining.difference_update(payload.keys)
    return bindings


class Schedule:
    """One acquire's grouped prepare stage and independent timeline chunks."""

    def __init__(
        self,
        geometry: Geometry,
        dispatch: Dispatch,
        context: KernelContext,
        cancel: CancellationQuery,
        selector: TimelineSelector,
        initial_density: NDArray[np.complex128] | None = None,
    ):
        self.geometry, self.dispatch, self.cancel = geometry, dispatch, cancel
        self.selector = selector
        self.context = context
        self.source, self.budget = context.source, context.budget
        self.table = geometry.table
        self.batch_static_maps = False
        self.execution_device = "cpu"
        self.initial_density = (
            context.source.initial_density
            if initial_density is None
            else initial_density
        )

    def prepare_shared(
        self, entries: list[_Entries], pool: Executor, chunks: int
    ) -> list[_Binding]:
        """Bind accepted guard handoffs and build only missing repeated keys."""
        bindings: list[_Binding] = []
        jobs: list[tuple[_Entries, NDArray[np.int64]]] = []
        for entry in entries:
            remaining = {key.tobytes() for key in entry.keys[entry.shared]}
            guarded = _guard_bindings(entry, self.dispatch)
            bindings.extend(guarded)
            for binding in guarded:
                remaining.difference_update(binding.payload.keys)
            missing = np.array(
                [i for i, key in enumerate(entry.keys) if key.tobytes() in remaining],
                dtype=np.int64,
            )
            if len(missing):
                jobs.extend(
                    (entry, selected)
                    for selected in np.array_split(missing, min(chunks, len(missing)))
                )
        if self.context.work_plan.gain_groups:
            self._admit_gain_builds(entries, jobs)
        built = pool(
            delayed(_build)(entry, selected, self.table, self.context, self.cancel)
            for entry, selected in jobs
        )
        for (entry, _), payload in zip(jobs, built, strict=True):
            if payload is None:
                raise RuntimeError("prepare job returned no payload")
            bindings.append(
                _bind(entry, payload, entry.shared[entry.inverse], self.dispatch)
            )
        return self.bind_inputs(bindings)

    def _admit_gain_builds(
        self,
        entries: list[_Entries],
        jobs: list[tuple[_Entries, NDArray[np.int64]]],
    ) -> None:
        """Admit caller-built gain rows; local and deferred rows keep groups open."""
        pending_gain_rows = [
            entry.representative[selected]
            for entry, selected in jobs
            if entry.kernel.name == "floquet_period"
        ]
        open_gain_rows = [
            entry.rows[~entry.shared[entry.inverse]]
            for entry in entries
            if entry.kernel.name == "floquet_period"
        ]
        if self.dispatch.deferred is not None:
            open_gain_rows.append(np.flatnonzero(self.dispatch.deferred))
        admit_shared_builds(
            self.context,
            self.table,
            np.concatenate(pending_gain_rows)
            if pending_gain_rows
            else np.empty(0, dtype=np.int64),
            np.concatenate(open_gain_rows)
            if open_gain_rows
            else np.empty(0, dtype=np.int64),
        )

    def bind_inputs(self, bindings: list[_Binding]) -> list[_Binding]:
        """Add evolve-local input bindings after model-only preparation.

        Only repeated keys receive the hook. Shared and timeline-local payloads
        reach this hook separately, after their respective model-only prepare.
        All eligible rows for a key/port reach one call before chunk partitioning.
        Opaque returned data is
        referenced by the returned list alone, never retained beyond this evolve.
        """
        if self.geometry.initial_densities is not None:
            return bindings
        bound: list[_Binding] = []
        zero = tuple(0 for _ in range(self.table.level.shape[1]))
        dc = self.source.model(zero)
        prefixes = self.table.prefix_inputs
        for binding in bindings:
            for key, rows, group in self.input_groups(binding, prefixes):
                level = tuple(int(v) for v in self.table.level[rows[0]])
                initial = (
                    self.source.initial_density if group is None else prefixes[group]
                )
                if level != zero:
                    model = self.source.model(level)
                    initial = transform_density(
                        initial, dc.eigenvectors, model.eigenvectors
                    )
                initial.setflags(write=False)
                with self.context.work_plan.routing.measure(
                    binding.kernel.name, "prepare"
                ):
                    payload = binding.kernel.bind_input(
                        binding.payload.prepared,
                        key,
                        self.table,
                        rows,
                        initial,
                        self.context,
                    )
                if payload is not None:
                    bound.append(
                        _Binding(
                            binding.kernel,
                            _Payload(payload, ()),
                            rows,
                            np.zeros(len(rows), dtype=np.int64),
                            binding.plan,
                            binding.chain,
                        )
                    )
        # Later bindings override model-only ones for eligible rows in _Chunk.
        return [*bindings, *bound]

    def input_groups(
        self, binding: _Binding, prefixes: Mapping[int, NDArray[np.complex128]]
    ):
        """Yield repeated-key/port/input groups; None denotes the source at start zero."""
        uses = np.bincount(binding.indices)
        selected: dict[tuple[int, int, int | None], list[int]] = {}
        for row, key in zip(binding.rows, binding.indices, strict=True):
            if uses[key] < 2:
                # Guard-built singletons keep their per-batch payload.
                continue
            shared = bindable_input(self.table, int(row), prefixes)
            if shared is not None:
                selected.setdefault((int(key), *shared), []).append(int(row))
        for (key, _, group), rows in selected.items():
            yield key, np.array(rows, dtype=np.int64), group

    def run(
        self,
        kernels: Mapping[str, Kernel],
        pool: Executor,
        chunks: int,
        *,
        workers: int = 1,
        inventory_chunks: bool = False,
    ) -> tuple[NDArray[np.complex128], PathDiagnostics]:
        """Return writable point-ordered densities and pre-repair diagnostics.

        chunks fixes prepare partitioning. inventory_chunks opts into complete-
        inventory timeline batching; False keeps fixed chunks for both.
        workers is the available CPU width for timeline batching and pricing.
        """
        self.kernels = kernels
        self.workers = workers
        entries = _deduplicate(self.table, self.dispatch, kernels, self.context)
        timeline_chunks, self.batch_static_maps = (
            timeline_layout(self.dispatch, len(self.geometry.points), workers, chunks)
            if inventory_chunks
            else (chunks, False)
        )
        shared = self.prepare_shared(entries, pool, chunks)
        count = len(self.geometry.points)
        cost = np.bincount(
            self.table.timeline, weights=self.dispatch.costs, minlength=count
        )
        ordered = np.argsort(-cost, kind="stable")
        width = min(timeline_chunks, count)
        work = [ordered[i::width] for i in range(width)]
        results = self._finish_waves(
            pool,
            _ChunkProgress.collect(
                pool(delayed(self.chunk)(points, entries, shared) for points in work)
            ),
        )
        output = np.empty(
            (count, *self.source.initial_density.shape), dtype=np.complex128
        )
        exceeded: Counter[str] = Counter()
        reselected: Counter[str] = Counter()
        for result in results:
            output[result.points] = result.states
            exceeded.update(result.exceeded_by_kernel)
            reselected.update(result.reselected_by_family)
        return output, self.diagnostics(output, exceeded, reselected)

    def _finish_waves(
        self, pool: Executor, progress: _ChunkProgress
    ) -> list[_ChunkResult]:
        results = progress.completed
        while progress.ready:
            waves = progress.ready
            rows = np.concatenate([wave.chunk.cursor[wave.slots] for wave in waves])
            order = np.argsort(rows)
            runner = self._opencl_runner(rows[order])
            if runner is None:
                jobs = (
                    delayed(wave.chunk.run_rejected_wave)(wave.slots) for wave in waves
                )
            else:
                self._apply_opencl(waves, rows[order], order, runner)
                self.execution_device = runner.execution_device
                jobs = (delayed(wave.chunk.run)() for wave in waves)
            progress = _ChunkProgress.collect(pool(jobs))
            results.extend(progress.completed)
        return results

    def _opencl_runner(self, rows: NDArray[np.int64]) -> OpenCLDOP853 | None:
        backend = self.context.opencl
        if backend is None:
            raise RuntimeError(
                "OpenCL candidates reached the scheduler without a backend"
            )
        if self.cancel.is_set():
            raise Cancelled()
        dimension = self.initial_density.shape[0]
        if not backend.forced and not opencl_preferred(
            self.table,
            rows,
            dimension,
            self.workers,
            budget=self.budget,
            dp54=self.context.opencl_dp54,
        ):
            return None
        return backend.prepare(dimension, dp54=self.context.opencl_dp54)

    def _apply_opencl(
        self,
        waves: Sequence[_OpenCLWave],
        rows: NDArray[np.int64],
        order: NDArray[np.int64],
        runner: OpenCLDOP853,
    ) -> None:
        # Stable global row order makes GPU batching independent of worker
        # partitioning, even when a port pair spans more than one buffer batch.
        if self.cancel.is_set():
            raise Cancelled()
        states = np.concatenate(
            [wave.chunk.opencl_inputs(wave.slots) for wave in waves]
        )[order]
        kernel = self.kernels["dop853"]
        keys, first, indices = np.unique(
            kernel.prepare_keys(self.table, rows, self.context),
            return_index=True,
            return_inverse=True,
        )
        payload = prepare(kernel, keys, self.table, rows[first], self.context)
        try:
            with self.context.work_plan.routing.measure(kernel.name, "apply"):
                kernel.apply(
                    payload,
                    indices,
                    self.table,
                    rows,
                    states,
                    ApplyContext(
                        self.budget,
                        work_plan=self.context.work_plan,
                        opencl=(runner, self.context.opencl_dp54),
                    ),
                )
        except RuntimeError as error:
            point = self.geometry.points[self.table.timeline[rows[0]]]
            raise RuntimeError(f"point {point} segment {rows[0]}: {error}") from error
        wave_order = np.empty_like(states)
        wave_order[order] = states
        offset = 0
        for wave in waves:
            end = offset + len(wave.slots)
            wave.chunk.states[wave.slots] = wave_order[offset:end]
            wave.chunk.cursor[wave.slots] += 1
            offset = end

    def diagnostics(
        self,
        output: NDArray[np.complex128],
        exceeded: Counter[str],
        reselected: Counter[str],
    ) -> PathDiagnostics:
        """Count suffix work plus actual prefix paths once per adopting timeline."""
        self.context.work_plan.routing.planned(
            self.table, self.dispatch.names, self.dispatch.costs
        )
        paths = dispatch_diagnostics(self.table, self.dispatch.names)
        segments = Counter(paths.segments_by_kernel)
        durations = Counter(paths.duration_ns_by_kernel)
        guard_failed: Counter[str] = Counter()
        guard_unchecked: Counter[str] = Counter()
        if self.dispatch.guard_failed is not None:
            guard_failed.update(
                self.dispatch.names[self.dispatch.guard_failed].tolist()
            )
        if self.dispatch.guard_unchecked is not None:
            guard_unchecked.update(
                self.dispatch.names[self.dispatch.guard_unchecked].tolist()
            )
        points = {
            name: set(self.table.timeline[self.dispatch.names == name].tolist())
            for name in paths.points_by_class
        }
        groups = self.table.prefix_group
        if groups is not None:
            for point, row in enumerate(self.geometry.resume_rows):
                if row < 0:
                    continue
                group = groups[row]
                if group is None:
                    raise RuntimeError("adopted prefix has no group")
                prefix = self.geometry.prefix_paths[group]
                segments.update(prefix.segments_by_kernel)
                durations.update(prefix.duration_ns_by_kernel)
                exceeded.update(prefix.exceeded_by_kernel)
                guard_failed.update(prefix.guard_failed_by_family)
                guard_unchecked.update(prefix.guard_unchecked_by_family)
                reselected.update(prefix.reselected_by_family)
                for name in prefix.points_by_class:
                    points.setdefault(name, set()).add(point)
        routing = self.context.work_plan.routing.snapshot(segments, durations)
        backend = self.context.opencl
        failure = (
            None
            if backend is None
            else backend.failure(
                self.initial_density.shape[0], dp54=self.context.opencl_dp54
            )
        )
        if failure is not None and "dop853" in routing:
            routing["dop853"] = replace(
                routing["dop853"], opencl_detection_error=failure
            )
        return PathDiagnostics(
            segments,
            {name: len(timelines) for name, timelines in points.items()},
            exceeded,
            float(np.max(np.abs(np.trace(output, axis1=1, axis2=2) - 1))),
            routing=routing,
            duration_ns_by_kernel=durations,
            execution_device=self.execution_device,
            guard_failed_by_family=guard_failed,
            guard_unchecked_by_family=guard_unchecked,
            reselected_by_family=reselected,
            point_members={
                name: tuple(sorted(int(self.geometry.points[i]) for i in timelines))
                for name, timelines in points.items()
            },
        )

    def prepare_selected(
        self, rows: NDArray[np.int64], dispatch: Dispatch
    ) -> list[_Binding]:
        """Bind the worker's selected rows and publish their final diagnostics."""
        bindings: list[_Binding] = []
        for entry in _deduplicate(self.table, dispatch, self.kernels, self.context):
            guarded = _guard_bindings(entry, dispatch)
            bindings.extend(guarded)
            covered = {int(row) for binding in guarded for row in binding.rows}
            missing = np.array([int(row) not in covered for row in entry.rows])
            unique = np.unique(entry.inverse[missing])
            if len(unique):
                payload = _build(entry, unique, self.table, self.context, self.cancel)
                bindings.append(_bind(entry, payload, missing, dispatch))
        # Workers write disjoint row slices; only the caller reads all names
        # after the pool joins. Entries and bindings never read this array.
        self.dispatch.names[rows] = dispatch.names[rows]
        self.dispatch.costs[rows] = dispatch.costs[rows]
        if self.dispatch.guard_failed is not None and dispatch.guard_failed is not None:
            self.dispatch.guard_failed[rows] = dispatch.guard_failed[rows]
        if (
            self.dispatch.guard_unchecked is not None
            and dispatch.guard_unchecked is not None
        ):
            self.dispatch.guard_unchecked[rows] = dispatch.guard_unchecked[rows]
        return bindings

    def chunk(
        self,
        points: NDArray[np.int64],
        entries: Sequence[_Entries],
        shared: Sequence[_Binding],
    ) -> _ChunkProgress:
        """Run CPU waves until each local timeline finishes or offers OpenCL work."""
        if self.cancel.is_set():
            raise Cancelled()
        selected = np.isin(self.table.timeline, points)
        # Builders and repeated local keys own whole timelines. Single-use
        # local keys prepare at their apply wave without breaking shared batches.
        deferred = (
            np.zeros(len(selected), dtype=bool)
            if self.dispatch.deferred is None
            else self.dispatch.deferred & selected
        )
        owned = deferred.copy()
        for entry in entries:
            if (
                self.batch_static_maps
                and entry.kernel.name == "t4"
                and not entry.kernel.guard_builds
            ):
                continue
            owned[entry.rows] |= (
                selected[entry.rows]
                & ~entry.shared[entry.inverse]
                & (entry.counts[entry.inverse] > 1)
            )
        local_points = np.isin(points, self.table.timeline[owned])
        if len(points) > 1 and local_points.any():
            # Stream only timelines that own retained local payloads. One such
            # timeline must not split every other point's shared apply waves.
            work = [point[None] for point in points[local_points]]
            if not local_points.all():
                work.append(points[~local_points])
            return _ChunkProgress.collect(
                self.chunk(part, entries, shared) for part in work
            )
        local_dispatch = self.dispatch
        local_bindings: list[_Binding] = []
        if np.any(deferred):
            deferred_rows = np.flatnonzero(deferred)
            local_dispatch = self.selector.select(
                self.dispatch.selection(deferred_rows)
            )
            local_bindings = self.prepare_selected(deferred_rows, local_dispatch)
        # A local guard can change the frame of an already accepted neighbor.
        # Borrow its payload but use this worker's complete timeline decisions.
        shared = [
            replace(
                binding,
                plan=local_dispatch.plans.get(binding.kernel.name),
                chain=local_dispatch.chain,
            )
            for binding in shared
        ]
        covered = np.zeros(len(selected), dtype=bool)
        for binding in (*shared, *local_bindings):
            covered[binding.rows] = True
        for entry in entries:
            local = (
                selected[entry.rows]
                & ~entry.shared[entry.inverse]
                & ~covered[entry.rows]
                & (entry.counts[entry.inverse] > 1)
            )
            unique = np.unique(entry.inverse[local])
            if len(unique):
                payload = _build(entry, unique, self.table, self.context, self.cancel)
                local_bindings.append(_bind(entry, payload, local, local_dispatch))
        bindings = [*shared, *self.bind_inputs(local_bindings)]
        return _Chunk(self, points, selected, bindings, entries, local_dispatch).run()


class _Chunk:
    def __init__(
        self,
        schedule: Schedule,
        points: NDArray[np.int64],
        selected: NDArray[np.bool_],
        bindings: Sequence[_Binding],
        entries: Sequence[_Entries],
        dispatch: Dispatch,
    ):
        self.schedule, self.points = schedule, points
        self.dispatch = dispatch
        self.table = schedule.table
        self.bindings = list(bindings)
        self.entries = entries
        self.exceeded: Counter[str] = Counter()
        self.reselected: Counter[str] = Counter()
        rows = len(self.table.timeline)
        self.binding = np.full(rows, -1, dtype=np.int64)
        self.key = np.zeros(rows, dtype=np.int64)
        self.local_entry = np.full(rows, -1, dtype=np.int64)
        self.local_key = np.zeros(rows, dtype=np.int64)
        for index, entry in enumerate(entries):
            local = selected[entry.rows] & ~entry.shared[entry.inverse]
            self.local_entry[entry.rows[local]] = index
            self.local_key[entry.rows[local]] = entry.inverse[local]
        for index, binding in enumerate(bindings):
            mask = selected[binding.rows]
            self.binding[binding.rows[mask]] = index
            self.key[binding.rows[mask]] = binding.indices[mask]
        self.cursor = np.searchsorted(self.table.timeline, points, side="left")
        self.end = np.searchsorted(self.table.timeline, points, side="right")
        initial = schedule.geometry.initial_densities
        self.states = (
            np.repeat(schedule.initial_density[None], len(points), axis=0)
            if initial is None
            else initial[points].copy()
        )
        zero = tuple(0 for _ in range(self.table.level.shape[1]))
        self.dc = schedule.source.model(zero)
        self.level = np.zeros((len(points), len(zero)), dtype=np.int64)
        self.continuous_basis: dict[int, NDArray[np.complex128]] = {}
        # Prefix inputs are DC-coordinate outputs of the one representative
        # solve. Adopt the latest one, so binding, apply and free baselines all
        # see exactly the same numerical input despite reuse-dependent dispatch.
        groups, inputs = self.table.prefix_group, self.table.prefix_inputs
        if groups is not None:
            for slot, row in enumerate(schedule.geometry.resume_rows[points]):
                if row >= 0:
                    group = groups[row]
                    if group is None:
                        raise RuntimeError("adopted prefix has no group")
                    self.states[slot] = inputs[group]
                    self.cursor[slot] = row

    def _basis(self, slots: NDArray[np.int64], target: NDArray[np.int64]) -> None:
        """Convert only at apply-call boundaries, never within a DOP853 chain."""
        for index, slot in enumerate(slots):
            previous = self.continuous_basis.pop(int(slot), None)
            if previous is not None:
                model = self.schedule.source.model(tuple(int(v) for v in target[index]))
                self.states[slot] = transform_density(
                    self.states[slot], previous, model.eigenvectors
                )
                self.level[slot] = target[index]
        changed = np.any(self.level[slots] != target, axis=1)
        if not changed.any():
            return
        transitions = np.concatenate([self.level[slots], target], axis=1)
        for transition in np.unique(transitions[changed], axis=0):
            mask = np.all(transitions == transition, axis=1)
            width = target.shape[1]
            old = self.schedule.source.model(tuple(int(v) for v in transition[:width]))
            new = self.schedule.source.model(tuple(int(v) for v in transition[width:]))
            chosen = slots[mask]
            self.states[chosen] = transform_density(
                self.states[chosen], old.eigenvectors, new.eigenvectors
            )
        self.level[slots] = target

    def _continuous_boundary(
        self, slots: NDArray[np.int64], rows: NDArray[np.int64], *, end: bool
    ) -> None:
        """Transport into a continuous start basis, or record its output basis."""
        from .kernels.adiabatic_map import row_basis

        source = self.schedule.source
        for slot, row in zip(slots, rows, strict=True):
            target = row_basis(self.table, int(row), source, end=end)
            if not end:
                previous = self.continuous_basis.get(int(slot))
                if previous is None:
                    level = tuple(int(v) for v in self.level[slot])
                    previous = source.model(level).eigenvectors
                self.states[slot] = transform_density(
                    self.states[slot], previous, target
                )
            self.continuous_basis[int(slot)] = target

    def _apply(
        self, index: int, slots: NDArray[np.int64], *, play_after_refusal: bool = False
    ) -> NDArray[np.int64] | None:
        """Advance bound slots, returning refused slots without moving their cursors."""
        binding = self.bindings[index]
        first = self.cursor[slots]
        continuous = binding.kernel.name == "adiabatic_map"
        if continuous:
            self._continuous_boundary(slots, first, end=False)
        else:
            self._basis(slots, self.table.level[first])
        lengths = np.ones(len(slots), dtype=np.int64)
        rows, state_slots = first, slots
        last = np.arange(len(slots))
        chain = binding.chain
        chainable = chain is not None and np.any(chain[first] >= 0)
        if chainable:
            # Extend each chain until the binding, timeline or continuity changes.
            while True:
                next_row = first + lengths
                safe = np.minimum(next_row, len(self.binding) - 1)
                extend = (next_row < self.end[slots]) & (self.binding[safe] == index)
                if chain is not None:
                    extend &= (chain[first] >= 0) & (chain[safe] == chain[first])
                if not extend.any():
                    break
                lengths += extend
            offsets = np.r_[0, np.cumsum(lengths)]
            repeated = np.repeat(np.arange(len(slots)), lengths)
            rows = (
                first[repeated]
                + np.arange(offsets[-1])
                - np.repeat(offsets[:-1], lengths)
            )
            state_slots = slots[repeated]
            last = offsets[1:] - 1
        # Integer-array indexing already owns a copy. Ordinary kernels need
        # neither chain expansion nor a second density copy.
        states = self.states[state_slots]
        outcome = self._call_kernel(
            binding, rows, states, play_after_refusal=play_after_refusal
        )
        refused = None
        exceeded = outcome.exceeded if isinstance(outcome, ApplyResult) else outcome
        if isinstance(outcome, ApplyResult):
            if chainable or continuous:
                raise RuntimeError("only independent rows can refuse at apply")
            lengths[outcome.rejected] = 0
            refused = slots[outcome.rejected]
        count = int(np.count_nonzero(exceeded))
        if count:
            self.exceeded[binding.kernel.name] += count
        self.states[slots] = states[last] if chainable else states
        self.level[slots] = self.table.level[rows[last] if chainable else rows]
        if continuous:
            self._continuous_boundary(slots, first, end=True)
        self.cursor[slots] += lengths
        return refused

    def _call_kernel(
        self,
        binding: _Binding,
        rows: NDArray[np.int64],
        states: NDArray[np.complex128],
        *,
        play_after_refusal: bool,
    ) -> NDArray[np.bool_] | ApplyResult:
        """Run playback and add point/segment coordinates to numerical failures."""
        schedule = self.schedule
        try:
            with schedule.context.work_plan.routing.measure(
                binding.kernel.name, "apply"
            ):
                outcome = binding.kernel.apply(
                    binding.payload.prepared,
                    self.key[rows],
                    self.table,
                    rows,
                    states,
                    ApplyContext(
                        schedule.budget,
                        binding.plan,
                        schedule.context.work_plan,
                        play_after_refusal=play_after_refusal,
                    ),
                )
        except RuntimeError as error:
            point = schedule.geometry.points[self.table.timeline[rows[0]]]
            raise RuntimeError(f"point {point} segment {rows[0]}: {error}") from error
        capture = schedule.selector.capture
        if capture is not None and binding.kernel.name in (
            "single_tone_gate",
            "multitone_gate",
        ):
            capture.gate_plays(
                binding.kernel.name, rows, binding.payload.keys, self.key[rows]
            )
        finite = np.isfinite(states).all(axis=(1, 2))
        if not finite.all():
            bad = rows[np.flatnonzero(~finite)[0]]
            point = schedule.geometry.points[self.table.timeline[bad]]
            raise RuntimeError(f"nonfinite density at point {point} segment {bad}")
        return outcome

    def _apply_local(self, slot: int) -> NDArray[np.int64] | None:
        """Build/apply/release one local wave, preserving direct-solver chains."""
        row = self.cursor[slot]
        index = int(self.local_entry[row])
        if index < 0:
            raise RuntimeError(f"missing preparation for segment {row}")
        entry = self.entries[index]
        rows = np.array([row], dtype=np.int64)
        chain = self.dispatch.chain
        chainable = chain[row] >= 0
        if chainable:
            candidates = np.arange(row, self.end[slot], dtype=np.int64)
            contiguous = (self.local_entry[candidates] == index) & (
                self.binding[candidates] < 0
            )
            contiguous &= chain[candidates] == chain[row]
            stop = np.flatnonzero(~contiguous)
            rows = candidates[: int(stop[0]) if len(stop) else len(candidates)]
        unique = np.unique(self.local_key[rows]) if chainable else self.local_key[rows]
        payload = _build(
            entry,
            unique,
            self.table,
            self.schedule.context,
            self.schedule.cancel,
        )
        indices = (
            np.searchsorted(unique, self.local_key[rows])
            if chainable
            else np.zeros(1, dtype=np.int64)
        )
        binding = _Binding(
            entry.kernel,
            payload,
            rows,
            indices,
            self.dispatch.plans.get(entry.kernel.name),
            chain,
        )
        return self._apply_transient(binding, slot)

    def _apply_transient(
        self, binding: _Binding, slot: int, *, play_after_refusal: bool = False
    ) -> NDArray[np.int64] | None:
        """Lend one local binding only for the current apply call."""
        transient = len(self.bindings)
        self.bindings.append(binding)
        self.binding[binding.rows], self.key[binding.rows] = transient, binding.indices
        try:
            return self._apply(
                transient,
                np.array([slot], dtype=np.int64),
                play_after_refusal=play_after_refusal,
            )
        finally:
            self.binding[binding.rows] = -1
            self.bindings.pop()

    def _reselect(self, slot: int) -> None:
        schedule = self.schedule
        if schedule.cancel.is_set():
            raise Cancelled()
        row = int(self.cursor[slot])
        origin = (  # ADR-0078: reselect from the original candidate tail.
            self.dispatch if row in self.dispatch.state_offers else schedule.dispatch
        )
        rows = np.array([row], dtype=np.int64)
        family = str(origin.names[row])
        dispatch = schedule.selector.after_refusal(origin, rows, self.states[slot])
        (binding,) = schedule.prepare_selected(rows, dispatch)
        changed = binding.kernel.name != family
        if changed:
            self.reselected[family] += 1
        refused = self._apply_transient(binding, slot, play_after_refusal=not changed)
        if refused is not None:
            raise RuntimeError(f"reselected kernel refused segment {row}")

    def opencl_inputs(self, slots: NDArray[np.int64]) -> NDArray[np.complex128]:
        """Convert ready rows to their model bases and return their GPU inputs."""
        self._basis(slots, self.table.level[self.cursor[slots]])
        return self.states[slots]

    def run_rejected_wave(self, slots: NDArray[np.int64]) -> _ChunkProgress:
        """Advance a rejected OpenCL wave on CPU, then resume normal routing."""
        if self.schedule.cancel.is_set():
            raise Cancelled()
        self._apply_slots(slots)
        return self.run()

    def run(self) -> _ChunkProgress:
        """Advance undecided CPU rows until done or ready to offer OpenCL work."""
        if self.schedule.cancel.is_set():
            raise Cancelled()
        gpu = self.dispatch.opencl_rows
        backend = self.schedule.context.opencl
        while np.any(self.cursor < self.end):
            pending = np.flatnonzero(self.cursor < self.end)
            if gpu is not None and backend is not None:
                waiting = gpu[self.cursor[pending]]
                if (
                    waiting.any()
                    and backend.candidate(
                        self.states.shape[1], dp54=self.schedule.context.opencl_dp54
                    )
                    is not None
                ):
                    if waiting.all():
                        return _ChunkProgress([], [_OpenCLWave(self, pending)])
                    pending = pending[~waiting]
            self._apply_slots(pending)
        self._basis(np.arange(len(self.points)), np.zeros_like(self.level))
        return _ChunkProgress(
            [_ChunkResult(self.points, self.states, self.exceeded, self.reselected)], []
        )

    def _apply_slots(self, pending: NDArray[np.int64]) -> None:
        binding_ids = self.binding[self.cursor[pending]]
        capturing = self.schedule.selector.capture is not None and bool(
            self.dispatch.state_offers or self.schedule.dispatch.state_offers
        )
        for index in np.unique(binding_ids):
            slots = pending[binding_ids == index]
            groups = (slot[None] for slot in slots) if index < 0 else (slots,)
            for group in groups:
                first = self.cursor[group] if capturing else None
                refused = (
                    self._apply_local(int(group[0]))
                    if index < 0
                    else self._apply(int(index), group)
                )
                if first is not None:
                    self._record_state_accepts(first, group)
                if refused is not None:
                    for slot in refused:
                        self._reselect(int(slot))

    def _record_state_accepts(
        self, rows: NDArray[np.int64], slots: NDArray[np.int64]
    ) -> None:
        schedule = self.schedule
        accepted = rows[self.cursor[slots] > rows]
        schedule.selector.record_state_accepts(accepted, self.dispatch)
        if self.dispatch is not schedule.dispatch:
            schedule.selector.record_state_accepts(accepted, schedule.dispatch)
