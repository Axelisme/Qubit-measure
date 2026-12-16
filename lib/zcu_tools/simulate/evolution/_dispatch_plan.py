"""Immutable handoffs between the classifier, timeline workers and scheduler."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .engine import PathDiagnostics
from .kernel import GuardPreparation, RowPlan, SegmentTable

if TYPE_CHECKING:
    from ._two_tone_dispatch import TwoTonePrices


@dataclass(frozen=True)
class ShapedPlan:
    """One Schedule's shaped costs, fixed after the caller's gate offer.

    rows: ordinary shaped rows in this table, in ascending order.
    order: (len(rows), 3) ordered shaped_sambe/period_table/dop853 names,
        fixed before trying either spectral or table guards.
    Workers borrow these arrays and never recalculate reuse from their subset.
    """

    rows: NDArray[np.int64]
    order: NDArray[np.str_]


@dataclass(frozen=True)
class AccuracyFallback:
    """First offered executable family that did not pass a row's accuracy check."""

    family: str
    preparations: tuple[GuardPreparation, ...]
    plan: RowPlan | None


@dataclass(frozen=True)
class Selection:
    """Resolve deferred global rows inside their single timeline worker.

    rows: global rows owned by this worker's timeline.
    shaped: acquire-wide cost plan, or None if no selected row is shaped.
    two_tone_prices: acquire-wide initial and conditional two-tone quotes, or None.
    names: caller-accepted family context for timeline-local frame planning.
    plans: caller-accepted decisions to retain in the timeline-local plan.
    fallbacks and preconditions retain the caller's earlier offers for these rows.
    A selection disables further worker deferral and retains selected guard products.
    remaining and live_input are set only for one row rejected at apply. They
    carry the original order after that family and its actual model-basis input.
    """

    rows: NDArray[np.int64]
    shaped: ShapedPlan | None
    rejected: Mapping[str, NDArray[np.bool_]]
    two_tone_prices: TwoTonePrices | None = None
    names: NDArray[np.str_] | None = None
    plans: Mapping[str, RowPlan] = field(default_factory=dict)
    fallbacks: Mapping[int, AccuracyFallback] = field(default_factory=dict)
    preconditions: Mapping[int, Mapping[str, str]] = field(default_factory=dict)
    remaining: tuple[str, ...] | None = None
    live_input: NDArray[np.complex128] | None = None


@dataclass(frozen=True)
class Dispatch:
    """Call-local interval execution plan, consumed by Schedule.

    Within the classified scope, every pending interval is covered exactly once:
    all Geometry.pending rows for an acquire, or Selection.rows for one worker.
    Each has a nonempty family in names, or a True deferred bit with the contingent
    Selection(rows, shaped, rejected) resolved by its timeline worker. Already
    adopted prefix intervals are excluded. Schedule owns ordering and coverage;
    callers must not reclassify accepted rows or reconstruct guard products.
    This plan belongs to the same geometry, registry, source and budget for one
    evolve, not to shadow assignment or portable replay.

    names: family per global row; empty deferred slices are filled by their worker.
    diagnostics: counts for decisions resolved so far, refreshed after workers join.
    costs: nonnegative scheduling estimates, including provisional deferred costs.
    preparations: selected caller guard products, grouped by family.
    deferred: worker-owned row mask, or None when no rows need worker classification.
    shaped: fixed acquire-wide cost plan, or None when no shaped work exists.
    rejected: caller guard decisions to skip in worker-local fallback chains.
    two_tone_prices: global-row initial prices and conditional state-bound charges;
        None when no constant two-tone candidates exist.
    plans: immutable family-owned global-row decisions passed unchanged to apply;
        plans live only for this evolve.
    chain: global-row chain IDs; -1 for independent rows. A timeline worker
        replaces provisional decisions locally after its deferred guards finish.
    opencl_rows: read-only global-row mask offering ready DOP853 endpoints to
        OpenCL, or None when no such routes are offered.
    fallbacks and preconditions: earlier caller offers for deferred rows only.
    guard_failed and guard_unchecked: execution flags by global row. Workers
        update only their own row slices, just as for names and costs.
    """

    names: NDArray[np.str_]
    diagnostics: PathDiagnostics
    costs: NDArray[np.float64]
    preparations: Mapping[str, tuple[GuardPreparation, ...]] = field(
        default_factory=dict
    )
    deferred: NDArray[np.bool_] | None = None
    shaped: ShapedPlan | None = None
    rejected: Mapping[str, NDArray[np.bool_]] = field(default_factory=dict)
    two_tone_prices: TwoTonePrices | None = None
    plans: Mapping[str, RowPlan] = field(default_factory=dict)
    chain: NDArray[np.int64] = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    opencl_rows: NDArray[np.bool_] | None = None
    fallbacks: Mapping[int, AccuracyFallback] = field(default_factory=dict)
    preconditions: Mapping[int, Mapping[str, str]] = field(default_factory=dict)
    guard_failed: NDArray[np.bool_] | None = None
    guard_unchecked: NDArray[np.bool_] | None = None
    state_offers: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    """Rows needing their worker density, mapped to the remaining candidate order."""

    def selection(
        self,
        rows: NDArray[np.int64],
        *,
        live_input: NDArray[np.complex128] | None = None,
    ) -> Selection:
        """Borrow the original facts for deferred routing or a single live refusal."""
        return Selection(
            rows,
            self.shaped,
            self.rejected,
            self.two_tone_prices,
            self.names,
            self.plans,
            self.fallbacks,
            self.preconditions,
            remaining=None if live_input is None else self.state_offers[int(rows[0])],
            live_input=live_input,
        )


def diagnostics(table: SegmentTable, names: NDArray[np.str_]) -> PathDiagnostics:
    """Count resolved global rows and distinct timeline/family pairs.

    Empty names denote deferred rows and are omitted until workers resolve them.
    This function does not run guards or alter names.
    """
    rows = np.flatnonzero(names != "")
    unique, counts = np.unique(names[rows], return_counts=True)
    pairs = np.empty(len(rows), dtype=[("name", "U16"), ("timeline", "i8")])
    pairs["name"], pairs["timeline"] = names[rows], table.timeline[rows]
    point_names, point_counts = np.unique(np.unique(pairs)["name"], return_counts=True)
    return PathDiagnostics(
        dict(zip(unique.tolist(), counts.tolist(), strict=True)),
        dict(zip(point_names.tolist(), point_counts.tolist(), strict=True)),
        duration_ns_by_kernel={
            str(name): float(np.sum(table.duration_ns[names == name]))
            for name in unique
        },
        point_members={
            str(name): tuple(np.unique(table.timeline[names == name]).tolist())
            for name in point_names
        },
    )
