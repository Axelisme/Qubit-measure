"""Cross-family order and costs; kernels own numerical guards and family-local reuse."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import chain

import numpy as np
from joblib import delayed
from numpy.typing import NDArray

from zcu_tools.simulate.boundary import CancellationQuery, Cancelled

from ._capture import CaptureRound
from ._carrier_plan import populate_carrier_plan
from ._common_frame_dispatch import preferred as common_frame_preferred
from ._dispatch_guard import (
    FULL_LOSS_PRECONDITIONS,
    explicit_preconditions,
    pending_state_rows,
)
from ._dispatch_guard import (
    Guarded as _Guarded,
)
from ._dispatch_guard import (
    eager_sambe_keys as _eager_sambe_keys,
)
from ._dispatch_guard import (
    guard_key as _guard_key,
)
from ._dispatch_guard import (
    unshared_driven_input as _unshared_driven_input,
)
from ._dispatch_plan import (
    AccuracyFallback,
    Dispatch,
    Selection,
    ShapedPlan,
    diagnostics,
)
from ._dop853_dispatch import direct_routes
from ._gain_plan import plan_gain_groups
from ._inspection import DispatchCandidate, GuardDecision, needs_prefix_input
from ._multitone_dispatch import (
    expanded_direct,
    gate_preferred,
    populate_gate_inventory,
    populate_multitone_inventory,
)
from ._parallel import Executor
from ._planning import Geometry
from ._prepare_keys import group_keys
from ._routing_policy import Use
from ._shaped_dispatch import (
    populate_single_gate_plan,
    preference,
    single_gate_preferred,
)
from ._shared_multitone_dispatch import route_sampled, split_gate_outsiders
from ._slow_dispatch import direct_preferred as slow_direct_preferred
from ._two_tone_dispatch import (
    floquet_cold_usage,
    floquet_plan,
    quote_two_tone,
    with_state_pricing,
)
from .exceptions import NoValidKernel
from .kernel import (
    AssessedGuard,
    GuardPreparation,
    GuardResult,
    Kernel,
    KernelContext,
    RowPlan,
    SegmentTable,
)
from .kernels._multitone_spot import sampled_groups
from .kernels.common_frame import zero_mean_carrier
from .kernels.common_frame_kernel import CommonFrameKernel
from .kernels.dop853 import DOP853Kernel
from .kernels.floquet import FloquetKernel
from .kernels.multitone_rwa import MultitoneRWAKernel
from .kernels.slow_envelope import low_carrier
from .secular import ModelSource
from .workplan import WorkPlan


def populate_work_plan(
    table: SegmentTable,
    source: ModelSource,
    plan: WorkPlan,
    budget: float = 1e-3,
    *,
    cancel: CancellationQuery | None = None,
) -> None:
    """Populate a caller-owned plan for the full immutable geometry.

    Run the group planners before workers start. budget is the numerical
    admission budget for cold mixed gate plans; source owns model identity
    and routing history. Raise Cancelled before recording any routing usage
    if cancel is set between inventory and single-gate planning. The caller
    closes the plan on success and on every failure.
    """
    populate_carrier_plan(table, source, plan)
    plan_gain_groups(table, source, plan)
    populate_gate_inventory(table, source, plan)
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    populate_single_gate_plan(table, source, plan, budget)
    populate_multitone_inventory(table, source, plan, budget)


def _domains(geometry: Geometry) -> dict[str, NDArray[np.bool_]]:
    """Partition structural row domains before costs and numerical guards.

    Each domain's classifier owns its named candidate choices.
    """
    table = geometry.table
    secular_only = ~table.has_collapse_operators
    flux = geometry.flux_drive & (table.tones > 0) & secular_only
    ordinary = ~flux & secular_only
    constant = table.constant_envelopes(np.arange(len(table.timeline), dtype=np.int64))
    single = ordinary & (table.tones == 1)
    slow = single & constant
    if table.tone_frequency_ghz.shape[1]:
        slow &= low_carrier(table.tone_frequency_ghz[:, 0])
    adiabatic = geometry.flux_drive & (table.tones == 0) & secular_only
    return {
        "idle": (table.tones == 0) & ~adiabatic & secular_only,
        "adiabatic": adiabatic,
        "flux": flux,
        "slow": slow,
        "plateau": single & constant & ~slow,
        "shaped": single & ~constant,
        "two": ordinary & (table.tones == 2) & constant,
        "multiple": ordinary & (((table.tones == 2) & ~constant) | (table.tones >= 3)),
    }


def _use_cold_floquet_offer(
    kernels: Mapping[str, Kernel], context: KernelContext
) -> bool:
    return context.families is None and isinstance(kernels.get("dop853"), DOP853Kernel)


def populate_prefix_floquet_usage(
    geometry: Geometry,
    prefix_rows: NDArray[np.bool_],
    suffix_rows: NDArray[np.bool_],
    kernels: Mapping[str, Kernel],
    context: KernelContext,
) -> None:
    """Publish possible Floquet users across all actual prefix and suffix executions.

    The masks use complete row IDs and do not count adopters as executions.
    With no Floquet user in a prefix, the main dispatch prices its own scope.
    Do not run guards to predict the automatic routes in other dispatch scopes.
    """
    if not _use_cold_floquet_offer(kernels, context) or not np.any(
        prefix_rows & (geometry.table.tones == 2)
    ):
        return
    rows = np.flatnonzero((prefix_rows | suffix_rows) & _domains(geometry)["two"])
    rows = rows[
        np.fromiter(
            (
                (use := geometry.routes.get(int(row))) is None
                or use.family == "floquet"
                for row in rows
            ),
            dtype=bool,
            count=len(rows),
        )
    ]
    if np.any(prefix_rows[rows]):
        floquet_cold_usage(geometry.table, rows, context)


def require(
    kernels: Mapping[str, Kernel],
    name: str,
    table: SegmentTable,
    rows: NDArray[np.int64],
) -> Kernel:
    """Resolve a required family or identify the first affected segment."""
    if name not in kernels:
        row = int(rows[0])
        raise RuntimeError(
            f"segment {row} (timeline {table.timeline[row]}, start {table.start_ns[row]} ns) requires kernel {name}"
        )
    return kernels[name]


class Classifier:
    """Resolve one dispatch scope while borrowing complete-acquire routing facts."""

    def __init__(
        self,
        geometry: Geometry,
        kernels: Mapping[str, Kernel],
        context: KernelContext,
        pool: Executor | None = None,
        selection: Selection | None = None,
        trace: dict[int, dict[str, DispatchCandidate]] | None = None,
    ):
        self.trace = trace
        self.capture: CaptureRound | None = None
        self.pool, self.selection = pool, selection
        self.geometry = geometry
        self.kernels = (
            kernels
            if context.families is None
            else {
                name: kernel
                for name, kernel in kernels.items()
                if name in context.families
            }
        )
        self.context = context
        self.source, self.budget = context.source, context.budget
        self.table = geometry.table
        self.domains = _domains(geometry)
        self.names = np.full(len(self.table.timeline), "", dtype="U16")
        self.costs = np.zeros(len(self.names))
        self.deferred = np.zeros(len(self.names), dtype=bool)
        self.scope = geometry.pending
        if trace is not None:
            # Query cannot evaluate a guard that needs an evolved prefix density.
            self.scope &= ~needs_prefix_input(self.table)
        if selection is not None:
            self.scope &= np.isin(np.arange(len(self.names)), selection.rows)
        self.shaped = selection.shaped if selection is not None else None
        self.two_tone_prices = (
            selection.two_tone_prices if selection is not None else None
        )
        self.preparations: dict[str, dict[int, GuardPreparation]] = {}
        # This classifier alone owns tentative pricing handoffs. They do not
        # enter Dispatch unless a later guard selects a consumer.
        self.common_handoffs: dict[bytes, GuardPreparation] = {}
        self.common_prices: dict[int, bool] = {}
        self.common_quotes: dict[int, tuple[_Guarded, int]] = {}
        self.rejected: dict[str, NDArray[np.bool_]] = {}
        self.guard_plans: dict[str, list[RowPlan]] = {}
        self.plans: dict[str, RowPlan] = {}
        self.fallbacks: dict[int, AccuracyFallback] = {}
        self.state_offers: dict[int, tuple[str, ...]] = {}
        self.preconditions: dict[int, dict[str, str]] = {}
        self.guard_failed = np.zeros(len(self.names), dtype=bool)
        self.guard_unchecked = np.zeros(len(self.names), dtype=bool)

    def scheduling_cost(
        self, kernel: Kernel, rows: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        if isinstance(kernel, DOP853Kernel):
            return kernel.cost(self.table, rows, budget=self.budget)
        return kernel.cost(self.table, rows)

    def observe(
        self, kernel: Kernel, rows: NDArray[np.int64], decision: GuardDecision
    ) -> None:
        """Observe actual decisions; only an inspection requests extra pricing."""
        if self.capture is not None:
            self.capture.observe(kernel.name, rows, decision)
        if self.trace is None or not len(rows):
            return
        scheduling_costs = (
            self.scheduling_cost(kernel, rows)
            if decision != "untested_after_short_circuit"
            else [None] * len(rows)
        )
        for row, scheduling_cost in zip(rows, scheduling_costs, strict=True):
            candidates = self.trace.setdefault(int(row), {})
            if decision == "untested_after_short_circuit" and kernel.name in candidates:
                continue
            candidates[kernel.name] = DispatchCandidate(
                kernel.name,
                decision,
                None if scheduling_cost is None else float(scheduling_cost),
            )

    def guard_keys(
        self,
        kernel: Kernel,
        rows: NDArray[np.int64],
        eager_guard_rows: NDArray[np.int64] | None,
        context: KernelContext,
    ) -> Iterable[_Guarded | None]:
        """Guard shared keys and preserve batching for any advanced local Sambe keys."""
        if self.selection is not None and not isinstance(kernel, CommonFrameKernel):
            # This worker owns one timeline. A single batch lets the kernel
            # reuse call-local work across distinct prepare keys, then drop it.
            return (_guard_key(kernel, self.table, context, rows),)
        groups = group_keys(kernel, self.table, rows, context)
        # A common refusal must reach the caller's complete legacy key groups.
        # Deferring a unique common key can otherwise split one shared Floquet
        # (or RWA) build into one build per timeline after the refusal.
        per_key = (
            np.ones(len(groups.keys), dtype=bool)
            if kernel.name == "common_frame"
            else groups.shared
        )
        resolved = per_key[groups.inverse]
        timeline_batches = []
        if eager_guard_rows is not None and len(eager_guard_rows):
            seeded = np.zeros(len(groups.keys), dtype=bool)
            seeded[groups.inverse[np.isin(rows, eager_guard_rows)]] = True
            eager = _eager_sambe_keys(groups, self.table, context, seeded)
            eager_rows = eager[groups.inverse]
            resolved |= eager_rows
            # Rows advanced only for Sambe reuse keep worker fallback if refused.
            self.deferred[rows[eager_rows & ~seeded[groups.inverse]]] = True
            selected = rows[eager_rows]
            if len(selected):
                timelines = self.table.timeline[selected]
                timeline_batches = np.split(
                    selected, np.flatnonzero(timelines[1:] != timelines[:-1]) + 1
                )
        local = rows[~resolved]
        self.deferred[local] = True
        self.observe(kernel, local, "deferred")
        if len(local):
            self.costs[local] = self.scheduling_cost(kernel, local)
            if self.trace is not None and isinstance(kernel, FloquetKernel):
                pending = pending_state_rows(
                    kernel, self.table, groups, ~per_key, context
                )
                self.state_offers.update((row, ()) for row in pending)
        selections = chain(
            (selected for index, selected in groups.selections() if per_key[index]),
            timeline_batches,
        )

        def guard(selected: NDArray[np.int64]) -> _Guarded:
            handoff = None
            if self.common_handoffs and isinstance(kernel, CommonFrameKernel):
                key = kernel.prepare_keys(self.table, selected[:1], context)[0]
                handoff = self.common_handoffs.get(key.tobytes())
            return _guard_key(kernel, self.table, context, selected, handoff)

        if (
            self.pool is not None
            and np.count_nonzero(per_key) + len(timeline_batches) >= 8
        ):
            results = self.pool(delayed(guard)(selected) for selected in selections)
            if any(result is None for result in results):
                raise RuntimeError("guard job returned no decision")
            return results
        return (guard(selected) for selected in selections)

    def eligible_rows(
        self, kernel: Kernel, rows: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Keep structural candidates not rejected by caller or worker guards."""
        eligible = rows
        if kernel.name == "common_frame":
            # Its existing dispatch domain is two tones, even when cost is bypassed.
            compatible = self.table.tones[eligible] == 2
            if self.table.flux_waveform is not None:
                available = self.table.flux_waveform_available
                compatible &= (
                    False
                    if available is None
                    else ~available[self.table.timeline[eligible]]
                )
            for row in eligible[~compatible]:
                self.preconditions.setdefault(int(row), {})[kernel.name] = (
                    "requires two tones at fixed flux without a supplied waveform"
                )
            eligible = eligible[compatible]
            invalid_carrier = np.array(
                [
                    zero_mean_carrier(self.table.tone_frequency_ghz[row, :2])
                    for row in eligible
                ],
                dtype=bool,
            )
            for row in eligible[invalid_carrier]:
                self.preconditions.setdefault(int(row), {})[kernel.name] = (
                    "requires a nonzero mean carrier"
                )
            eligible = eligible[~invalid_carrier]
        if self.context.families is not None:
            rejected = self.rejected.get(kernel.name)
            if rejected is not None:
                eligible = eligible[~rejected[eligible]]
        if self.selection is not None:
            previous = self.selection.rejected.get(kernel.name)
            if previous is not None:
                eligible = eligible[~previous[eligible]]
        return eligible

    def guard_outcomes(
        self,
        kernel: Kernel,
        rows: NDArray[np.int64],
        eager_sambe_rows: NDArray[np.int64] | None,
        *,
        check_guard: bool,
        context: KernelContext | None,
    ) -> Iterable[_Guarded | None]:
        """Evaluate a group with its explicit accuracy-check policy."""
        context = self.context if context is None else context
        if not check_guard:
            context = replace(context, check_guard=False)
        if kernel.guard_builds:
            return self.guard_keys(kernel, rows, eager_sambe_rows, context)
        with context.work_plan.routing.measure(kernel.name, "prepare"):
            result = (
                kernel.assess_guard(self.table, rows, context)
                if isinstance(kernel, AssessedGuard)
                else GuardResult(kernel.guard(self.table, rows, context))
            )
        return (_Guarded(rows, result, ()),)

    def try_kernel(
        self,
        kernel: Kernel,
        rows: NDArray[np.int64],
        *,
        eager_guard_rows: NDArray[np.int64] | None = None,
        check_guard: bool = True,
        context: KernelContext | None = None,
        remaining: tuple[str, ...] = (),
    ) -> NDArray[np.int64]:
        """Guard rows once; advance Sambe groups needed for shared fallbacks."""
        eligible = self.eligible_rows(kernel, rows)
        if not len(eligible):
            return rows
        for result in self.guard_outcomes(
            kernel, eligible, eager_guard_rows, check_guard=check_guard, context=context
        ):
            if result is None:
                raise RuntimeError("guard job returned no decision")
            accepted = result.accepted
            self.names[accepted] = kernel.name
            self.guard_unchecked[accepted] = not check_guard
            if eager_guard_rows is not None:
                self.deferred[accepted] = False
                worker_fallback = result.rejected[self.deferred[result.rejected]]
                if len(worker_fallback):
                    self.costs[worker_fallback] = self.scheduling_cost(
                        kernel, worker_fallback
                    )
            pending = result.result.needs_state
            if pending is None:
                self.observe(
                    kernel, accepted, "accepted" if check_guard else "unchecked"
                )
            else:
                self.observe(
                    kernel, result.rows[result.result.accepted & ~pending], "accepted"
                )
                self.retain_state_offers(
                    kernel, result, result.rows[pending], remaining
                )
            self.record_rejection(kernel, result.rejected)
            self.record_outcome(kernel.name, result)
            if len(accepted):
                self.adopt(kernel.name, result.preparations, result.result.plan)
            if isinstance(kernel, CommonFrameKernel):
                for handoff in result.preparations:
                    self.common_handoffs[handoff.keys[0].tobytes()] = handoff
        return rows[(self.names[rows] == "") & ~self.deferred[rows]]

    def retain_state_offers(
        self,
        kernel: Kernel,
        outcome: _Guarded,
        rows: NDArray[np.int64],
        remaining: tuple[str, ...],
    ) -> None:
        """Retain the ordered tail and the earliest executable refusal for apply."""
        self.observe(kernel, rows, "deferred")
        fallback = AccuracyFallback(
            kernel.name, outcome.preparations, outcome.result.plan
        )
        earlier = {} if self.selection is None else self.selection.rejected
        for row in map(int, rows):
            self.state_offers[row] = tuple(
                family
                for family in remaining
                if not any(
                    family in refusals and refusals[family][row]
                    for refusals in (self.rejected, earlier)
                )
            )
            previous = (
                None if self.selection is None else self.selection.fallbacks.get(row)
            )
            self.fallbacks.setdefault(row, previous or fallback)

    def record_outcome(self, family: str, outcome: _Guarded) -> None:
        for position in np.flatnonzero(~outcome.result.accepted):
            self.record_refusal(
                family, int(outcome.rows[position]), outcome, int(position)
            )

    def record_refusal(
        self, family: str, row: int, outcome: _Guarded, position: int
    ) -> None:
        result = outcome.result
        if result.accuracy_failed is not None and result.accuracy_failed[position]:
            self.fallbacks.setdefault(
                row, AccuracyFallback(family, outcome.preparations, result.plan)
            )
        else:
            self.preconditions.setdefault(row, {}).setdefault(
                family, result.precondition
            )

    def adopt(
        self,
        family: str,
        preparations: tuple[GuardPreparation, ...],
        plan: RowPlan | None,
    ) -> None:
        """Keep guard products required to execute a selected family."""
        if plan is not None:
            plans = self.guard_plans.setdefault(family, [])
            if not any(existing is plan for existing in plans):
                plans.append(plan)
        if preparations:
            adopted = self.preparations.setdefault(family, {})
            for handoff in preparations:
                adopted[id(handoff)] = handoff

    def finish_candidates(
        self, domain: str, rows: NDArray[np.int64], attempted: tuple[str, ...]
    ) -> None:
        """Use the first real accuracy refusal only after the final offer."""
        unavailable = []
        for row in rows:
            fallback = (
                self.selection.fallbacks.get(int(row))
                if self.selection is not None
                else None
            )
            if fallback is None:
                fallback = self.fallbacks.get(int(row))
            if fallback is None or self.trace is not None:
                unavailable.append(row)
                continue
            self.names[row] = fallback.family
            self.guard_failed[row] = True
            self.adopt(fallback.family, fallback.preparations, fallback.plan)
        if unavailable:
            self.reject(domain, np.asarray(unavailable, dtype=np.int64), attempted)

    def record_rejection(self, kernel: Kernel, rows: NDArray[np.int64]) -> None:
        """Publish actual, in-scope guard refusals to telemetry and inspection."""
        if len(rows):
            self.observe(kernel, rows, "rejected")
            self.context.work_plan.routing.reject(kernel.name, len(rows))
            self.rejected.setdefault(
                kernel.name, np.zeros(len(self.names), dtype=bool)
            )[rows] = True

    def candidate_order(
        self, candidates: tuple[str, ...], cost_skipped: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Keep cost order; an allowlist adds its cost-skipped candidates last."""
        if self.context.families is None:
            return candidates
        return tuple(
            name
            for name in dict.fromkeys((*candidates, *cost_skipped))
            if name in self.context.families
        )

    def accept(
        self,
        domain: str,
        rows: NDArray[np.int64],
        candidates: tuple[str, ...],
        *,
        cost_skipped: tuple[str, ...] = (),
    ) -> None:
        """Try named candidates, exhausting cost-skipped allowed alternatives."""
        if len(rows):
            self.try_candidates(
                domain, rows, self.candidate_order(candidates, cost_skipped)
            )

    def try_candidates(
        self, domain: str, rows: NDArray[np.int64], candidates: tuple[str, ...]
    ) -> None:
        """Try the final ordered candidates or raise a refusal for this domain."""
        for index, name in enumerate(candidates):
            offered = rows
            remaining = candidates[index + 1 :]
            context = None
            if (
                name == "floquet"
                and "dop853" in remaining
                and isinstance(self.kernels.get("dop853"), DOP853Kernel)
            ):
                context = with_state_pricing(
                    self.context, self.table, self.two_tone_prices
                )
            rows = self.try_kernel(
                require(self.kernels, name, self.table, rows),
                rows,
                context=context,
                remaining=remaining,
            )
            if self.trace is not None or self.capture is not None:
                stopped = offered[~np.isin(offered, rows)]
                for later in remaining:
                    kernel = self.kernels.get(later)
                    if kernel is not None:
                        self.observe(kernel, stopped, "untested_after_short_circuit")
            if not len(rows):
                return
        self.finish_candidates(domain, rows, candidates)

    def reject(
        self, domain: str, rows: NDArray[np.int64], attempted: tuple[str, ...]
    ) -> None:
        """Raise the domain and point failure for nonempty exhausted rows."""
        first = int(rows[0])
        reasons = (
            dict(self.selection.preconditions.get(first, {}))
            if self.selection is not None
            else {}
        )
        reasons.update(self.preconditions.get(first, {}))
        reason = FULL_LOSS_PRECONDITIONS.get(domain)
        if reason is None:
            if self.trace is not None and first in self.fallbacks:
                reason = "no family passed checked admission"
            elif reasons:
                reason = "; ".join(
                    f"{family}: {detail}" for family, detail in reasons.items()
                )
            elif attempted:
                reason = (
                    f"input is outside the supported domain of {', '.join(attempted)}"
                )
            else:
                reason = "no permitted family supports this input domain"
        points = np.unique(self.geometry.points[self.table.timeline[rows]]).tolist()
        raise NoValidKernel(
            f"no valid kernel for segment {rows[0]}; domain {domain}: "
            f"points {points}, segments {rows.tolist()}; {reason}",
            domain=domain,
            points=tuple(points),
            segments=tuple(int(row) for row in rows),
            attempted=attempted,
        )

    def classify_shaped(self, rows: NDArray[np.int64]) -> None:
        """Share acquire-wide costs with workers, independent of spectral outcomes."""
        if self.shaped is None:
            self.shaped = ShapedPlan(
                rows,
                preference(self.table, rows, self.kernels, self.context),
            )
        plan = self.shaped
        covariant = self.kernels.get("single_tone_gate")
        if covariant is not None:
            selected = plan.rows[self.scope[plan.rows]]
            preferred = single_gate_preferred(self.table, selected, self.context)
            if np.any(preferred):
                self.try_kernel(covariant, selected[preferred])
        pending = (
            self.scope[plan.rows]
            & (self.names[plan.rows] == "")
            & ~self.deferred[plan.rows]
        )
        selected, order = plan.rows[pending], plan.order[pending]
        rounds = tuple(
            (
                selected[np.all(order == costs, axis=1)],
                self.candidate_order(
                    tuple(str(name) for name in costs),
                    ("single_tone_gate", "shaped_sambe"),
                ),
            )
            for costs in np.unique(order, axis=0)
        )
        spectral = self.kernels.get("shaped_sambe")
        if spectral is not None and len(selected):
            self.try_kernel(
                spectral, selected, eager_guard_rows=self.shared_period_fallback(rounds)
            )
        for offered, candidates in rounds:
            remaining = offered[(self.names[offered] == "") & ~self.deferred[offered]]
            if len(remaining):
                self.try_candidates("shaped", remaining, candidates)

    def shared_period_fallback(
        self, rounds: tuple[tuple[NDArray[np.int64], tuple[str, ...]], ...]
    ) -> NDArray[np.int64] | None:
        """Find rows whose first fallback can share a table across timelines."""
        period = self.kernels.get("period_table")
        if self.selection is not None or period is None:
            return None
        period_first = [rows for rows, order in rounds if order[:1] == (period.name,)]
        if not period_first:
            return None
        candidates = np.concatenate(period_first)
        if len(candidates) < 2:
            return None
        # A worker's Sambe refusal arrives too late for shared preparation.
        groups = group_keys(period, self.table, candidates, self.context)
        return candidates[groups.shared[groups.inverse]]

    def classify_routes(self) -> None:
        """Route pins without allowing a refusal to fall back to the default order."""
        groups: dict[Use, list[int]] = defaultdict(list)
        for row, use in sorted(self.geometry.routes.items()):
            if self.scope[row]:
                groups[use].append(row)
                self.scope[row] = False
        for use, members in groups.items():
            rows = np.asarray(members, dtype=np.int64)
            refusals = explicit_preconditions(
                self.geometry, use.family, rows, self.domains["two"]
            )
            if refusals:
                for row, reason in refusals.items():
                    self.preconditions.setdefault(row, {})[use.family] = reason
                self.reject(
                    "explicit",
                    np.asarray(sorted(refusals), dtype=np.int64),
                    (use.family,),
                )
            kernel = require(self.kernels, use.family, self.table, rows)
            remaining = self.try_kernel(kernel, rows, check_guard=use.check_guard)
            if len(remaining):
                self.finish_candidates("explicit", remaining, (use.family,))

    def classify(self) -> Dispatch:
        if self.selection is not None and self.selection.remaining is not None:
            self.try_candidates("two", self.selection.rows, self.selection.remaining)
            return self._result()
        self.classify_routes()
        rows = np.flatnonzero(self.scope)
        with_jumps = rows[self.table.has_collapse_operators[rows]]
        self.accept("full_loss_flux", rows[self.geometry.reject_jump_flux[rows]], ())
        self.accept("full_loss", with_jumps, ("dop853",))
        self.accept("idle", rows[self.domains["idle"][rows]], ("t4",))
        self.accept(
            "adiabatic", rows[self.domains["adiabatic"][rows]], ("adiabatic_map",)
        )
        self.accept("flux", rows[self.domains["flux"][rows]], ("flux_dop853",))
        self.classify_slow(rows[self.domains["slow"][rows]])
        # Group shaped and constant consumers together before any legacy prepare.
        multiple = rows[self.domains["multiple"][rows]]
        rwa = self.kernels.get("multitone_rwa")
        sampled = np.zeros(len(multiple), dtype=bool)
        if len(multiple) and isinstance(rwa, MultitoneRWAKernel):
            complete = self.context.work_plan.complete_table
            if complete is None:
                raise RuntimeError("sampled RWA dispatch requires complete geometry")
            full_rows = multiple + self.context.complete_row_offset
            sampled = sampled_groups(complete, self.context).by_row[full_rows] >= 0
        common = self.domains["two"] | self.domains["multiple"]
        common[multiple[sampled]] = False
        self.try_common_frame(rows[common[rows]])
        self.classify_plateau(rows[self.domains["plateau"][rows]])
        shaped = np.flatnonzero(self.domains["shaped"] & self.scope)
        if len(shaped):
            self.classify_shaped(shaped)
        two_tone = np.flatnonzero(self.domains["two"])
        self.classify_two_tone(two_tone)
        early, late = split_gate_outsiders(self, multiple[~sampled])
        self.classify_multiple(early)
        if isinstance(rwa, MultitoneRWAKernel) and (np.any(sampled) or len(late)):
            diverted = route_sampled(self, multiple[sampled], late, rwa)
            self.classify_multiple(late, diverted)
        return self._result()

    def classify_slow(self, rows: NDArray[np.int64]) -> None:
        """Price dissipative DC channels over complete-acquire exact-key usage."""
        if not len(rows):
            return
        direct = slow_direct_preferred(
            self.table, np.flatnonzero(self.domains["slow"]), self.context
        )
        preferred = np.array([int(row) in direct for row in rows], dtype=bool)
        self.accept("slow", rows[preferred], ("dop853", "slow_envelope"))
        self.accept("slow", rows[~preferred], ("slow_envelope", "dop853"))

    def classify_plateau(self, rows: NDArray[np.int64]) -> None:
        """Prefer shared Dyson paths, or constant RWA/periods for distinct inputs."""
        distinct = _unshared_driven_input(self.table) & (
            self.table.duration_ns <= 10000.0
        )
        rwa = ("single_tone_rwa",) if "single_tone_rwa" in self.kernels else ()
        self.accept(
            "plateau", rows[distinct[rows]], (*rwa, "floquet_period", "dyson", "t6")
        )
        self.accept(
            "plateau", rows[~distinct[rows]], ("dyson", *rwa, "floquet_period", "t6")
        )

    def try_common_frame(self, rows: NDArray[np.int64]) -> NDArray[np.int64]:
        """Try the cold-priced variant without removing any original fallback."""
        kernel = self.kernels.get("common_frame")
        candidates = rows[self.table.tones[rows] == 2]
        if kernel is not None and len(candidates):
            rwa = self.kernels.get("multitone_rwa")
            preferred = common_frame_preferred(
                self.table,
                candidates,
                self.context,
                rwa if isinstance(rwa, MultitoneRWAKernel) else None,
            )
            offered = candidates[preferred]
            # Sampled pricing may already have refused these exact rows.
            # Only an actual offer can turn its decision into a fallback.
            offset = self.context.complete_row_offset
            refused = np.fromiter(
                (
                    not self.common_prices.get(int(row) + offset, True)
                    for row in offered
                ),
                dtype=bool,
                count=len(offered),
            )
            self.offer_priced_common_rejection(kernel, offered[refused])
            self.try_kernel(kernel, offered[~refused])
        return rows[(self.names[rows] == "") & ~self.deferred[rows]]

    def offer_priced_common_rejection(
        self, kernel: Kernel, rows: NDArray[np.int64]
    ) -> None:
        """Activate earlier pricing decisions only for contenders actually offered."""
        self.record_rejection(kernel, rows)
        for row in rows:
            outcome, position = self.common_quotes[
                int(row) + self.context.complete_row_offset
            ]
            self.record_refusal(kernel.name, int(row), outcome, position)

    def try_multitone_gate(
        self, rows: NDArray[np.int64], diverted: Counter[bytes] | None = None
    ) -> NDArray[np.int64]:
        """Offer the existing gate only on its preferred rows."""
        gate = self.kernels.get("multitone_gate")
        if gate is not None and len(rows):
            preferred = gate_preferred(
                self.table, rows, self.context, tuple(self.kernels), diverted
            )
            self.try_kernel(gate, rows[preferred])
        return rows[(self.names[rows] == "") & ~self.deferred[rows]]

    def price_common_frame(
        self, kernel: Kernel, table: SegmentTable, rows: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        """Guard sorted complete-table contenders and retain accepted handoffs.

        Return the acceptance mask in contender order, without routing the rows.
        The original guard handoff can serve later pricing or actual routing.
        """
        missing = np.array(
            [row for row in rows if row not in self.common_prices], dtype=np.int64
        )
        if len(missing):
            accepted = self.price_new_common_frame(kernel, table, missing)
            self.common_prices.update(zip(missing, accepted.tolist(), strict=True))
        return np.array([self.common_prices[row] for row in rows], dtype=bool)

    def price_new_common_frame(
        self, kernel: Kernel, table: SegmentTable, rows: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        """Resolve not-yet-priced complete rows and retain each adopted key's handoff."""
        if not isinstance(kernel, CommonFrameKernel):
            with self.context.work_plan.routing.measure(kernel.name, "prepare"):
                result = GuardResult(kernel.guard(table, rows, self.context))
            outcome = _Guarded(rows, result, ())
            for position in np.flatnonzero(~result.accepted):
                self.common_quotes[int(rows[position])] = (outcome, int(position))
            return result.accepted
        accepted = np.zeros(len(rows), dtype=bool)
        groups = group_keys(kernel, table, rows, self.context)
        for index, selected in groups.selections():
            key = groups.keys[index].tobytes()
            result = _guard_key(
                kernel, table, self.context, selected, self.common_handoffs.get(key)
            )
            accepted[np.searchsorted(rows, result.accepted)] = True
            for position in np.flatnonzero(~result.result.accepted):
                self.common_quotes[int(result.rows[position])] = (result, int(position))
            if result.preparations:
                (self.common_handoffs[key],) = result.preparations
        return accepted

    def classify_multiple(
        self, rows: NDArray[np.int64], diverted: Counter[bytes] | None = None
    ) -> None:
        """Try reusable gates, then the cheaper admitted RWA/direct alternative."""
        rows = rows[(self.names[rows] == "") & ~self.deferred[rows]]
        rows = self.try_multitone_gate(rows, diverted)
        preferred = expanded_direct(self.table, rows, self.context, self.kernels)
        rwa = ("multitone_rwa",) if "multitone_rwa" in self.kernels else ()
        self.accept(
            "multiple",
            rows[preferred],
            ("dop853", *rwa),
            cost_skipped=("common_frame", "multitone_gate"),
        )
        self.accept(
            "multiple",
            rows[~preferred],
            (*rwa, "dop853"),
            cost_skipped=("common_frame", "multitone_gate"),
        )

    def classify_two_tone(self, rows: NDArray[np.int64]) -> None:
        """Fix acquire-wide costs before either guard; workers borrow the plan."""
        selected = rows[
            self.scope[rows] & (self.names[rows] == "") & ~self.deferred[rows]
        ]
        if not len(selected):
            return
        expanded = expanded_direct(self.table, selected, self.context, self.kernels)
        use_cold_offer = _use_cold_floquet_offer(self.kernels, self.context)
        if self.two_tone_prices is None:
            cold_usage = ()
            if use_cold_offer:
                pins = rows[self.names[rows] == "floquet"]
                cold_usage = floquet_cold_usage(
                    self.table, np.union1d(selected[~expanded], pins), self.context
                )
            self.two_tone_prices = quote_two_tone(
                self.table, rows, self.context, cold_usage=cold_usage
            )
        prefix = ("multitone_rwa",) if "multitone_rwa" in self.kernels else ()
        self.accept(
            "two",
            selected[expanded],
            ("dop853", *prefix, "floquet"),
            cost_skipped=("common_frame",),
        )
        selected = selected[~expanded]
        # ADR-0078: only the default initial comparison uses the cold offer.
        floquet_offer = (
            self.two_tone_prices.floquet_cold_offer
            if use_cold_offer
            else self.two_tone_prices.floquet
        )
        direct = self.two_tone_prices.direct[selected] < floquet_offer[selected]
        # Production DOP853 accepts every valid row and is terminal here.
        # Keep the Floquet tail for injected same-name kernels that may reject.
        self.accept(
            "two",
            selected[direct],
            (*prefix, "dop853", "floquet"),
            cost_skipped=("common_frame",),
        )
        self.accept(
            "two",
            selected[~direct],
            (*prefix, "floquet", "dop853"),
            cost_skipped=("common_frame",),
        )

    def _result(self) -> Dispatch:
        for name in np.unique(self.names[self.names != ""]):
            rows = np.flatnonzero(self.names == name)
            self.costs[rows] = self.scheduling_cost(self.kernels[str(name)], rows)
        if not np.isfinite(self.costs).all() or np.any(self.costs < 0):
            raise ValueError("kernel costs must be finite and nonnegative")
        plans, chain, gpu = direct_routes(
            self.geometry,
            self.names,
            self.context,
            self.selection,
            allow_opencl=isinstance(self.kernels.get("dop853"), DOP853Kernel),
        )
        self.plans.update(plans)
        floquet = floquet_plan(
            self.table, self.guard_plans.get("floquet", ()), self.selection
        )
        if floquet is not None:
            self.plans["floquet"] = floquet
        return Dispatch(
            self.names,
            diagnostics(self.table, self.names),
            self.costs,
            {name: tuple(items.values()) for name, items in self.preparations.items()},
            self.deferred,
            self.shaped,
            self.rejected,
            self.two_tone_prices,
            self.plans,
            chain,
            opencl_rows=gpu,
            fallbacks={
                row: fallback
                for row, fallback in self.fallbacks.items()
                if self.deferred[row] or row in self.state_offers
            },
            preconditions={
                int(row): self.preconditions[int(row)]
                for row in np.flatnonzero(self.deferred)
                if int(row) in self.preconditions
            },
            guard_failed=self.guard_failed,
            guard_unchecked=self.guard_unchecked,
            state_offers=self.state_offers,
        )


def classify(
    geometry: Geometry,
    kernels: Mapping[str, Kernel],
    context: KernelContext,
    pool: Executor | None = None,
    selection: Selection | None = None,
    *,
    trace: dict[int, dict[str, DispatchCandidate]] | CaptureRound | None = None,
) -> Dispatch:
    """Guard shared and eager candidates before scheduling, defer other local keys.

    Eight or more independent guard jobs may use a borrowed Engine threading pool.
    Smaller selections stay serial. Selection resolves one timeline's
    deferred rows without a nested pool, retaining guard products for apply.
    Both modes use the same acquire-wide cost plan and numerical guards.
    trace=None keeps ordinary evolve behavior. A query supplies an empty mapping
    to collect row/family observations and excludes rows that need an uncomputed
    driven prefix density. The mapping receives immutable DispatchCandidate
    records; no worker classification or prefix evolution runs for a query.
    A CaptureRound instead observes actual evolve decisions, without pricing
    or the query's prefix exclusion, and retains observations on failure.
    """
    query_trace = trace if isinstance(trace, dict) else None
    if geometry.initial_densities is not None:
        context = replace(context, initial_densities=geometry.initial_densities)
    if selection is not None and selection.live_input is not None:
        context = replace(
            context, live_input=(int(selection.rows[0]), selection.live_input)
        )
    classifier = Classifier(geometry, kernels, context, pool, selection, query_trace)
    classifier.capture = trace if isinstance(trace, CaptureRound) else None
    try:
        return classifier.classify()
    finally:
        if classifier.capture is not None:
            classifier.capture.finish(
                classifier.names, provisional=classifier.state_offers
            )
