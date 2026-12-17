"""Immutable facts used to reprice routing for a retained evolution result."""

from dataclasses import dataclass
from weakref import ReferenceType, ref

from ._multitone_dispatch import (
    MultitoneCost,
    multitone_cost,
    populate_multitone_inventory,
    populate_multitone_plan,
)
from ._routing_policy import RoutingPolicy
from ._shaped_dispatch import (
    GateFamilyCost,
    populate_single_gate_plan,
    single_gate_costs,
)
from .kernel import KernelContext, SegmentTable
from .secular import ModelSource


@dataclass(frozen=True)
class RoutingFacts:
    """Opaque inventory and pricing facts for one evolve, without densities.

    Save with the corresponding result and pass to ``routing.reuse``. The
    record is immutable and does not keep its originating ModelSource alive.
    """

    _source: ReferenceType[ModelSource]
    _generation: int
    _budget: float
    _policy: RoutingPolicy
    _content: bytes
    _inventory: tuple[tuple[bytes, int], ...]
    _priced_usage: tuple[tuple[bytes, int], ...]
    _single: tuple[GateFamilyCost, ...]
    _multiple: tuple[tuple[int, bytes, MultitoneCost], ...]
    _selected: tuple[bytes, ...]
    _direct: frozenset[int]

    @classmethod
    def build(
        cls,
        table: SegmentTable,
        context: KernelContext,
        caller_source: ModelSource,
        policy: RoutingPolicy,
    ) -> "RoutingFacts":
        """Capture pre-dispatch pricing from the complete table and call context.

        Track the caller source, not the temporary numerical view in context.
        """
        source, plan, budget = context.source, context.work_plan, context.budget
        inventory, single = single_gate_costs(table, source, plan, budget)
        multiple = populate_multitone_inventory(table, source, plan, budget)
        counts = dict(inventory)
        costs = []
        for (row, _uses), key in zip(multiple.uses, multiple.keys, strict=True):
            counts[key] = counts.get(key, 0) + 1
            costs.append((row, key, multitone_cost(table, row, context)))
        choices = populate_single_gate_plan(table, source, plan, budget)
        selected = tuple(sorted({key for choice in choices for key in choice.keys}))
        direct = populate_multitone_plan(table, source, plan, budget)
        return cls(
            ref(caller_source),
            source.history.generation,
            budget,
            policy,
            plan.content_key,
            tuple(counts.items()),
            tuple(
                source.history.projected_gate_usage(
                    counts, content=plan.content_key
                ).items()
            ),
            single,
            tuple(costs),
            selected,
            direct,
        )

    def reuse(self, source: ModelSource, budget: float, policy: RoutingPolicy) -> bool:
        """Record this inventory only if the originating route is still valid."""
        if (
            self._policy != policy
            or self._source() is not source
            or budget != self._budget
            or source.history.generation != self._generation
        ):
            return False
        if not self._inventory:
            return True
        inventory = dict(self._inventory)
        usage = source.history.projected_gate_usage(inventory, content=self._content)
        # The pricing function is pure in these relevant totals and immutable
        # facts. Identical inputs reuse its answer; changed totals still reselect
        # actual keys/rows, rather than treating counter growth as a route change.
        if tuple(usage.items()) == self._priced_usage:
            source.history.record_gate_usage(inventory, content=self._content)
            return True
        selected = tuple(
            sorted(
                {key for family in self._single for key in family.choose(usage).keys}
            )
        )
        direct = frozenset(
            row for row, key, cost in self._multiple if cost.direct_cheaper(usage[key])
        )
        if selected != self._selected or direct != self._direct:
            # A fresh evolve will record this acquire once, using the new route.
            return False
        source.history.record_gate_usage(inventory, content=self._content)
        return True
