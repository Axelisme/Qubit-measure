"""Immutable facts used to validate routing for a retained evolution result."""

from dataclasses import dataclass
from weakref import ReferenceType, ref

from ._multitone_dispatch import populate_multitone_inventory, populate_multitone_plan
from ._routing_policy import RoutingPolicy
from ._shaped_dispatch import populate_single_gate_plan, single_gate_costs
from .kernel import KernelContext, SegmentTable
from .secular import ModelSource


@dataclass(frozen=True)
class RoutingFacts:
    """Opaque inventory and policy for one evolve, without densities.

    Save with the corresponding result and pass to ``routing.reuse``. The
    record is immutable and does not keep its originating ModelSource alive.
    Its fields belong to the private pricing module, not the caller contract.
    """

    source: ReferenceType[ModelSource]
    generation: int
    budget: float
    policy: RoutingPolicy
    content: bytes
    inventory: tuple[tuple[bytes, int], ...]


def build_routing_facts(
    table: SegmentTable,
    context: KernelContext,
    caller_source: ModelSource,
    policy: RoutingPolicy,
) -> RoutingFacts:
    """Capture pre-dispatch pricing from the complete table and call context.

    Track the caller source, not the temporary numerical view in context.
    """
    source, plan, budget = context.source, context.work_plan, context.budget
    inventory, _ = single_gate_costs(table, source, plan, budget)
    multiple = populate_multitone_inventory(table, source, plan, budget)
    counts = dict(inventory)
    for key in multiple.keys:
        counts[key] = counts.get(key, 0) + 1
    populate_single_gate_plan(table, source, plan, budget)
    populate_multitone_plan(table, source, plan, budget)
    return RoutingFacts(
        ref(caller_source),
        source.history.generation,
        budget,
        policy,
        plan.content_key,
        tuple(counts.items()),
    )


def reuse_routing_facts(
    facts: RoutingFacts, source: ModelSource, budget: float, policy: RoutingPolicy
) -> bool:
    """Record this inventory only if the originating route is still valid."""
    if (
        facts.policy != policy
        or facts.source() is not source
        or budget != facts.budget
        or source.history.generation != facts.generation
    ):
        return False
    # Later evolves cannot change the denominator of a retained result.
    if facts.inventory:
        source.history.record_gate_usage(dict(facts.inventory), content=facts.content)
    return True
