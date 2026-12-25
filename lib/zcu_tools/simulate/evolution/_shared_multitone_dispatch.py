"""Compare sampled dual-tone costs while preserving the RWA spot checks."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._dop853_dispatch import (
    independent_direct_heads,
    opencl_preferred,
    possible_opencl_rows,
)
from ._multitone_dispatch import gate_cost
from ._sampled_rwa_dispatch import (
    confirmed_gpu_sampled_groups,
    gpu_sampled_groups,
    prefer_sampled_rwa,
    sampled_common_prices,
    sampled_rwa_cpu_seconds,
)
from .kernel import KernelContext, SegmentTable
from .kernels._multitone_spot import SampledAdmission, SampledGroup, sampled_groups
from .kernels._rwa_gate import canonical_keys
from .kernels.dop853 import DOP853Kernel, same_cpu_endpoint
from .kernels.multitone_gate import MultitoneGateKernel, gate_candidates
from .kernels.multitone_rwa import MultitoneRWAKernel

if TYPE_CHECKING:
    from ._dispatch import Classifier


@dataclass(frozen=True)
class _Offer:
    group: SampledGroup
    gate_rows: tuple[int, ...]
    rwa_first: bool
    rwa_beats_original: bool
    rwa_seconds: float


@dataclass(frozen=True)
class _Competition:
    """Complete geometry, remaining gate inventory, and original CPU prices."""

    table: SegmentTable
    context: KernelContext
    keys: tuple[bytes, ...]
    inventory: NDArray[np.int64]
    original: NDArray[np.float64]
    scope: NDArray[np.int64]  # Global rows being routed by this caller.

    def offer(self, group: SampledGroup, uses: Counter[bytes]) -> _Offer:
        """Allocate build cost to the group in proportion to each key's uses."""
        gate_rows = []
        rows = np.asarray(group.rows, dtype=np.int64)
        eligible = gate_candidates(self.table, rows)
        gate_seconds = float(self.original[np.setdiff1d(rows, eligible)].sum())
        original_seconds = float(self.original[rows].sum())
        for key, members in self.by_key(tuple(int(row) for row in eligible)).items():
            alternative = float(self.original[members].sum())
            count = uses[key]
            if not count:
                gate_seconds += alternative
                continue
            cost = gate_cost(self.table, members[0], self.context)
            apportioned = len(members) * (
                cost.prepare / count + cost.guard + cost.apply
            )
            gate_seconds += min(apportioned, alternative)
            if apportioned < alternative:
                gate_rows.extend(members)
        rwa_seconds = sampled_rwa_cpu_seconds(self.table, group, self.context)
        return _Offer(
            group,
            tuple(gate_rows),
            rwa_seconds < gate_seconds,
            rwa_seconds < original_seconds,
            rwa_seconds,
        )

    def by_key(self, rows: tuple[int, ...]) -> dict[bytes, list[int]]:
        selected: dict[bytes, list[int]] = defaultdict(list)
        for row in rows:
            selected[self.keys[row]].append(row)
        return selected

    def gate_keys(self, offers: Iterable[_Offer]) -> set[bytes]:
        """Collect keys with at least one gate bid in these offers."""
        return {self.keys[row] for offer in offers for row in offer.gate_rows}

    def payable(self, taken: NDArray[np.int64], active_keys: set[bytes]) -> set[bytes]:
        """Recheck a full build against the original costs of remaining users."""
        remaining = tuple(int(row) for row in np.setdiff1d(self.inventory, taken))
        admitted = set()
        for key, rows in self.by_key(remaining).items():
            if key not in active_keys:
                continue
            cost = gate_cost(self.table, rows[0], self.context)
            if (
                cost.prepare + len(rows) * (cost.guard + cost.apply)
                < self.original[rows].sum()
            ):
                admitted.add(key)
        return admitted


def _original_prices(
    router: "Classifier",
    table: SegmentTable,
    context: KernelContext,
    rows: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Price original routes and return accepted and refused common rows."""
    prices = np.full(len(table.timeline), np.inf)
    if "dop853" in router.kernels:
        prices[rows] = [
            gate_cost(table, int(row), context).dop853_competitor for row in rows
        ]
    common = router.kernels.get("common_frame")
    if common is None or not len(rows):
        none = np.empty(0, dtype=np.int64)
        return prices, none, none
    offered = sampled_common_prices(table, rows, context, None)
    contenders = np.flatnonzero(np.isfinite(offered))
    candidates = rows[contenders]
    accepted = router.price_common_frame(common, table, candidates)
    admitted = candidates[accepted]
    prices[admitted] = offered[contenders[accepted]]
    return prices, admitted, candidates[~accepted]


def _direct_candidates(router: "Classifier") -> NDArray[np.int64]:
    if router.context.opencl is None:
        return np.empty(0, dtype=np.int64)
    names = router.names
    if router.selection is not None and router.selection.names is not None:
        names = np.where(names == "", router.selection.names, names)
    # Resolved non-direct neighbors and consumed prefixes break a chain.
    return (
        np.flatnonzero(
            router.geometry.pending
            & ((names == "dop853") | ((names == "") & (router.table.tones > 0)))
        )
        + router.context.complete_row_offset
    )


def _legacy_route(
    router: "Classifier",
    table: SegmentTable,
    rows: NDArray[np.int64],
    rwa: MultitoneRWAKernel,
    direct_candidates: NDArray[np.int64],
) -> None:
    """Use the established sampled RWA competition, including OpenCL waves."""
    if not len(rows):
        return
    common = router.kernels.get("common_frame")
    preferred = prefer_sampled_rwa(
        table,
        rows + router.context.complete_row_offset,
        router.context,
        rwa,
        None if common is None else partial(router.price_common_frame, common),
        direct_candidates,
    )
    direct = ("dop853",) if "dop853" in router.kernels else ()
    cost_skipped = ("common_frame", rwa.name)
    probes = router.try_kernel(rwa, rows[preferred])
    probes = router.try_common_frame(probes)
    fallback = (rwa.name, *direct) if router.context.families is not None else direct
    router.accept("multiple", probes, fallback, cost_skipped=cost_skipped)
    skipped = router.try_common_frame(rows[~preferred])
    router.accept("multiple", skipped, direct, cost_skipped=cost_skipped)


def _gpu_contenders(
    router: "Classifier",
    competition: _Competition,
    offers: dict[int, _Offer],
    common: NDArray[np.int64],
    direct: NDArray[np.int64],
) -> set[int]:
    """Keep GPU bids unless a complete first wave proves a shared CPU solve."""
    gpu_groups = gpu_sampled_groups(
        competition.table,
        competition.context,
        {i: offer.group for i, offer in offers.items()},
        np.setdiff1d(direct, common),
    )
    # A pinned peer can push the first wave past the GPU batch cap even
    # when the repeated group would prefer OpenCL on its own.
    backend = competition.context.opencl
    if gpu_groups and backend is not None and not backend.forced:
        contenders = {i: offers[i] for i in gpu_groups}
        for index, gpu_possible in _repeated_endpoint_waves(
            router, competition, contenders, common
        ):
            if not gpu_possible:
                gpu_groups.remove(index)
    return gpu_groups


def _legacy_groups(
    router: "Classifier",
    competition: _Competition,
    offers: dict[int, _Offer],
    common: NDArray[np.int64],
    direct: NDArray[np.int64],
    rwa: MultitoneRWAKernel,
) -> set[int]:
    """Keep the whole group on the established scale if GPU can serve its original route."""
    nonoverlap = {
        index
        for index, offer in offers.items()
        if not any(np.isin(offer.group.rows, competition.inventory))
    }
    backend = competition.context.opencl
    if backend is None or "dop853" not in router.kernels:
        return nonoverlap
    overlapping = {i: offer for i, offer in offers.items() if i not in nonoverlap}
    gpu_groups = _gpu_contenders(router, competition, overlapping, common, direct)
    if not gpu_groups:
        return nonoverlap
    rows = np.array(
        sorted(row for i in gpu_groups for row in offers[i].group.rows), dtype=np.int64
    )
    kernel = router.kernels.get("common_frame")
    legacy_prefers_rwa = prefer_sampled_rwa(
        competition.table,
        rows,
        competition.context,
        rwa,
        None if kernel is None else partial(router.price_common_frame, kernel),
        direct,
    )
    # When neither scale proposes a different family, device availability
    # cannot affect this query. Leave the backend lazy in that case.
    decisive = bool(np.any(legacy_prefers_rwa)) or any(
        offers[i].gate_rows or offers[i].rwa_beats_original for i in gpu_groups
    )
    if (
        not decisive
        or backend.candidate(
            competition.context.source.initial_density.shape[0],
            dp54=competition.context.opencl_dp54,
        )
        is not None
    ):
        return nonoverlap | gpu_groups
    return nonoverlap


def _prefix_gpu_groups(
    router: "Classifier",
    competition: _Competition,
    offers: dict[int, _Offer],
    common: NDArray[np.int64],
    outside: NDArray[np.int64],
    rwa: MultitoneRWAKernel,
) -> set[int]:
    """Exclude only unambiguous GPU consumers of a potentially winning prefix gate."""
    quote = router.context.prefix_opencl
    if quote is None or not isinstance(router.kernels.get("dop853"), DOP853Kernel):
        return set()
    offset = router.context.complete_row_offset
    scope = range(offset, offset + len(router.table.timeline))
    keys = competition.keys
    prefix_keys = {
        keys[row]
        for offer in offers.values()
        if any(row in scope for row in offer.group.rows)
        for row in offer.gate_rows
    }
    prefix_keys.update(keys[row + offset] for row in outside)
    if not prefix_keys:
        return set()
    groups = {
        i: offer.group
        for i, offer in offers.items()
        if any(keys[row] in prefix_keys for row in offer.group.rows)
        and np.all(np.isin(offer.group.rows, quote.suffix_direct))
        and not np.any(np.isin(offer.group.rows, common))
    }
    return confirmed_gpu_sampled_groups(
        competition.table,
        replace(competition.context, opencl=quote.backend),
        groups,
        quote.suffix_direct,
        rwa,
    )


def _probe_rwa(
    router: "Classifier",
    competition: _Competition,
    kernel: MultitoneRWAKernel,
    rows: NDArray[np.int64],
    scope: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Resolve complete sampled groups before adopting local RWA consumers."""
    if not len(rows):
        return rows
    offset = router.context.complete_row_offset
    visible = rows[np.isin(rows, scope)] - offset
    if len(visible) == len(rows):
        router.try_kernel(kernel, visible)
        return rows[router.names[visible] == kernel.name]
    context = competition.context
    with context.work_plan.routing.measure(kernel.name, "prepare"):
        accepted = kernel.guard(competition.table, rows, context)
    router.try_kernel(kernel, visible)
    return rows[accepted]


def _gate_rows(
    offers: list[_Offer],
    visible: set[np.int64],
    membership: NDArray[np.int64],
    taken: NDArray[np.int64],
    competition: _Competition,
) -> NDArray[np.int64]:
    """Select still-payable gate rows in complete groups requested by this call."""
    payable = competition.payable(taken, competition.gate_keys(offers))
    return np.array(
        sorted(
            row
            for offer in offers
            if membership[offer.group.rows[0]] in visible
            and not np.any(np.isin(offer.group.rows, taken))
            for row in offer.gate_rows
            if competition.keys[row] in payable
        ),
        dtype=np.int64,
    )


def _attempt_gate_groups(
    router: "Classifier",
    competition: _Competition,
    offers: list[_Offer],
    rows: NDArray[np.int64],
    rwa: MultitoneRWAKernel,
    gate: MultitoneGateKernel,
) -> Counter[bytes]:
    """Resolve planned RWA probes first, then route each still-profitable gate key."""
    context, table = competition.context, competition.table
    offset = router.context.complete_row_offset
    scope = rows + offset
    first = np.array(
        sorted(row for offer in offers if offer.rwa_first for row in offer.group.rows),
        dtype=np.int64,
    )
    if context.capture is not None:
        for offer in offers:
            if np.any(np.isin(offer.group.rows, scope)):
                context.capture.sampled_group(
                    offer.group, "not_probed" if offer.rwa_first else "cost_skipped"
                )
    taken = _probe_rwa(router, competition, rwa, first, scope)
    membership = sampled_groups(table, context).by_row
    gate_rows = _gate_rows(
        offers, set(membership[scope]), membership, taken, competition
    )
    # A group's price winners are decided across its complete rows, even if
    # this prefix or worker only uses one of those rows.
    router.try_kernel(gate, rows[np.isin(scope, gate_rows)])
    groups_with_gate = set(membership[gate_rows])
    fallback = {
        row
        for offer in offers
        if not offer.rwa_first
        and offer.rwa_beats_original
        and membership[offer.group.rows[0]] not in groups_with_gate
        for row in offer.group.rows
    }
    router.try_kernel(rwa, rows[np.isin(scope, tuple(fallback))])
    return Counter(competition.keys[row] for row in taken)


def _route_original(
    router: "Classifier", rows: NDArray[np.int64], common: NDArray[np.int64]
) -> None:
    """Adopt only admitted original routes; no numerics are retried on refusal."""
    pending = rows[(router.names[rows] == "") & ~router.deferred[rows]]
    kernel = router.kernels.get("common_frame")
    if kernel is not None:
        router.try_kernel(
            kernel,
            pending[np.isin(pending + router.context.complete_row_offset, common)],
        )
        pending = pending[router.names[pending] == ""]
    direct = ("dop853",) if "dop853" in router.kernels else ()
    # All viable alternatives were tried above. Keep exhaustion diagnostics
    # without running an expensive, already rejected candidate again.
    if len(pending) and not direct:
        attempted = router.candidate_order(
            (), ("common_frame", "multitone_rwa", "multitone_gate")
        )
        router.finish_candidates("multiple", pending, attempted)
        return
    router.accept("multiple", pending, direct)
    gate = router.kernels.get("multitone_gate")
    if gate is not None and router.context.families is not None:
        router.observe(
            gate,
            pending[router.names[pending] == "dop853"],
            "untested_after_short_circuit",
        )


def split_gate_outsiders(
    router: "Classifier", rows: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Delay only group-external rows whose gate key can lose users to RWA."""
    table = router.context.work_plan.complete_table
    gate = router.kernels.get("multitone_gate")
    rwa = router.kernels.get("multitone_rwa")
    if (
        not len(rows)
        or table is None
        or not isinstance(gate, MultitoneGateKernel)
        or not isinstance(rwa, MultitoneRWAKernel)
    ):
        return rows, np.empty(0, dtype=np.int64)
    membership = sampled_groups(table, router.context).by_row
    keys = canonical_keys(table, router.context)
    sampled_keys = {keys[row] for row in np.flatnonzero(membership >= 0)}
    delayed = [
        keys[row + router.context.complete_row_offset] in sampled_keys for row in rows
    ]
    mask = np.array(delayed, dtype=bool)
    return rows[~mask], rows[mask]


def _shared_offers(
    competition: _Competition,
    admission: SampledAdmission,
    relevant: dict[int, SampledGroup],
    excluded: set[int],
) -> tuple[_Competition, dict[int, _Offer]]:
    """Requote only the groups and key uses still in CPU competition."""
    selected = competition.inventory
    if excluded:
        selected = selected[~np.isin(admission.by_row[selected], tuple(excluded))]
        competition = replace(competition, inventory=selected)
    counts = Counter(competition.keys[row] for row in selected)
    return competition, {
        i: competition.offer(group, counts)
        for i, group in relevant.items()
        if i not in excluded
    }


def _repeated_endpoints(
    router: "Classifier",
    competition: _Competition,
    offers: dict[int, _Offer],
    common: NDArray[np.int64],
    independent_heads: NDArray[np.bool_],
) -> list[int]:
    """Find complete groups that would share one solve if executed on CPU."""
    context, table = competition.context, competition.table
    eligible = np.zeros(len(table.timeline), dtype=bool)
    eligible[competition.scope] = True
    # An earlier prefix may have already counted these users to repay a gate.
    # A pin resolved in this pass cannot have been consumed in that prefix.
    outside_keys = {
        competition.keys[row]
        for row in competition.inventory
        if not eligible[row]
        and not (row in router.geometry.routes and router.names[row] != "")
    }
    eligible[common] = False
    eligible &= independent_heads
    repeated = []
    for index, offer in offers.items():
        members = offer.group.rows
        if len(members) < 2 or not all(eligible[r] for r in members):
            continue
        if any(competition.keys[r] in outside_keys for r in members):
            continue
        if same_cpu_endpoint(table, members, context):
            repeated.append(index)
    return repeated


def _repeated_endpoint_waves(
    router: "Classifier",
    competition: _Competition,
    offers: dict[int, _Offer],
    common: NDArray[np.int64],
) -> Iterator[tuple[int, bool]]:
    """Yield each repeated group's index and whether its wave might use OpenCL."""
    context, table = competition.context, competition.table
    if (
        not isinstance(router.kernels.get("dop853"), DOP853Kernel)
        or router.selection is not None
        or router.context.complete_row_offset
        or len(router.names) != len(table.timeline)
        or context.prefix_opencl is not None
    ):
        return

    independent_heads = independent_direct_heads(table, router.names)
    backend = context.opencl
    dimension = context.source.initial_density.shape[0]
    repeated = _repeated_endpoints(
        router, competition, offers, common, independent_heads
    )
    if not repeated:
        return
    # Legacy RWA may have broken a potential direct chain since the first bid.
    possible_gpu_rows = (
        possible_opencl_rows(router.geometry, router.names, dimension)
        if backend is not None
        else np.empty(0, dtype=np.int64)
    )
    for index in repeated:
        members = offers[index].group.rows
        if backend is None or not np.any(np.isin(members, possible_gpu_rows)):
            yield index, False
            continue
        # Other independent heads already routed to direct must join this
        # first wave. Any undecided peer makes its price uncertain.
        peers = np.setdiff1d(possible_gpu_rows, members)
        uncertain = not np.all(
            independent_heads[peers] & (router.names[peers] == "dop853")
        )
        yield (
            index,
            backend.forced
            or uncertain
            or opencl_preferred(
                table,
                possible_gpu_rows,
                dimension,
                context.workers,
                budget=context.budget,
                dp54=context.opencl_dp54,
            ),
        )


def _price_repeated_endpoints(
    router: "Classifier",
    competition: _Competition,
    offers: dict[int, _Offer],
    common: NDArray[np.int64],
) -> bool:
    """Split one direct price across identical, independent CPU rows.

    Update competition.original in place. Return True if the caller must
    recompute the offers and use the new prices for the gate recheck.
    """
    context = competition.context
    backend = context.opencl
    gate_keys = competition.gate_keys(offers.values())
    changed = False
    for index, gpu_possible in _repeated_endpoint_waves(
        router, competition, offers, common
    ):
        offer = offers[index]
        members = offer.group.rows
        if gpu_possible and backend is not None:
            # Only check availability if the discount could change a bid.
            gate_bid = any(competition.keys[r] in gate_keys for r in members)
            if not gate_bid and (
                not offer.rwa_beats_original
                or offer.rwa_seconds < competition.original[members[0]]
            ):
                continue
            dimension = context.source.initial_density.shape[0]
            if backend.candidate(dimension, dp54=context.opencl_dp54) is not None:
                continue
        # Splitting one price preserves both group and per-key build comparisons.
        competition.original[list(members)] /= len(members)
        changed = True
    return changed


def route_sampled(
    router: "Classifier",
    rows: NDArray[np.int64],
    outside: NDArray[np.int64],
    rwa: MultitoneRWAKernel,
) -> Counter[bytes]:
    """Route sampled groups and return gate uses diverted by their first RWA probes."""
    table = router.context.work_plan.complete_table
    if table is None:
        raise RuntimeError("sampled RWA pricing requires complete geometry")
    direct = _direct_candidates(router)
    gate = router.kernels.get("multitone_gate")
    if not isinstance(gate, MultitoneGateKernel):
        _legacy_route(router, table, rows, rwa, direct)
        return Counter()
    offset = router.context.complete_row_offset
    context = replace(router.context, complete_row_offset=0)
    admission = sampled_groups(table, context)
    keys = canonical_keys(table, context)
    needed_keys = {keys[row + offset] for row in np.r_[rows, outside]}
    relevant = {
        i: group
        for i, group in enumerate(admission.groups)
        if any(keys[row] in needed_keys for row in group.rows)
    }
    active_keys = {keys[row] for group in relevant.values() for row in group.rows}
    inventory = gate_candidates(table, np.arange(len(table.timeline)))
    if context.work_plan.unchecked_rows:
        # Sampled groups already omit these pins. Do not reintroduce them
        # through the same-key gate inventory and quote their accuracy.
        inventory = inventory[
            ~np.isin(inventory, tuple(context.work_plan.unchecked_rows))
        ]
    selected = inventory[
        np.array([keys[row] in active_keys for row in inventory], dtype=bool)
    ]
    quoted = np.union1d(
        selected,
        np.array(
            [row for group in relevant.values() for row in group.rows], dtype=np.int64
        ),
    )
    original, common, refused_common = _original_prices(router, table, context, quoted)
    competition = _Competition(table, context, keys, selected, original, rows + offset)
    competition, offers = _shared_offers(competition, admission, relevant, set())
    suffix_gpu = _prefix_gpu_groups(router, competition, offers, common, outside, rwa)
    legacy = (
        _legacy_groups(router, competition, offers, common, direct, rwa) | suffix_gpu
    )
    legacy_mask = np.isin(admission.by_row[rows + offset], tuple(legacy))
    _legacy_route(router, table, rows[legacy_mask], rwa, direct)
    cpu_offers = {i: offer for i, offer in offers.items() if i not in legacy}
    repriced = _price_repeated_endpoints(router, competition, cpu_offers, common)
    if legacy or repriced:
        competition, offers = _shared_offers(competition, admission, relevant, legacy)
    shared_rows = rows[~legacy_mask]
    common_kernel = router.kernels.get("common_frame")
    if common_kernel is not None:
        rejected = shared_rows[np.isin(shared_rows + offset, refused_common)]
        router.offer_priced_common_rejection(common_kernel, rejected)
    diverted = _attempt_gate_groups(
        router, competition, list(offers.values()), shared_rows, rwa, gate
    )
    _route_original(router, shared_rows, common)
    # Delayed group-external prefix rows use the same reduced key inventory.
    diverted.update(keys[row] for i in suffix_gpu for row in relevant[i].rows)
    return diverted
