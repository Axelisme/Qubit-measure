"""Shared residency and byte accounting for noiseless simulator preparations."""

from collections import OrderedDict
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from sys import getsizeof
from typing import Generic, TypeVar

import numpy as np

from zcu_tools.simulate._reuse import ReuseStore, borrow_products
from zcu_tools.simulate.adc import EventPlanCache, RawPlanOwner
from zcu_tools.simulate.photon_tables import PhotonTableCache
from zcu_tools.simulate.rebuild import current_trace

PREPARATION_CACHE_BYTES = 12 * 1024**3

T = TypeVar("T")


class PreparationCache(Generic[T]):
    """Retain immutable noiseless preparations by exact byte key in LRU order.

    Serialize calls on the owning source and clear when its physical or numeric
    inputs change, preparation fails, or the source closes. Records may own arrays,
    dataclasses, mappings, tuples, frozensets and scalar data, not models or sampling
    identities. Shared objects across entries are charged again.

    max_bytes is a nonnegative integer byte budget (12 GiB by default). Invalid
    values raise ValueError at construction. Adjust it between calls; reducing
    it evicts at once. Zero disables residency. A positive budget retains
    the most recently used entry, even if it alone exceeds the budget. Insertion
    counts as use. Active caller references are outside the budget.
    builds and hits count misses and hits cumulatively, even across clear().
    resident_bytes includes retained records, keys, metadata and LRU storage,
    and is zero when empty. photon_tables holds cavity photon tables in the
    space that preparations leave, and event_plans holds noiseless ADC tables
    in the rest. Neither has a separate limit, and clear() keeps both.
    """

    def __init__(self, max_bytes: int = PREPARATION_CACHE_BYTES) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("preparation max_bytes must be a nonnegative integer")
        self._max_bytes = max_bytes
        self.photon_tables = PhotonTableCache(max_bytes=max_bytes)
        self.event_plans = EventPlanCache(max_bytes=max_bytes)
        self._products = ReuseStore(max_bytes, owned_bytes)
        self.builds = 0
        self.hits = 0
        self.resident_bytes = 0
        self._entries: OrderedDict[bytes, tuple[T, int]] = OrderedDict()
        self._entry_bytes = 0

    @property
    def max_bytes(self) -> int:
        """Total byte budget. Reducing it evicts at once what no longer fits."""
        return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value: int) -> None:
        if type(value) is not int or value < 0:
            raise ValueError("preparation max_bytes must be a nonnegative integer")
        self._max_bytes = value
        self._trim()

    @contextmanager
    def reuse_scope(self) -> Generator[None]:
        """Lend this environment's product store during synchronous preparation.

        Enter on the thread calling evolve, only with fixed losses. WorkPlan
        lends the store to its workers. Completed eligible products survive the
        scope. On success, cancellation or error restore the previous scope.
        """
        with borrow_products(self._products):
            yield

    def raw_plan_owner(self, *, reuse_coupling: bool) -> RawPlanOwner:
        """Create one acquire's owner with this environment's ADC resources.

        Enable coupling reuse only for fixed-loss FTF. Event tables are
        available in either mode. Retire the owner at batch or acquire end.
        """
        return RawPlanOwner(
            cache=self.event_plans,
            coupling_store=self._products if reuse_coupling else None,
        )

    def rebalance(self) -> None:
        """Count photon table growth, then share the space left by preparations.

        Photon and ADC tables take priority over reusable products. ADC growth
        between calls can temporarily exceed the target. put, clear and a
        new max_bytes already do this. Call it only after a preparation that
        used photon tables but is not put.
        """
        remaining = max(0, self.max_bytes - self.resident_bytes)
        self.photon_tables.resize(remaining)
        remaining -= self.photon_tables.resident_bytes
        self.event_plans.resize(remaining)
        self._products.resize(max(0, remaining - self.event_plans.resident_bytes))

    def clear(self) -> None:
        """Release preparations, preserving both kinds of tables and the counters."""
        if (trace := current_trace.get()) is not None:
            for key in self._entries:
                if trace.truncated:
                    break
                trace.record(
                    "preparation_retention",
                    "disabled" if not self.max_bytes else "retired",
                    key=key.hex(),
                )
        self._entries.clear()
        self._entry_bytes = 0
        self.resident_bytes = 0
        self.rebalance()

    def get(self, key: bytes) -> T | None:
        """Look up the exact byte key and refresh its LRU order on a hit.

        Return None and increment builds on a miss. Lookups take constant time
        in the number of entries.
        """
        entry = self._entries.get(key)
        if entry is None:
            self.builds += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry[0]

    def put(self, key: bytes, value: T) -> None:
        """Store or replace a completed immutable record under its exact byte key.

        Evict least recently used entries as needed, but keep this record unless
        the budget is zero.
        """
        if self.max_bytes == 0:
            if (trace := current_trace.get()) is not None:
                trace.record("preparation_retention", "disabled", key=key.hex())
            self.clear()
            return
        # The entry tuple and stored size are themselves resident.
        size = owned_bytes((key, value)) + getsizeof(0) + getsizeof((value, 0))
        previous = self._entries.get(key)
        if previous is not None:
            self._entry_bytes -= previous[1]
        self._entries[key] = (value, size)
        self._entries.move_to_end(key)
        self._entry_bytes += size
        self._trim()

    def _trim(self) -> None:
        if self.max_bytes == 0 or not self._entries:
            self.clear()
            return
        self.resident_bytes = getsizeof(self._entries) + self._entry_bytes
        while len(self._entries) > 1 and self.resident_bytes > self.max_bytes:
            key, (_, size) = self._entries.popitem(last=False)
            if (trace := current_trace.get()) is not None:
                trace.record(
                    "preparation_retention", "evicted", key=key.hex(), size=size
                )
            self._entry_bytes -= size
            self.resident_bytes = getsizeof(self._entries) + self._entry_bytes
        self.rebalance()


def owned_bytes(root: object) -> int:
    """Estimate bytes retained by root, counting shared objects in it once.

    Follow ndarray backing allocations, mapping keys and values, tuple and
    frozenset items, and dataclass fields. For other types count only the
    object's shallow size. This does not measure process memory use.
    """
    seen: set[int] = set()

    def visit(value: object) -> int:
        if id(value) in seen:
            return 0
        seen.add(id(value))
        size = getsizeof(value)
        if isinstance(value, np.ndarray):
            return size + (visit(value.base) if value.base is not None else 0)
        if isinstance(value, Mapping):
            # MappingProxyType owns a hidden dictionary as well as its wrapper.
            if not isinstance(value, dict):
                size += getsizeof(dict(value))
            return size + sum(visit(k) + visit(v) for k, v in value.items())
        if isinstance(value, (tuple, frozenset)):
            return size + sum(visit(child) for child in value)
        if is_dataclass(value) and not isinstance(value, type):
            if hasattr(value, "__dict__"):
                size += getsizeof(vars(value))
            return size + sum(
                visit(f.name) + visit(getattr(value, f.name)) for f in fields(value)
            )
        return size

    return visit(root)
