"""Exact in-memory keys and environment-scoped reuse of immutable products."""

import marshal
from collections import OrderedDict
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from sys import getsizeof
from threading import Lock
from typing import Final

import numpy as np

from .rebuild import RebuildTrace, current_trace, fingerprint

type _Value = None | str | bytes | int | float | complex | tuple[_Value, ...]


class NumericField:
    """Snapshot one fixed input for repeated numeric_key calls.

    Pass this field in place of the original value in the same schema.
    Unlike nesting key bytes, this preserves the key's encoding and size.
    Unsupported fields raise TypeError at construction.
    """

    def __init__(self, value: object) -> None:
        self.value: Final[_Value] = _numeric(value)  # Immutable numeric representation.


def _numeric(value: object) -> _Value:
    # Preserve scalar precision, signed zeros and array layout. No object IDs.
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.strides, value.tobytes()
    if isinstance(value, np.generic):
        return value.dtype.str, value.tobytes()
    if isinstance(value, tuple):
        return tuple(_numeric(v) for v in value)
    if isinstance(value, NumericField):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(_numeric(getattr(value, f.name)) for f in fields(value))
    if value is None or isinstance(value, (str, bytes, int, float, complex)):
        return value
    raise TypeError(f"unknown numeric input: {type(value)}")


def numeric_key(value: object) -> bytes:
    """Encode a fixed schema of numeric inputs by value, not object identity.

    Owners supply the schema and reject opaque inputs. Unsupported fields
    raise TypeError. Marshal v2 does not encode incidental shared references.
    """
    return marshal.dumps(_numeric(value), 2)


class ReuseStore:
    """LRU shared by approved products of one serialized environment.

    The product type namespaces its exact byte key. measure counts retained
    objects, including shared allocations once. Only complete values enter.
    """

    def __init__(self, max_bytes: int, measure: Callable[[object], int]) -> None:
        self._lock = Lock()
        self._measure = measure
        self._limit = max_bytes
        self._entries: OrderedDict[tuple[type, bytes], object] = OrderedDict()
        self._upper = 0

    def get[T](self, kind: type[T], key: bytes) -> T | None:
        """Refresh and borrow the immutable product, or return None on a miss."""
        index = kind, key
        with self._lock:
            value = self._entries.get(index)
            if isinstance(value, kind):
                self._entries.move_to_end(index)
                return value
            return None

    @property
    def enabled(self) -> bool:
        """Capacity stays fixed while one preparation's workers are active."""
        return self._limit > 0

    def put(self, key: bytes, value: object, trace: RebuildTrace | None) -> None:
        """Publish a complete product. Concurrent misses may finish independently."""
        index = type(value), key
        size = self._measure((index, value))
        with self._lock:
            if index in self._entries:
                return
            if size + getsizeof(OrderedDict([(index, None)])) > self._limit:
                if trace is not None:
                    trace.record(
                        "product_retention",
                        "oversized",
                        key=fingerprint(key),
                        size=size,
                    )
                return
            self._entries[index] = value
            self._upper += size
            self._trim(trace)

    def resize(self, max_bytes: int) -> None:
        """Rebalance between preparations, after workers have drained."""
        with self._lock:
            self._limit = max_bytes
            self._trim(current_trace.get())

    def _trim(self, trace: RebuildTrace | None) -> None:
        # Only walk the whole store under pressure. Multiple products may
        # share coefficients, so a sum of entry sizes cannot decide eviction.
        if self._upper + getsizeof(self._entries) <= self._limit:
            return
        while self._entries:
            if self._limit:
                total = self._measure(self._entries)
                if total <= self._limit:
                    self._upper = total - getsizeof(self._entries)
                    return
            (_, key), _ = self._entries.popitem(last=False)
            if trace is not None:
                trace.record("product_retention", "evicted", key=fingerprint(key))
        self._entries.clear()
        self._upper = 0


current_store: ContextVar[ReuseStore | None] = ContextVar("current_store", default=None)


@contextmanager
def borrow_products(store: ReuseStore | None) -> Generator[None]:
    """Lend a store to synchronous planning, or mask any outer loan with None."""
    token = current_store.set(store)
    try:
        yield
    finally:
        current_store.reset(token)
