"""Exact in-memory keys and environment-scoped reuse of immutable products."""

import marshal
from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from sys import getsizeof

import numpy as np

type _Value = None | str | bytes | int | float | complex | tuple[_Value, ...]


def _numeric(value: object) -> _Value:
    # Preserve scalar precision, signed zeros and array layout. No object IDs.
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.strides, value.tobytes()
    if isinstance(value, np.generic):
        return value.dtype.str, value.tobytes()
    if isinstance(value, tuple):
        return tuple(_numeric(v) for v in value)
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
        self._measure = measure
        self._limit = max_bytes
        self._entries: OrderedDict[tuple[type, bytes], object] = OrderedDict()
        self._upper = 0

    def get[T](self, kind: type[T], key: bytes) -> T | None:
        """Refresh and borrow the immutable product, or return None on a miss."""
        index = kind, key
        value = self._entries.get(index)
        if isinstance(value, kind):
            self._entries.move_to_end(index)
            return value
        return None

    def put(self, key: bytes, value: object) -> None:
        """Keep a completed product unless its entry alone exceeds capacity."""
        index = type(value), key
        if not self._limit or index in self._entries:
            return
        size = self._measure((index, value))
        if size + getsizeof(OrderedDict([(index, None)])) > self._limit:
            return
        self._entries[index] = value
        self._upper += size
        self.resize(self._limit)

    def resize(self, max_bytes: int) -> None:
        """Apply the remaining budget, releasing least recently used entries."""
        self._limit = max_bytes
        if not max_bytes:
            self._entries.clear()
            self._upper = 0
            return
        # Only walk the whole store under pressure. Multiple products may
        # share coefficients, so a sum of entry sizes cannot decide eviction.
        if self._upper + getsizeof(self._entries) <= max_bytes:
            return
        while self._entries:
            total = self._measure(self._entries)
            if total <= max_bytes:
                self._upper = total - getsizeof(self._entries)
                return
            self._entries.popitem(last=False)
        self._entries.clear()
        self._upper = 0


current_store: ContextVar[ReuseStore | None] = ContextVar("current_store", default=None)
