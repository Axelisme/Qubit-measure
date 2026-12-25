"""Environment-local storage for deterministic integrated event tables."""

from collections import OrderedDict
from sys import getsizeof
from threading import Lock
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .._reuse import numeric_key
from ..rebuild import current_trace, fingerprint
from ._raw_line import RawLine
from .model import BackgroundRoughness, ReadoutModel, RealArray, Receiver
from .request import ReadoutPulse, SampleGrid


class GridSums(NamedTuple):
    """Noiseless one-grid inputs shared by per-content workspaces.

    times: float64 (sample,) increasing emitted ns. oscillator: complex128
    (sample,) ADC demodulation including the reference-frame delay phase.
    prefix: complex128 (sample+1,state) cumulative weighted vacuum output.
    samples: complex128 (sample,state) weighted vacuum output at each actual
    sample, retained separately so overlapping trace windows agree bitwise.
    powers/sums: complex128 (state,bit,cavity,cavity) binary homogeneous step powers and
    discrete sums. uniform: True only for an exactly uniform stored grid.
    These arrays contain no sampled paths, noisy IQ or jump-time lookup tables.
    """

    times: RealArray
    oscillator: NDArray[np.complex128]
    prefix: NDArray[np.complex128]
    samples: NDArray[np.complex128]
    powers: NDArray[np.complex128]
    sums: NDArray[np.complex128]
    uniform: bool


class FlatGrid(NamedTuple):
    """Deterministic sums at the emitted sample times of one read.

    vacuum: complex128 (sample+1, state) demodulated vacuum sums before each
    sample. memory: complex128 (state, sample+1, mode) projected homogeneous
    sums from each sample to the last, with that sample as time zero.
    """

    times: RealArray
    vacuum: NDArray[np.complex128]
    memory: NDArray[np.complex128]


class FlatTables(NamedTuple):
    """Read-only vacuum and memory sums plus calibrated IQ by read."""

    tables: tuple[FlatGrid, ...]
    means: tuple[RealArray, ...]


type Tables = FlatTables | tuple[GridSums, ...]


def event_key(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    grids: tuple[SampleGrid, ...],
    tolerances: tuple[float, float],
    *,
    flat: bool,
    line: RawLine | None,
) -> bytes | None:
    """Identify exact table inputs or bypass custom numerical behaviour.

    Pass a shared line exactly for flat chains, or get ValueError.
    Custom inputs and shaped pulses bypass lookup before accessing the line.
    For cacheable events a line from another model raises ValueError.
    """
    if flat != (line is not None):
        raise ValueError("only flat event keys require a shared line")
    # Field values cannot describe overridden demodulation or line response.
    if type(model) is not ReadoutModel or type(model.receiver) is not Receiver:
        return None
    roughness = model.receiver.roughness
    if roughness is not None and type(roughness) is not BackgroundRoughness:
        return None
    if any(type(grid) is not SampleGrid for grid in grids):
        return None
    if any(type(p) is not ReadoutPulse or p.envelope is not None for p in pulses):
        return None
    # Keep both paths' key layout and byte accounting unchanged.
    if line is None:
        return numeric_key((model, pulses, grids, tolerances, flat, None))
    model_field, modes_field = line.event_fields(model)
    return numeric_key((model_field, pulses, grids, tolerances, flat, modes_field))


def _table_bytes(value: object) -> int:
    if isinstance(value, tuple):
        return getsizeof(value) + sum(_table_bytes(child) for child in value)
    if isinstance(value, np.ndarray):
        # Numba-owned buffers need not be included in ndarray.__sizeof__.
        return getsizeof(value) + (0 if value.flags.owndata else value.nbytes)
    return getsizeof(value)


class EventPlanCache:
    """Bounded LRU for one environment's noiseless ADC tables.

    Pass to RawPlanOwner for integrated raw. max_bytes must be a nonnegative
    integer (ValueError otherwise). Zero disables retention. No sampling state,
    line workspaces or callbacks are retained. Changing capacity does not
    invalidate an active batch's own memo.
    """

    def __init__(self, *, max_bytes: int) -> None:
        self._lock = Lock()
        self._entries: OrderedDict[bytes, tuple[Tables, int]] = OrderedDict()
        self._bytes = 0
        self.resize(max_bytes)

    @property
    def resident_bytes(self) -> int:
        """Bytes retained by published tables and their index, excluding live batches."""
        with self._lock:
            return self._bytes + getsizeof(self._entries) if self._entries else 0

    def resize(self, max_bytes: int) -> None:
        """Evict to the new limit immediately; invalid capacities raise ValueError."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("event plan max_bytes must be a nonnegative integer")
        with self._lock:
            self._limit = max_bytes
            self._trim()

    def _trim(self) -> None:
        while self._entries and self._bytes + getsizeof(self._entries) > self._limit:
            key, (_, size) = self._entries.popitem(last=False)
            if (trace := current_trace.get()) is not None:
                trace.record("retention", "evicted", key=fingerprint(key), size=size)
            self._bytes -= size
        if not self._entries:
            self._entries.clear()

    def _lookup(self, key: bytes) -> Tables | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry[0]

    def _publish(self, key: bytes, tables: Tables) -> None:
        # Buffers are private; consumers never mutate them. Numba kernels
        # require writable array signatures even for read-only operands.
        size = (
            getsizeof(key)
            + getsizeof((tables, 0))
            + getsizeof(0)
            + _table_bytes(tables)
        )
        with self._lock:
            if key in self._entries:
                return
            if size + getsizeof(OrderedDict([(key, None)])) > self._limit:
                if (trace := current_trace.get()) is not None:
                    trace.record(
                        "retention", "oversized", key=fingerprint(key), size=size
                    )
                return
            self._entries[key] = tables, size
            self._bytes += size
            self._trim()

    class EventBuild:
        """Stage misses until the batch owner confirms its generation is live."""

        def __init__(self, cache: "EventPlanCache") -> None:
            self.cache = cache
            self.pending: list[tuple[bytes, Tables]] = []

        @property
        def enabled(self) -> bool:
            return self.cache._limit > 0

        def lookup(self, key: bytes) -> Tables | None:
            return self.cache._lookup(key)

        def publish(self) -> None:
            for key, tables in self.pending:
                self.cache._publish(key, tables)
