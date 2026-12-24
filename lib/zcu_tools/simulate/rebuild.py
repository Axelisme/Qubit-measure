"""Acquire-local observations shared by numerical owners, never used for routing."""

from __future__ import annotations

import marshal
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from hashlib import sha256
from threading import Lock
from time import perf_counter
from typing import Literal, TypedDict, Unpack
from weakref import ReferenceType

import numpy as np
from numpy.typing import NDArray

type _Content = str | bytes | float | complex | int | bool | None | tuple[_Content, ...]


def _content(value: object, numeric_callable: type | None) -> _Content:
    if callable(value) and type(value) is not numeric_callable:
        raise TypeError("opaque callable")
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, np.generic):
        return value.dtype.str, value.tobytes()
    if isinstance(value, tuple):
        return tuple(_content(item, numeric_callable) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__module__,
            type(value).__qualname__,
            tuple(
                (f.name, _content(getattr(value, f.name), numeric_callable))
                for f in fields(value)
            ),
        )
    if value is None or isinstance(value, (str, bytes, float, complex, int, bool)):
        return value
    raise TypeError("opaque diagnostic input")


def fingerprint(value: object, *, numeric_callable: type | None = None) -> str | None:
    """Group numerical evidence by exact content, never authorize reuse.

    Only the exact numeric_callable dataclass supplied by the owner has
    content-defined behavior. Opaque callbacks have no comparable fingerprint.
    Marshal format 2 avoids encoding shared references as numerical differences.
    """
    try:
        return sha256(marshal.dumps(_content(value, numeric_callable), 2)).hexdigest()
    except (ValueError, TypeError, OverflowError, RecursionError):
        return None


type Product = Literal[
    "preparation",
    "preparation_retention",
    "product_retention",
    "period",
    "response",
    "event_table",
    "coupling",
    "observer_setup",
    "observer",
    "retention",
]
type Status = Literal[
    "requested", "build", "hit", "evicted", "oversized", "disabled", "retired"
]


class RebuildFacts(TypedDict, total=False):
    """Owner evidence. Omitted fields do not apply; None means unknown.

    reference borrows the live preparation until the writer replaces it with
    built_by (acquire ID) and built_batch. A request changes to build only
    after successful construction. Times are disjoint within one ADC event.
    """

    reference: ReferenceType[object]
    built_by: str | None
    built_batch: int
    key: str | None
    reason: str
    stage: str
    inputs: dict[str, object]
    points: int | list[int]
    timelines: list[int]
    evolve: int
    channel: int
    content: int
    contents: list[int]
    event: int
    size: int
    error: float
    seconds: float
    key_s: float
    lookup_s: float | None
    build_s: float
    observer_s: float


class RebuildEvent(RebuildFacts):
    """A numerical product's observed outcome within one acquisition round."""

    product: Product
    status: Status
    batch: int


@dataclass(frozen=True)
class EvolutionTrace:
    """One evolve's worker-visible recorder, call number and timeline origins.

    consumers optionally maps each prepared key to all rows borrowing it.
    The scheduler installs this only for grouped prepare jobs.
    """

    trace: RebuildTrace
    index: int
    points: NDArray[np.int64]
    consumers: tuple[NDArray[np.int64], ...] | None = None

    def for_keys(
        self,
        rows: NDArray[np.int64],
        inverse: NDArray[np.int64],
        selection: NDArray[np.int64],
        eligible: NDArray[np.bool_] | None,
    ) -> EvolutionTrace:
        """Attach rows served by each selected key, excluding previously bound rows."""
        if eligible is not None:
            rows, inverse = rows[eligible], inverse[eligible]
        return replace(self, consumers=tuple(rows[inverse == key] for key in selection))


class RebuildTrace:
    """Bounded working record for one acquire. Events refer to the current batch."""

    def __init__(self) -> None:
        self.events: list[RebuildEvent] = []
        self.batch = 0
        self.truncated = False
        self.table_seconds = 0.0
        self._lock = Lock()
        self._evolves = 0
        self._origins: dict[int, int] | None = None
        self._readout: tuple[int, NDArray[np.int64]] | None = None

    @contextmanager
    def table_build(self) -> Generator[None]:
        """Charge actual ADC table work, including a refused flat path, just once."""
        start = perf_counter()
        try:
            yield
        finally:
            self.table_seconds += perf_counter() - start

    @contextmanager
    def readout(self, channel: int, points: NDArray[np.int64]) -> Generator[None]:
        """Identify a template's ADC and acquire points in content-index order."""
        previous = self._readout
        self._readout = (channel, points)
        try:
            yield
        finally:
            self._readout = previous

    @contextmanager
    def projected(self, origins: dict[int, int]) -> Generator[None]:
        """Map continuation row IDs to acquire points only for the enclosed span."""
        old = self._origins
        self._origins = origins
        try:
            yield
        finally:
            self._origins = old

    def evolution(self, points: NDArray[np.int64]) -> EvolutionTrace:
        """Bind timeline origins before dispatch, including projected continuations."""
        if self._origins is not None:
            points = np.array([self._origins[int(p)] for p in points], dtype=np.int64)
        call = EvolutionTrace(self, self._evolves, points)
        self._evolves += 1
        return call

    def record(
        self, product: Product, status: Status, **facts: Unpack[RebuildFacts]
    ) -> RebuildEvent | None:
        """Return the recorded event for completion, or None on marked overflow."""
        if product == "response" and self._readout is not None:
            channel, points = self._readout
            facts["channel"] = channel
            facts["points"] = points.tolist()
        # Multiple Joblib threads may finish a build at the same time.
        with self._lock:
            if len(self.events) >= 4096:
                self.truncated = True
                return None
            event: RebuildEvent = {
                **facts,
                "product": product,
                "status": status,
                "batch": self.batch,
            }
            self.events.append(event)
            return event


def evolution_trace(points: NDArray[np.int64]) -> EvolutionTrace | None:
    """Capture optional trace on the caller thread before Joblib schedules work."""
    trace = current_trace.get()
    return trace.evolution(points) if trace is not None else None


current_trace: ContextVar[RebuildTrace | None] = ContextVar(
    "current_trace", default=None
)
