"""Acquire-local observations shared by numerical owners, never used for routing."""

import marshal
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256

import numpy as np

type _Content = str | bytes | float | complex | int | bool | None | tuple[_Content, ...]


def _content(value: object) -> _Content:
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, np.generic):
        return value.dtype.str, value.tobytes()
    if isinstance(value, tuple):
        return tuple(_content(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(_content(getattr(value, f.name)) for f in fields(value))
    if value is None or isinstance(value, (str, bytes, float, complex, int, bool)):
        return value
    raise TypeError("opaque diagnostic input")


def fingerprint(value: object) -> str | None:
    """Group numerical evidence by exact content, never authorize reuse.

    Unknown inputs such as opaque envelopes have no comparable fingerprint.
    Marshal format 2 avoids encoding shared references as numerical differences.
    """
    try:
        return sha256(marshal.dumps(_content(value), 2)).hexdigest()
    except (ValueError, TypeError, OverflowError, RecursionError):
        return None


@dataclass(frozen=True)
class ScanAxis:
    """Host coordinate at acquisition; index is zero based, value is not quantized."""

    name: str
    index: int
    value: object


@dataclass(frozen=True)
class ScanPoint:
    """Opaque Run identity and active outer-to-inner host axes."""

    run_id: str
    axes: tuple[ScanAxis, ...]


scan_point: ContextVar[ScanPoint | None] = ContextVar("scan_point", default=None)


class RebuildTrace:
    """Bounded working record for one acquire. Events refer to the current batch."""

    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []
        self.batch = 0
        self.truncated = False
        self.table_seconds = 0.0

    def record(
        self, product: str, status: str, **facts: object
    ) -> dict[str, object] | None:
        """Return the recorded event for completion, or None on marked overflow."""
        if len(self.events) >= 4096:
            self.truncated = True
            return None
        event: dict[str, object] = dict(
            product=product, status=status, batch=self.batch, **facts
        )
        self.events.append(event)
        return event


current_trace: ContextVar[RebuildTrace | None] = ContextVar(
    "current_trace", default=None
)
