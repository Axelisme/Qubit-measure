"""Separate bounded JSONL stream for opt-in numerical rebuild diagnostics."""

import json
import warnings
from contextvars import Token
from pathlib import Path
from uuid import uuid4
from weakref import ReferenceType

from zcu_tools.simulate.rebuild import RebuildTrace, current_trace, scan_point


class RebuildWriter:
    """Pair synchronous binding callbacks and limit detail bytes per environment.

    Write ASCII JSONL below directory/rebuild. Reserve space for an incomplete
    marker; max_bytes smaller than that marker raises ValueError.
    """

    _overflow = '{"truncated":true}\n'

    def __init__(self, directory: Path, *, max_bytes: int = 50 * 1024**2) -> None:
        if max_bytes < len(self._overflow):
            raise ValueError("rebuild trace limit cannot fit the overflow marker")
        self._path = directory / "rebuild" / f"{uuid4().hex}.jsonl"
        self._remaining = max_bytes
        self._origins: dict[int, tuple[ReferenceType[object], str, int]] = {}
        self._token: Token[RebuildTrace | None] | None = None

    def begin(self) -> None:
        """Install an empty trace until finish on the same acquisition thread."""
        self._token = current_trace.set(RebuildTrace() if self._remaining else None)

    def _link(self, trace: RebuildTrace, acquire_id: str) -> None:
        # Link only the same live object; neither a reused address nor equal
        # request bytes prove which preparation the environment actually used.
        for event in trace.events:
            reference = event.pop("reference", None)
            batch = event["batch"]
            if not isinstance(reference, ReferenceType) or not isinstance(batch, int):
                continue
            prepared = reference()
            if event["status"] == "build":
                event["built_by"] = acquire_id
                event["built_batch"] = event["batch"]
                if prepared is not None:
                    if len(self._origins) >= 4096:
                        self._origins = {
                            k: v for k, v in self._origins.items() if v[0]() is not None
                        }
                    if len(self._origins) >= 4096:
                        trace.truncated = True
                    else:
                        self._origins[id(prepared)] = (
                            reference,
                            acquire_id,
                            batch,
                        )
            else:
                origin = self._origins.get(id(prepared))
                if (
                    prepared is not None
                    and origin is not None
                    and origin[0]() is prepared
                ):
                    event["built_by"], event["built_batch"] = origin[1:]
                else:
                    event["built_by"] = None

    def finish(self, acquire_id: str, *, complete: bool) -> None:
        """Restore the previous context; warn on incomplete output, never retry I/O."""
        trace = current_trace.get()
        if self._token is None:
            return
        current_trace.reset(self._token)
        self._token = None
        if trace is None:
            return
        point = scan_point.get()
        try:
            self._link(trace, acquire_id)
            row = dict(
                acquire_id=acquire_id,
                complete=complete,
                run_id=point.run_id if point else None,
                axes=[vars(axis) for axis in point.axes] if point else [],
                events=trace.events,
                truncated=trace.truncated,
            )
            line = json.dumps(row, allow_nan=False, default=lambda _: None) + "\n"
            if len(line) + len(self._overflow) > self._remaining:
                line = self._overflow
                self._remaining = 0
                warnings.warn("Rebuild trace truncated at byte limit", stacklevel=2)
            else:
                self._remaining -= len(line)
            self._path.parent.mkdir(exist_ok=True, parents=True)
            with self._path.open("a", encoding="utf-8") as stream:
                stream.write(line)
        except (OSError, ValueError, TypeError) as exc:
            self._remaining = 0
            warnings.warn(f"Incomplete rebuild trace: {exc}", stacklevel=2)
