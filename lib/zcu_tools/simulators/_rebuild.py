"""Separate bounded JSONL stream for opt-in numerical rebuild diagnostics."""

import json
import warnings
from contextvars import Token
from pathlib import Path
from uuid import uuid4
from weakref import ReferenceType

from zcu_tools.simulate.rebuild import RebuildTrace, current_trace


class RebuildWriter:
    """Pair synchronous binding callbacks and limit detail bytes per environment.

    Write ASCII JSONL below directory/rebuild. A None directory masks an
    outer trace. Reserve 128 bytes for a marker including the acquire ID;
    smaller limits raise ValueError.
    """

    # Room for the binding's UUID and decimal sequence even after the next roll-over.
    _marker_bytes = 128

    def __init__(
        self, directory: Path | None, *, max_bytes: int = 50 * 1024**2
    ) -> None:
        if max_bytes < self._marker_bytes:
            raise ValueError("rebuild trace limit cannot fit the overflow marker")
        self._path = (
            None
            if directory is None
            else directory / "rebuild" / f"{uuid4().hex}.jsonl"
        )
        self._remaining = max_bytes
        self._origins: dict[int, tuple[ReferenceType[object], str, int]] = {}
        self._token: Token[RebuildTrace | None] | None = None

    def begin(self) -> None:
        """Install an empty trace until finish on the same acquisition thread."""
        if self._path is not None and self._remaining:
            self._token = current_trace.set(RebuildTrace())
        elif current_trace.get() is not None:
            self._token = current_trace.set(None)

    def _link(self, trace: RebuildTrace, acquire_id: str) -> None:
        # Link only the same live object; neither a reused address nor equal
        # request bytes prove which preparation the environment actually used.
        for event in trace.events:
            reference = event.pop("reference", None)
            batch = event["batch"]
            if reference is None:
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

    def discard(self) -> None:
        """Restore the outer acquisition without publishing a failed admission."""
        if self._token is not None:
            current_trace.reset(self._token)
            self._token = None

    def finish(self, acquire_id: str, *, complete: bool) -> None:
        """Restore the previous context; warn on incomplete output, never retry I/O."""
        trace = current_trace.get() if self._token is not None else None
        self.discard()
        if trace is None or self._path is None:
            return
        try:
            self._link(trace, acquire_id)
            row = dict(
                acquire_id=acquire_id,
                complete=complete,
                events=trace.events,
                truncated=trace.truncated,
            )
            line = (json.dumps(row, allow_nan=False) + "\n").encode("ascii")
            overflow = len(line) + self._marker_bytes > self._remaining
            if overflow:
                marker = dict(acquire_id=acquire_id, truncated=True)
                line = (json.dumps(marker) + "\n").encode("ascii")
                if len(line) > self._remaining:
                    raise ValueError("acquire_id exceeds reserved marker space")
            self._path.parent.mkdir(exist_ok=True, parents=True)
            with self._path.open("ab") as stream:
                stream.write(line)
            self._remaining = 0 if overflow else self._remaining - len(line)
            if overflow:
                warnings.warn("Rebuild trace truncated at byte limit", stacklevel=2)
        except (OSError, ValueError, TypeError) as exc:
            self._remaining = 0
            warnings.warn(f"Incomplete rebuild trace: {exc}", stacklevel=2)
