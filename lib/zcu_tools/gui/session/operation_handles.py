"""OperationHandles — every operation the session started, addressed by token.

An operation is a state that ends once: it runs until ``settle`` records how it
ended, and that end never changes. Any number of threads may read or wait for it.
How the work runs (OperationRunner) and which hardware it holds (OperationGate)
are decided elsewhere under the same token; see ADR-0066.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from zcu_tools.gui.event_bus import EventOrigin, OriginKind

logger = logging.getLogger(__name__)

# Sentinel for "the background work produced no result value" (distinct from a
# real ``None`` result). Lives here (session-core, Qt-free) so OperationRunner /
# run-policy terminal interpretation can compare against it without importing a
# runtime-specific executor adapter.
NO_RESULT: Any = object()

# Ended operations stay readable for late readers; past this the oldest is dropped.
_ENDED_LIMIT = 32

# Asks the work to stop, without waiting for it (e.g. ``stop_event.set``).
CancelHook = Callable[[], None]


@dataclass(frozen=True)
class OperationOutcome:
    """How an operation ended, without its result.

    status is finished, failed or cancelled. error is the failure message;
    from_exception sets it to repr(error), including the exception type when its
    message is empty. Other callers supply their own reason string. Failed
    outcomes require a non-empty error message and raise ValueError otherwise.
    None is allowed for other statuses. Run results and SoC handles are read from
    their own owners, not from here.
    """

    status: Literal["finished", "failed", "cancelled"]
    error: str | None = None

    def __post_init__(self) -> None:
        """Reject a failed outcome without a non-empty diagnostic string."""
        if self.status == "failed" and not self.error:
            raise ValueError("failed operation requires a non-empty error message")

    @classmethod
    def from_exception(cls, error: BaseException) -> OperationOutcome:
        """Return a failed outcome whose message is repr(error).

        Pass the original operation exception, including KeyboardInterrupt.
        This conversion does not classify the exception or change its traceback.
        """
        return cls("failed", repr(error))


@dataclass(frozen=True, slots=True)
class ActiveOperation:
    """Live handle and display metadata, sampled on the owner thread.

    op is the wait/cancel token; tab is its tab ID, if any. kind is the
    caller's operation category and by is the captured frontend or system
    origin. doing is display text only; elapsed_s is the age in seconds,
    rounded to 0.01 s.
    """

    op: int
    tab: str | None
    kind: str
    by: OriginKind
    doing: str
    elapsed_s: float


@dataclass
class _Operation:
    origin: EventOrigin
    kind: str
    note: str
    tab: str | None
    cancel_hook: CancelHook | None
    started_at: float
    ended_at: float | None = None
    end: Future[OperationOutcome] = field(default_factory=Future)


class OperationHandles:
    """Start, end, cancel and watch operations by token.

    create, settle, cancel, cancel_all, active_operations and live_count run on
    the owner thread. outcome, wait, event_origin and elapsed_seconds work from
    any thread. The last 32 ended operations stay readable; a token that is older
    or was never created raises KeyError, except in elapsed_seconds.
    """

    def __init__(self) -> None:
        self._next_token = 1
        self._operations: dict[int, _Operation] = {}
        # Tokens of ended operations, oldest first.
        self._ended: deque[int] = deque()

    def create(
        self,
        cancel_hook: CancelHook | None = None,
        *,
        origin: EventOrigin,
        kind: str,
        note: str,
        tab: str | None = None,
    ) -> int:
        """Start tracking one operation and return its token.

        Record the initiating origin, category, nonblank display note and
        owning tab ID (or None). A blank note raises ValueError.
        cancel_hook asks the work to stop; it may settle the operation itself.
        None means the operation cannot be cancelled.
        """
        if not note.strip():
            raise ValueError("operation note must not be blank")
        token = self._next_token
        self._next_token += 1
        self._operations[token] = _Operation(
            origin=origin,
            kind=kind,
            note=note,
            tab=tab,
            cancel_hook=cancel_hook,
            started_at=time.monotonic(),
        )
        logger.debug("operation create: token=%d", token)
        return token

    def settle(self, token: int, outcome: OperationOutcome) -> None:
        """End the operation, release its cancel hook and wake every waiter.

        A second call changes nothing.
        """
        operation = self._operation(token)
        if operation.end.done():
            return
        if outcome.status == "finished":
            logger.info("operation settle: token=%d status=%s", token, outcome.status)
        else:
            logger.warning(
                "operation settle: token=%d status=%s error=%s",
                token,
                outcome.status,
                outcome.error,
            )
        # An ended operation stays readable; its hook may hold a whole Run's figures.
        operation.cancel_hook = None
        operation.ended_at = time.monotonic()
        operation.end.set_result(outcome)
        self._ended.append(token)
        if len(self._ended) > _ENDED_LIMIT:
            del self._operations[self._ended.popleft()]

    def cancel(self, token: int) -> bool:
        """Ask a running operation to stop, without waiting for it.

        Return False when it already ended or cannot be cancelled. True means the
        request was made; the work still decides how it ends. A failing hook is
        logged, not raised.
        """
        return self._ask_to_stop(token, self._operation(token))

    def cancel_all(self) -> list[int]:
        """Ask every running operation to stop; return the tokens that were running.

        The list includes operations that cannot be cancelled.
        """
        # Keep the operations, not only tokens: a hook may end so many others that
        # a later token is already dropped.
        running = [
            (token, operation)
            for token, operation in self._operations.items()
            if not operation.end.done()
        ]
        logger.info("operation cancel_all: %d live ops", len(running))
        for token, operation in running:
            self._ask_to_stop(token, operation)
        return [token for token, _ in running]

    def outcome(self, token: int) -> OperationOutcome | None:
        """Return how the operation ended, or None while it runs. Never blocks."""
        end = self._operation(token).end
        return end.result() if end.done() else None

    def wait(self, token: int) -> OperationOutcome:
        """Block until the operation ends and return how.

        For worker threads only: the owner thread ends operations, so waiting
        there for a running one never returns.
        """
        return self._operation(token).end.result()

    def event_origin(self, token: int) -> EventOrigin:
        """Return who started the operation, labelled with its token."""
        return replace(self._operation(token).origin, operation_id=str(token))

    def elapsed_seconds(self, token: int) -> float | None:
        """Seconds since the start, fixed once it ends. None for an unknown token."""
        operation = self._operations.get(token)
        if operation is None:
            return None
        end = time.monotonic() if operation.ended_at is None else operation.ended_at
        return end - operation.started_at

    def active_operations(self) -> tuple[ActiveOperation, ...]:
        """List every running operation in opening order."""
        now = time.monotonic()
        return tuple(
            ActiveOperation(
                token,
                operation.tab,
                operation.kind,
                operation.origin.kind,
                operation.note,
                round(now - operation.started_at, 2),
            )
            for token, operation in self._operations.items()
            if not operation.end.done()
        )

    def live_count(self) -> int:
        """Count the running operations."""
        return len(self.active_operations())

    def _ask_to_stop(self, token: int, operation: _Operation) -> bool:
        if operation.end.done() or operation.cancel_hook is None:
            return False
        logger.info("operation cancel: token=%d", token)
        try:
            operation.cancel_hook()
        except Exception:
            logger.exception("operation cancel hook failed")
        return True

    def _operation(self, token: int) -> _Operation:
        operation = self._operations.get(token)
        if operation is None:
            raise KeyError(f"unknown or evicted operation token: {token}")
        return operation
