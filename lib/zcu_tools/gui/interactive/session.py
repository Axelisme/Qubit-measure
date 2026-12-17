"""Committed interactive state shared by GUI application owners."""

from __future__ import annotations

import copy
import logging
from collections import deque
from collections.abc import Callable
from typing import Generic, TypeVar

from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.ports import OwnerScheduler

S = TypeVar("S")
_HISTORY_LIMIT = 50
logger = logging.getLogger(__name__)


class Session(Generic[S]):
    """Owner-loop state, detached snapshots, atomic commits and subscriptions.

    State is small; bulk read-only analysis inputs belong to the plugin, outside
    this object. Actions calculate a full replacement before publication.
    """

    def __init__(self, initial: S, owner: OwnerScheduler) -> None:
        """Capture a deepcopy-able seed on owner, with no undo history.

        The scheduler defines the owner thread for all access. Copy failures
        propagate; construction off the owner thread raises RuntimeError.
        """
        self._owner = owner
        self._require_owner()
        self._state = copy.deepcopy(initial)
        self._previous: deque[S] = deque(maxlen=_HISTORY_LIMIT)
        self._future: deque[S] = deque(maxlen=_HISTORY_LIMIT)
        self._listeners: dict[int, Callable[[], None]] = {}
        self._next_listener = 0
        self._closed = False
        self._disposed = False
        self._notifying = False

    def snapshot(self) -> S:
        """Return a detached committed state; valid until the session is disposed."""
        self._require_owner()
        self._require_live()
        return copy.deepcopy(self._state)

    def commit(self, update: Callable[[S], S], *, record_undo: bool = True) -> S:
        """Calculate a complete replacement and publish it before notifying.

        ``update`` receives a detached copy of the latest committed state. If it
        raises, no state or notification changes. The result and caller's input
        never alias the stored state. record_undo=True adds an Undo step (up to
        50) and discards Redo; False preserves both histories. All gates, copying and
        notification rules apply in either mode. Subscriber failures are logged and isolated:
        a successful commit must not appear to the caller as a failed mutation.
        """
        self.ensure_input_open()
        if self._notifying:
            raise RuntimeError("interactive commit during notification")
        candidate = update(copy.deepcopy(self._state))
        self.ensure_input_open()
        replacement = copy.deepcopy(candidate)
        result = copy.deepcopy(replacement)
        if record_undo:
            self._previous.append(self._state)
            self._future.clear()
        self._state = replacement
        self._notify()
        return result

    def can_undo(self) -> bool:
        """Return whether an Undo step is available on the owner loop.

        Closed input returns False; a disposed session or off-owner access fails
        as for snapshot(). This query does not consume history.
        """
        self._require_owner()
        self._require_live()
        return not self._closed and bool(self._previous)

    def clear_history(self) -> None:
        """Clear Undo and Redo without changing the committed state.

        Use when an external change invalidates saved snapshots. Notify
        subscribers as for commit if history was present. Require open input
        on the owner loop and reject writes during notification.
        """
        self.ensure_input_open()
        if self._notifying:
            raise RuntimeError("interactive history change during notification")
        if self._previous or self._future:
            self._previous.clear()
            self._future.clear()
            self._notify()

    def can_redo(self) -> bool:
        """Return whether a Redo step is available, with the same gates as can_undo."""
        self._require_owner()
        self._require_live()
        return not self._closed and bool(self._future)

    def undo(self) -> S:
        """Restore one Undo step, save the current state for Redo and notify once.

        Return a detached state. Raise FailedPreconditionError when no step is
        available or input is closed/disposed. Reject off-owner access and
        writes during notification. Subscriber failures are logged and isolated.
        """
        return self._restore(self._previous, self._future, "undo")

    def redo(self) -> S:
        """Restore one Redo step, save the current state for Undo and notify once.

        Return a detached state, with the same gates and failure rules as undo().
        """
        return self._restore(self._future, self._previous, "redo")

    def _restore(self, source: deque[S], destination: deque[S], operation: str) -> S:
        self.ensure_input_open()
        if self._notifying:
            raise RuntimeError(f"interactive {operation} during notification")
        if not source:
            raise FailedPreconditionError(f"interactive {operation} history is empty")
        result = copy.deepcopy(source[-1])
        destination.append(self._state)
        self._state = source.pop()
        self._notify()
        return result

    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a notification; returned cleanup handle is idempotent."""
        self.ensure_input_open()
        if not callable(callback):
            raise TypeError("interactive subscriber must be callable")
        key = self._next_listener
        self._next_listener += 1
        self._listeners[key] = callback

        def unsubscribe() -> None:
            self._require_owner()
            self._listeners.pop(key, None)

        return unsubscribe

    def ensure_input_open(self) -> None:
        """Reject all new action dispatch after terminal, including async actions."""
        self._require_owner()
        self._require_live()
        if self._closed:
            raise FailedPreconditionError("interactive input is closed")

    def close_input(self) -> None:
        """Terminal gate: keep the last committed snapshot for result construction."""
        self._require_owner()
        self._closed = True
        self._previous.clear()
        self._future.clear()

    def dispose(self) -> None:
        """Drop subscriptions and reject future reads/writes after terminal cleanup."""
        self._require_owner()
        self._closed = True
        self._disposed = True
        self._listeners.clear()
        self._previous.clear()
        self._future.clear()

    def _notify(self) -> None:
        self._notifying = True
        try:
            for key in tuple(self._listeners):
                if self._disposed:
                    break
                callback = self._listeners.get(key)
                if callback is not None:
                    try:
                        callback()
                    except Exception:
                        logger.exception("interactive state subscriber failed")
        finally:
            self._notifying = False

    def _require_live(self) -> None:
        if self._disposed:
            raise FailedPreconditionError("interactive session is disposed")

    def _require_owner(self) -> None:
        if not self._owner.is_owner_thread():
            raise RuntimeError("interactive session access must run on the owner loop")
