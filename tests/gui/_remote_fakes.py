"""In-process scheduler and reply envelopes for GUI RPC tests."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Literal, NotRequired, TypeAlias, TypedDict, TypeVar

_T = TypeVar("_T")


class ErrorReply(TypedDict):
    """Encoded error: code/category, diagnostic message/reason and optional data."""

    code: str
    message: str
    reason: NotRequired[str]
    data: NotRequired[dict[str, object] | None]


class SuccessReply(TypedDict):
    """Successful envelope: id echoes request, ok=True and result is wire data."""

    id: str
    ok: Literal[True]
    result: dict[str, object]


class FailureReply(TypedDict):
    """Failed envelope: id echoes request, ok=False and error explains failure."""

    id: str
    ok: Literal[False]
    error: ErrorReply


RouteReply: TypeAlias = SuccessReply | FailureReply


class ImmediateOwnerScheduler:
    """Run owner-turn callbacks inline; reject foreign-thread calls.

    This scheduler is for synchronous route tests only. Off-owner waits need a
    separately pumped scheduler, not an inline callback on the worker thread.
    """

    def __init__(self) -> None:
        self._owner_id = threading.get_ident()

    def is_owner_thread(self) -> bool:
        """Return whether the caller is this scheduler's constructing thread."""
        return threading.get_ident() == self._owner_id

    def post(self, callback: Callable[[], None]) -> None:
        """Execute callback now on the owner; raise RuntimeError off-owner."""
        if not self.is_owner_thread():
            raise RuntimeError("inline test scheduler requires its owner thread")
        callback()

    def call(self, callback: Callable[[], _T]) -> _T:
        """Return callback's result on the owner; raise RuntimeError off-owner."""
        if not self.is_owner_thread():
            raise RuntimeError("inline test scheduler requires its owner thread")
        return callback()
