"""Per-call MCP results with inline PNG content, independent of file lifetimes."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PngImage:
    """PNG bytes owned by this reply; no file access or cleanup responsibility."""

    data: bytes


@dataclass(frozen=True)
class ToolReply:
    """JSON-compatible structured data followed by this call's ordered images."""

    data: dict[str, Any]
    images: tuple[PngImage, ...] = ()
    is_error: bool = False


@dataclass(frozen=True)
class DeferredReply:
    """A call whose actions are done and whose reply still waits for work to end.

    A handler returns this to free the stdio loop for the next request. The loop
    calls finish once on another thread; it may block until the work ends or the
    caller's wait budget is spent, then returns what the handler would have
    returned, or raises as the handler would. finish must not return another
    DeferredReply.
    """

    finish: Callable[[], ToolReply | dict[str, Any] | str]
