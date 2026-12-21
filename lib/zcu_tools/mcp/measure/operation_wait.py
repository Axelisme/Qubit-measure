"""Shared native operation wait; completion policy remains with each caller."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from zcu_tools.mcp.measure.session import GuiConnection, GuiRpcError

MAX_WAIT_SECONDS = 300.0
DEFAULT_WAIT_SECONDS = 60.0
_ASK_INTERVAL_SECONDS = 0.25


def wait_timeout(value: object) -> float:
    """Validate a caller's wait budget before sending any control or GUI call."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= MAX_WAIT_SECONDS
    ):
        raise ValueError("timeout must be between 0 and 300 seconds")
    return float(value)


def wait_timeout_schema(
    *, default: float | None = None, description: str
) -> dict[str, Any]:
    """Describe the same wait budget for tools with different defaults."""
    schema = {
        "type": "number",
        "minimum": 0,
        "maximum": MAX_WAIT_SECONDS,
        "description": description,
    }
    if default is not None:
        schema["default"] = default
    return schema


@dataclass(frozen=True)
class OperationCompletion:
    """One confirmed native terminal outcome, not a cancellation intention.

    status is finished, failed or cancelled from the GUI's completed await reply.
    native retains that detached reply, including diagnostic and feedback fields.
    The caller decides how failure/cancellation affects its continuation.
    """

    status: Literal["finished", "failed", "cancelled"]
    native: Mapping[str, object]


class OperationProgress(TypedDict, total=False):
    """Live progress fields; both are absent when the owner reports inactive."""

    progress: list[dict[str, Any]]
    """The GUI's bar objects, unchanged."""
    eta_s: float
    """Maximum remaining seconds among bars with an ETA; omitted if none."""


def read_operation_progress(
    connection: GuiConnection, handle: int
) -> OperationProgress:
    """Read live progress for an opaque handle on its bound GUI connection.

    Inactive operations return no fields. Connection and RPC errors propagate;
    the query does not wait for completion, reconnect, or cancel the operation.
    """
    reply = connection.read_internal("operation.progress", {}, operation_handle=handle)
    if not reply["active"]:
        return {}
    bars = reply["bars"]
    estimates = [bar["eta_s"] for bar in bars if bar.get("eta_s") is not None]
    progress: OperationProgress = {"progress": bars}
    if estimates:
        progress["eta_s"] = max(estimates)
    return progress


def require_operation_failure_message(message: object) -> str:
    """Return a non-empty operation failure diagnostic unchanged.

    Callers project their accepted operation.await error shape to its message
    before calling this function. A missing, non-string or empty message raises
    ValueError; whitespace is preserved. This validates only the diagnostic,
    not the reply status or error shape, and never supplies a default message.
    """
    if not isinstance(message, str) or not message:
        raise ValueError("failed operation requires a non-empty error message")
    return message


class OperationStillRunningError(Exception):
    """The wait budget ended first; the operation keeps running."""


def await_operation(
    connection: GuiConnection,
    handle: int,
    *,
    pause: Callable[[float], object],
    timeout: float = math.inf,
    before_send: Callable[[], None] | None = None,
) -> OperationCompletion:
    """Ask the GUI every 0.25 s whether handle has ended, and return how it ended.

    Each question holds the connection only until the GUI answers, so other calls
    run in between. pause(seconds) spends the time between questions: it blocks up
    to seconds, may return early to ask again at once, and may send RPCs.
    before_send runs under the RPC lock before each question; it may raise to end
    the wait but must not block or send RPCs, as in GuiConnection.send_gui_rpc.

    At least one question is sent, and a last one once timeout seconds have passed,
    so the wait can outlast timeout by one RPC. If that one still says pending,
    raise OperationStillRunningError without cancelling the operation; the default
    waits until the end. A closed session, connection failures, admission errors and
    malformed replies raise at once, without retry or reconnect.
    """
    deadline = time.monotonic() + timeout
    while True:
        reply = connection.send_gui_rpc(
            "operation.await", {}, operation_handle=handle, before_send=before_send
        )
        completion = _completion(reply)
        if completion is not None:
            return completion
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise OperationStillRunningError(f"operation {handle} is still running")
        pause(min(_ASK_INTERVAL_SECONDS, remaining))


def _completion(reply: Mapping[str, object]) -> OperationCompletion | None:
    """Read one operation.await reply; None means the operation is still running."""
    reason = reply.get("reason")
    if reason == "pending":
        return None
    if reason != "completed":
        raise GuiRpcError("Invalid operation await reply", reason="incompatible_wire")
    status = reply.get("status")
    native = deepcopy(dict(reply))
    if status == "finished":
        return OperationCompletion("finished", native)
    if status == "failed":
        return OperationCompletion("failed", native)
    if status == "cancelled":
        return OperationCompletion("cancelled", native)
    raise GuiRpcError("Invalid operation outcome", reason="incompatible_wire")
