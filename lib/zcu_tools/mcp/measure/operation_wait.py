"""Shared native operation wait; completion policy remains with each caller."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from threading import Condition, Event
from typing import Any, Literal, TypedDict

from zcu_tools.mcp.measure.session import GuiConnection, GuiRpcError

MAX_WAIT_SECONDS = 300.0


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


def await_operation(
    connection: GuiConnection,
    handle: int,
    *,
    closed: Event,
    condition: Condition,
    before_send: Callable[[], None] | None = None,
) -> OperationCompletion:
    """Await handle on its fixed connection in the current worker; never replay.

    handle is an opaque session operation handle. closed belongs to the owning
    MCP session. Its owner sets it and notifies condition when closing. The
    condition also lets control requests wake the paced wait between GUI calls.
    before_send is a nonblocking admission callback under the RPC lock; it may
    raise but must not send RPCs, as in GuiConnection.send_gui_rpc.

    Use native operation.await with a 0.25-second GUI wait and 2.25-second
    transport deadline. Timeout continues observation; only a
    completed reply with a terminal status returns. Close, connection failures,
    admission errors and malformed replies raise without retry or reconnect.
    """

    def admit() -> None:
        if closed.is_set():
            raise GuiRpcError("MCP session is closed", reason="session_closed")
        if before_send is not None:
            before_send()

    while True:
        began = time.monotonic()
        reply: Mapping[str, object] = connection.send_gui_rpc(
            "operation.await",
            {"timeout": 0.25},
            2.25,
            operation_handle=handle,
            before_send=admit,
        )
        reason = reply.get("reason")
        if reason == "completed":
            status = reply.get("status")
            native = deepcopy(dict(reply))
            if status == "finished":
                return OperationCompletion("finished", native)
            if status == "failed":
                return OperationCompletion("failed", native)
            if status == "cancelled":
                return OperationCompletion("cancelled", native)
            raise GuiRpcError("Invalid operation outcome", reason="incompatible_wire")
        if reason != "timeout":
            raise GuiRpcError(
                "Invalid operation await reply", reason="incompatible_wire"
            )
        # Pace immediate timeouts without holding the RPC lock. Owner control
        # notifications interrupt this wait; close is checked before next send.
        with condition:
            if not closed.is_set():
                condition.wait(max(0.0, 0.25 - (time.monotonic() - began)))
