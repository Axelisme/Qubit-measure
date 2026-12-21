"""Operation remote method entries."""

from __future__ import annotations

from zcu_tools.gui.remote.method_spec import MethodSpec
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec

from ._params import (
    optional_integer,
    required_integer,
)
from ._registry import AgentMethodPolicy, RemoteMethodEntry, method_entry

METHODS: tuple[RemoteMethodEntry, ...] = (
    method_entry(
        "operation.active",
        "operation:h_operation_active",
        MethodSpec(
            5.0,
            "List every live handle with its tab, kind, origin, description and age.",
            readonly=True,
        ),
        agent=AgentMethodPolicy(exposure="internal"),
    ),
    method_entry(
        "operation.await",
        "operation:h_operation_await",
        MethodSpec(
            5.0,
            "Read at once whether a known operation has ended: reason is completed "
            "or pending. Agents wait with the fixed wait(op) tool, which asks again "
            "until the end. MCP translates "
            "the exposed op handle to a GUI-local operation_id. Unknown or evicted "
            "ids fail; terminal failure and Stop feedback are returned as data. "
            "A failed Run can still retain its data. Read result_state.available "
            "for availability and result_state.stop_requested for accepted stops.",
            (
                required_integer(
                    "operation_id", "GUI-local operation id mapped from an MCP handle"
                ),
            ),
            off_main_thread=True,
            readonly=True,
        ),
        agent=AgentMethodPolicy(exposure="tool", tool_names=("wait",)),
    ),
    method_entry(
        "operation.cancel",
        "operation:h_operation_cancel",
        MethodSpec(
            5.0,
            "Request cancellation of a GUI-local operation by id (MCP exposes "
            "the fixed cancel(op) tool instead of this internal method). A live "
            "handle without a stop hook returns not_cancellable.",
            (required_integer("operation_id", "Known GUI-local operation id"),),
        ),
        agent=AgentMethodPolicy(exposure="internal"),
    ),
    method_entry(
        "operation.cancel_scope",
        "operation:h_operation_cancel_scope",
        MethodSpec(
            5.0,
            "Match and cancel a labeled scope in one active Run; stale handles never target the next Run.",
            (
                required_integer("operation_id", "Exact GUI Run operation id"),
                ParamSpec("scope", JsonType.STRING),
                optional_integer("expected", "Expected positive scope sequence"),
            ),
        ),
        agent=AgentMethodPolicy(exposure="internal"),
    ),
    method_entry(
        "operation.status_scope",
        "operation:h_operation_status_scope",
        MethodSpec(
            5.0,
            "Read this active Run's live_paths; stale/non-Run handles return an empty list.",
            (required_integer("operation_id", "Exact GUI Run operation id"),),
            readonly=True,
        ),
        agent=AgentMethodPolicy(exposure="internal"),
    ),
    method_entry(
        "operation.progress",
        "operation:h_operation_progress",
        MethodSpec(
            5.0,
            "Read one operation's live progress bars by operation_id (run or device "
            "setup alike). active=false/bars=[] when idle; each bar has token, format "
            "(human-readable e.g. 'Rounds 23/100 [0:25<1:15]'), "
            "percent (0-100, null when total unknown), eta_s "
            "(null when unknown), raw n/total. Top-level elapsed_s is the "
            "operation-wide lifetime from the GUI handle registry, or null for "
            "unknown/evicted ids; it is not derived from individual bars. "
            "Agents read progress through wait.",
            (required_integer("operation_id", "Known GUI-local operation id"),),
            readonly=True,
        ),
        agent=AgentMethodPolicy(exposure="internal"),
    ),
)
