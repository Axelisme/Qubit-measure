"""Fixed operation tools over the GUI-owned operation and session state."""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from functools import partial
from typing import Any

from zcu_tools.experiment.scope import parse_cancel_scope
from zcu_tools.mcp.core.reply import DeferredReply, ToolReply
from zcu_tools.mcp.measure.analysis_execution import AnalysisExecution
from zcu_tools.mcp.measure.execution_reply import (
    ReplyDetail,
    execution_reply,
    project_control,
    project_execution,
)
from zcu_tools.mcp.measure.operation_wait import (
    DEFAULT_WAIT_SECONDS,
    OperationStillRunningError,
    await_operation,
    read_operation_progress,
    require_operation_failure_message,
    wait_timeout,
    wait_timeout_schema,
)
from zcu_tools.mcp.measure.script_recipe_execution import (
    SCRIPT_TERMINAL,
    ScriptRecipeExecution,
    ScriptRecipeSnapshot,
)
from zcu_tools.mcp.measure.tool_context import MeasureToolContext
from zcu_tools.mcp.measure.tools_workflow import cancel_workflow


def _execution_status(
    ctx: MeasureToolContext, key: str, detail: ReplyDetail
) -> dict[str, Any]:
    """Project a local recipe or standalone execution without reconnecting."""
    if key.startswith("recipe-"):
        execution = ctx.session.recipes.get(key)
        snapshot = asdict(execution.snapshot())
        return {
            **project_execution(snapshot, detail=detail),
            "live_paths": execution.live_paths(),
            **(execution.run_progress() if snapshot["status"] == "running" else {}),
        }
    return project_execution(
        asdict(ctx.session.executions.get(key).snapshot()),
        detail=detail,
    )


def _recent_terminal_recipes(
    snapshots: tuple[ScriptRecipeSnapshot, ...],
) -> list[ScriptRecipeSnapshot]:
    return sorted(
        (item for item in snapshots if item.finished_at is not None),
        key=lambda item: item.finished_at or "",
        reverse=True,
    )[:10]


def status(
    ctx: MeasureToolContext, arguments: dict[str, Any]
) -> dict[str, Any] | ToolReply:
    """Read execution or global status and attach PNGs on first question delivery."""
    data = _status_data(ctx, arguments)
    executions = [data] if "execution" in arguments else data["executions"]
    images = tuple(
        image
        for item in executions
        if (question := item.get("pending_question")) is not None
        for image in ctx.session.recipes.get(item["execution"]).take_question_images(
            question["request_id"]
        )
    )
    return ToolReply(data, images) if images else data


def _status_data(ctx: MeasureToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
    """Read one execution, or GUI orientation with installed point file versions.

    With no execution argument, files mirrors entry.info: ordered parameters,
    library and aliases records with absolute paths and installed SHA-256
    revisions. Missing aliases uses null. An open entry with no selected point
    reports the global files. With no open entry, files is []. This query does
    not read point files or implicitly refresh them. ``soc.connected`` reports
    whether a board is installed, without reading its configuration. ``running``
    reports every live GUI operation with its origin, description and age.
    """
    detail = arguments.get("detail", "summary")
    if detail not in ("summary", "full"):
        raise ValueError("detail must be summary or full")
    if detail == "full" and "execution" not in arguments:
        raise ValueError("detail=full requires execution")
    if "execution" in arguments:
        return _execution_status(ctx, _execution_id(arguments), detail)
    session = ctx.gui
    has_project = bool(session.read_internal("state.has_project", {})["value"])
    has_context = bool(session.read_internal("state.has_active_context", {})["value"])
    has_soc = bool(session.read_internal("state.has_soc", {})["value"])

    entry_info = (
        session.read_internal("entry.info", {})
        if has_project
        else {"entry": None, "files": []}
    )
    entry = entry_info["entry"]

    tabs = [
        {
            "tab": tab["tab_id"],
            "experiment": tab["adapter_name"],
            "running": bool(tab["interaction"]["is_running"]),
        }
        for tab in session.read_internal("tab.snapshot", {})["tabs"]
    ]
    missing = [
        name
        for name, present in (
            ("entry", has_project),
            ("active_context", has_context),
            ("soc", has_soc),
            ("tab", bool(tabs)),
        )
        if not present
    ]
    analysis_snapshots = ctx.session.executions.snapshots()
    recipe_snapshots = ctx.session.recipes.snapshots()
    live_executions = [
        asdict(item) for item in analysis_snapshots if item.phase != "terminal"
    ] + [
        {
            **asdict(item),
            "live_paths": ctx.session.recipes.get(item.execution).live_paths(),
        }
        for item in recipe_snapshots
        if item.status not in SCRIPT_TERMINAL
    ]
    return {
        "entry": entry,
        "files": entry_info["files"],
        "soc": {"connected": has_soc},
        "context": {"active": session.read_internal("context.active", {})["label"]},
        "devices": session.read_internal("device.list", {})["devices"],
        "ready": {"can_run": not missing, "missing": missing},
        "tabs": tabs,
        "executions": [
            {
                **project_execution(item),
                **({"live_paths": item["live_paths"]} if "live_paths" in item else {}),
            }
            for item in live_executions
        ],
        "recent_terminal_executions": [
            {
                "execution": item.execution,
                "recipe": item.recipe,
                "path": item.path,
                "status": item.status,
                "finished_at": item.finished_at,
            }
            for item in _recent_terminal_recipes(recipe_snapshots)
        ],
        "terminal_count": len(analysis_snapshots)
        + len(recipe_snapshots)
        - len(live_executions),
        "running": [
            {**operation, "op": session.expose_operation(operation["op"])}
            for operation in session.read_internal("operation.active", {})["operations"]
        ],
    }


def _operation_id(arguments: dict[str, Any]) -> int:
    op = arguments.get("op")
    if isinstance(op, bool) or not isinstance(op, int) or op <= 0:
        raise ValueError("op must be a positive integer")
    return op


def _execution_id(arguments: dict[str, Any]) -> str:
    execution = arguments["execution"]
    if not isinstance(execution, str) or not execution:
        raise ValueError("execution must be a non-empty string")
    return execution


def _wait_tool(ctx: MeasureToolContext, arguments: dict[str, Any]) -> DeferredReply:
    """Wait on exactly one operation or execution; timeout does not cancel it."""
    if ("op" in arguments) == ("execution" in arguments):
        raise ValueError("provide exactly one of op or execution")
    timeout = wait_timeout(arguments.get("timeout", DEFAULT_WAIT_SECONDS))
    if "op" in arguments:
        op = _operation_id(arguments)
        bound = ctx.bound()
        return DeferredReply(lambda: wait_operation(bound, op, timeout))
    key = _execution_id(arguments)
    if key.startswith("recipe-"):
        recipe = ctx.session.recipes.get(key)
        return DeferredReply(lambda: _wait_recipe(recipe, timeout))
    analysis = ctx.session.executions.get(key)
    return DeferredReply(lambda: _wait_analysis(analysis, timeout))


def _wait_recipe(recipe: ScriptRecipeExecution, timeout: float) -> ToolReply:
    waited = recipe.wait(timeout)
    reply = execution_reply(waited)
    if waited.data["status"] == "running":
        reply.data.update(recipe.observed_run_progress())
    return _flag_only_failed_handoff(waited, reply)


def _wait_analysis(analysis: AnalysisExecution, timeout: float) -> ToolReply:
    start = time.monotonic()
    waited = analysis.wait(timeout)
    reply = execution_reply(waited)
    reply.data["elapsed_s"] = max(0.0, time.monotonic() - start)
    return _flag_only_failed_handoff(waited, reply)


def _flag_only_failed_handoff(waited: ToolReply, reply: ToolReply) -> ToolReply:
    # Accepted failures remain outcome data; interactive delivery errors
    # still flag the failed handoff without rewriting the native outcome.
    return replace(
        reply, is_error=waited.is_error and waited.data["status"] == "interactive"
    )


def wait_operation(ctx: MeasureToolContext, op: int, timeout: float) -> dict[str, Any]:
    """Block until a GUI operation ends or timeout seconds pass, then report it.

    ctx's GUI is fixed on entry; other calls can use its connection meanwhile.
    The last question to the GUI can outlast timeout by one RPC.
    Closing the session ends the wait with a session_closed GuiRpcError.
    A running reply adds current progress and leaves the operation running.
    This does not wait for a downstream analysis completion.

    A Run's stop request does not determine its terminal status. A completed
    measurement can remain available in the tab after a failed outcome. Read
    result_state for availability and stop_requested. A completed failed wire
    reply must contain an error object with a non-empty message;
    malformed failures raise ValueError before returning any outcome data.
    """
    gui = ctx.gui
    start = time.monotonic()
    try:
        completion = await_operation(gui, op, pause=ctx.session.pause, timeout=timeout)
    except OperationStillRunningError:
        return {
            "elapsed_s": max(0.0, time.monotonic() - start),
            "status": "running",
            **read_operation_progress(gui, op),
        }
    native = completion.native
    if completion.status == "failed":
        error = native.get("error")
        message = error.get("message") if isinstance(error, dict) else None
        require_operation_failure_message(message)
    return {
        "elapsed_s": max(0.0, time.monotonic() - start),
        "status": completion.status,
        **{key: native[key] for key in ("error", "feedback") if key in native},
    }


def cancel(
    ctx: MeasureToolContext, arguments: dict[str, Any]
) -> dict[str, Any] | ToolReply:
    """Cancel exactly one execution, native workflow run, or GUI operation."""
    if sum(key in arguments for key in ("op", "execution", "run_id")) != 1:
        raise ValueError("provide exactly one of op, execution or run_id")
    scope = arguments.get("scope", "script")
    expected = arguments.get("expected")
    label, sequence = parse_cancel_scope(scope, expected)
    if "run_id" in arguments:
        run_id = arguments["run_id"]
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a nonempty string")
        return cancel_workflow(
            ctx,
            {
                key: value
                for key, value in arguments.items()
                if key in {"run_id", "scope", "expected"}
            },
        )
    target_op = None
    if "execution" in arguments:
        key = _execution_id(arguments)
        execution = (
            ctx.session.recipes.get(key)
            if key.startswith("recipe-")
            else ctx.session.executions.get(key)
        )
    else:
        op = _operation_id(arguments)
        if label in {"schedule", "acquire"} or "/" in label:
            target_op = op
        execution = ctx.session.recipes.for_op(op) or ctx.session.executions.for_op(op)
    if execution is not None:
        if isinstance(execution, ScriptRecipeExecution):
            reply = execution.cancel(
                scope=scope if "scope" in arguments else "recipe",
                expected=expected,
                op=target_op,
            )
        elif label != "script" or sequence is not None:
            raise ValueError("scoped cancellation requires a recipe or workflow")
        else:
            reply = execution.cancel()
        return ToolReply(project_control(reply.data), is_error=reply.is_error)
    if label != "script" or sequence is not None:
        raise ValueError("scoped cancellation requires a recipe or workflow")
    op = _operation_id(arguments)
    ctx = ctx.bound()
    response = ctx.gui.read_internal("operation.cancel", {}, operation_handle=op)
    return {"op": op, "status": response["status"]}


def build_operation_tools(ctx: MeasureToolContext) -> dict[str, dict[str, Any]]:
    return {
        "status": {
            "handler": partial(status, ctx),
            "description": "Read execution progress/evidence or GUI status. First writeback question includes PNGs. running lists all live GUI ops with tab, kind, by (user/agent/system), doing (display text) and elapsed_s. Also lists executions and recent terminal recipes. soc.connected reports board presence. ready.can_run checks environment; use draft_read for Form validity. files shows installed versions without refresh.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "execution": {"type": "string", "minLength": 1},
                    "detail": {
                        "type": "string",
                        "enum": ["summary", "full"],
                        "default": "summary",
                        "description": "full adds captured evidence, also for finished executions.",
                    },
                },
                "anyOf": [
                    {"required": ["execution"]},
                    {"properties": {"detail": {"enum": ["summary"]}}},
                ],
            },
        },
        "wait": {
            "handler": partial(_wait_tool, ctx),
            "description": "Wait for a GUI operation or full execution continuation. A failed Run may retain measurement data; read the tab snapshot for availability. Timeout stops waiting, not work. Calls sent in parallel do not wait for this one. Execution replies may attach images; artifacts retains native Save reports.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "op": {"type": "integer"},
                    "execution": {"type": "string", "minLength": 1},
                    "timeout": wait_timeout_schema(
                        default=DEFAULT_WAIT_SECONDS,
                        description="Seconds to wait before returning current status. Timeout leaves work running.",
                    ),
                },
                "oneOf": [
                    {"required": ["op"], "not": {"required": ["execution"]}},
                    {"required": ["execution"], "not": {"required": ["op"]}},
                ],
            },
        },
        "cancel": {
            "handler": partial(cancel, ctx),
            "description": "Ask an execution, workflow run_id or GUI op to stop. A live op without a stop hook returns not_cancellable. Omit scope for root; select kind, kind#N, operation:name or exact live_paths path. Ambiguity returns candidates. Recipe run needs active tab.run. Receipt is not completion.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "op": {"type": "integer"},
                    "execution": {"type": "string", "minLength": 1},
                    "run_id": {"type": "string", "minLength": 1},
                    "scope": {"type": "string"},
                    "expected": {"type": "integer", "minimum": 1},
                },
                "oneOf": [
                    {
                        "required": ["op"],
                        "not": {
                            "anyOf": [
                                {"required": ["execution"]},
                                {"required": ["run_id"]},
                            ]
                        },
                    },
                    {
                        "required": ["execution"],
                        "not": {
                            "anyOf": [{"required": ["op"]}, {"required": ["run_id"]}]
                        },
                    },
                    {
                        "required": ["run_id"],
                        "not": {
                            "anyOf": [{"required": ["op"]}, {"required": ["execution"]}]
                        },
                    },
                ],
            },
        },
    }
