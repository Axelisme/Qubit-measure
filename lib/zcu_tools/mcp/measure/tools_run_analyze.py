"""Fixed analysis tools over GUI-owned operations."""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

from zcu_tools.mcp.core.reply import DeferredReply, ToolReply
from zcu_tools.mcp.measure.execution_reply import execution_reply
from zcu_tools.mcp.measure.interaction import handoff_interaction, interact
from zcu_tools.mcp.measure.operation_wait import (
    DEFAULT_WAIT_SECONDS,
    wait_timeout,
    wait_timeout_schema,
)
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

logger = logging.getLogger(__name__)


def tab_analyze(ctx: MeasureToolContext, arguments: dict[str, Any]) -> DeferredReply:
    """Start once, then wait until the analysis is saved and its images are read.

    An interactive analysis replies as soon as it can take commands. When timeout
    seconds pass first, the reply carries current progress and work continues.
    """
    tab = arguments.get("tab")
    stage = arguments.get("stage", "primary")
    params = arguments.get("params", {})
    if not isinstance(tab, str) or not tab:
        raise ValueError("tab must be a non-empty string")
    if stage not in ("primary", "post"):
        raise ValueError("stage must be primary or post")
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    timeout = wait_timeout(arguments.get("timeout", DEFAULT_WAIT_SECONDS))
    method = "tab.analyze" if stage == "primary" else "tab.post_analyze"
    ctx = ctx.bound()
    execution = ctx.session.executions.start(ctx.gui, tab, stage)
    try:
        started = ctx.gui.send_gui_rpc(
            method,
            {"tab_id": tab, "updates": params},
            before_send=execution.admit_start,
        )
        ctx.session.executions.accept_start(execution, started)
    except Exception as exc:
        execution.fail_start(exc)
        logger.exception("Analysis start interrupted; execution receipt retained")
    else:
        if started["interactive"]:
            handoff_interaction(ctx, execution)
    return DeferredReply(lambda: execution_reply(execution.wait(timeout)))


def tab_interact(
    ctx: MeasureToolContext, arguments: dict[str, Any]
) -> ToolReply | DeferredReply:
    """Forward one plugin command or read; retain the GUI's committed state."""
    tab = arguments.get("tab")
    if not isinstance(tab, str) or not tab:
        raise ValueError("tab must be a non-empty string")
    params: dict[str, Any] = {"tab_id": tab}
    if "payload" in arguments:
        payload = arguments["payload"]
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        params["payload"] = payload
    if "timeout" in arguments:
        params["timeout"] = arguments["timeout"]
    return interact(ctx, params)


def build_run_analyze_tools(ctx: MeasureToolContext) -> dict[str, dict[str, Any]]:
    return {
        "tab_interact": {
            "handler": partial(tab_interact, ctx),
            "description": "Interact with the active analysis plugin. Omit payload to read committed state, commands, info and image without changing focus. done waits for original completion or the next recipe handoff within timeout. preview_active marks local preview. Last commit wins; no retry.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tab": {"type": "string"},
                    "payload": {
                        "type": "object",
                        "description": "One plugin action: {command, args}. Use commands from the committed state.",
                    },
                    "timeout": wait_timeout_schema(
                        description="Seconds to wait after done. Default 300 for recipes, 60 for standalone. Zero returns progress."
                    ),
                },
                "required": ["tab"],
            },
        },
        "tab_analyze": {
            "handler": partial(tab_analyze, ctx),
            "description": "Analyze existing tab data; reply when artifacts are saved, with a summary and images. Interactive analysis returns state, commands and tab/op. presentation records source run_id and replaced pane figures, not file overwrites. Post result-read failures retain source-bound recovery; follow the run-measure-gui recovery procedure, not reanalysis.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tab": {"type": "string"},
                    "stage": {
                        "type": "string",
                        "enum": ["primary", "post"],
                        "default": "primary",
                    },
                    "params": {
                        "type": "object",
                        "description": "Named analysis parameter updates in native units. Omit to retain current values.",
                    },
                    "timeout": wait_timeout_schema(
                        default=DEFAULT_WAIT_SECONDS,
                        description="Seconds to wait for saves and images. Timeout leaves work running.",
                    ),
                },
                "required": ["tab"],
            },
        },
    }
