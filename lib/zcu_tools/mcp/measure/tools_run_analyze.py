"""Fixed analysis tools over GUI-owned operations."""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

from zcu_tools.mcp.core.reply import DeferredReply
from zcu_tools.mcp.measure.execution_reply import execution_reply
from zcu_tools.mcp.measure.operation_wait import (
    DEFAULT_WAIT_SECONDS,
    wait_timeout,
    wait_timeout_schema,
)
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

logger = logging.getLogger(__name__)


def tab_analyze(ctx: MeasureToolContext, arguments: dict[str, Any]) -> DeferredReply:
    """Start once, then wait until the analysis is saved and its images are read.

    When timeout seconds pass first, the reply carries current progress and work
    continues.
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
    return DeferredReply(lambda: execution_reply(execution.wait(timeout)))


def build_run_analyze_tools(ctx: MeasureToolContext) -> dict[str, dict[str, Any]]:
    return {
        "tab_analyze": {
            "handler": partial(tab_analyze, ctx),
            "description": "Analyze existing tab data; reply when artifacts are saved, with a summary and images. presentation records source run_id and replaced pane figures, not file overwrites. Post result-read failures retain source-bound recovery; follow the run-measure-gui recovery procedure, not reanalysis.",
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
