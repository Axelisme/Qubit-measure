"""Standalone writeback tool; answering a recipe never happens here."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from functools import partial

from zcu_tools.mcp.core.stdio_server import ToolTable
from zcu_tools.mcp.measure.recipe_writeback import send_writeback
from zcu_tools.mcp.measure.tool_context import MeasureToolContext


def apply_writeback(
    ctx: MeasureToolContext, arguments: Mapping[str, object]
) -> dict[str, object]:
    """Write current drafts for arguments['tab'], restricted by stage and items.

    Other keys, an empty tab and a stage other than primary, post or null raise
    ValueError before GUI access. The GUI chooses items by target_name and refuses
    unknown, repeated or ambiguous names. Return its receipt; errors follow
    send_writeback. This never answers a waiting recipe.
    """
    if arguments.keys() - {"tab", "stage", "items"}:
        raise ValueError("apply_writeback only takes tab, stage and items")
    tab = arguments.get("tab")
    if not isinstance(tab, str) or not tab:
        raise ValueError("tab must be a non-empty string")
    chosen: dict[str, object] = {}
    if (items := arguments.get("items")) is not None:
        chosen["names"] = items
    stage = arguments.get("stage")
    if stage == "primary":
        chosen["subtab_id"] = "analysis"
    elif stage == "post":
        chosen["subtab_id"] = "post_analysis"
    elif stage is not None:
        raise ValueError("stage must be primary, post or null")
    return asdict(send_writeback(ctx, tab, chosen))


def build_writeback_tools(ctx: MeasureToolContext) -> ToolTable:
    """Bind standalone apply_writeback to ctx without accessing the GUI."""
    return {
        "apply_writeback": {
            "handler": partial(apply_writeback, ctx),
            "description": (
                "Write current drafts once, chosen by stage and target_name. Omit stage for "
                "Primary then Post; omit items for all; [] writes none. Ignores checkboxes. "
                "A refusal is an error and writes nothing. Returns status completed or "
                "failed, confirmed items with value and destination, and error; no retry or "
                "rollback. After a timeout compare tab.writeback_preview before resending. "
                "Never answers a recipe."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tab": {"type": "string", "minLength": 1},
                    "stage": {
                        "type": ["string", "null"],
                        "enum": ["primary", "post", None],
                        "description": "Restrict targets to this stage. Omitted/null selects both; shared names are ambiguous.",
                    },
                    "items": {
                        "type": ["array", "null"],
                        "items": {"type": "string", "minLength": 1},
                        "description": "Stable target_name values within stage scope. Omitted/null selects all; [] writes none.",
                    },
                },
                "required": ["tab"],
                "additionalProperties": False,
            },
        }
    }
