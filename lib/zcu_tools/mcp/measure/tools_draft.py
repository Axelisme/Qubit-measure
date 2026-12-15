"""Fixed MCP tools for the GUI-owned measure drafts."""

from functools import partial

from pydantic import TypeAdapter

from zcu_tools.gui.app.measure.remote.draft_types import (
    DRAFT_PATH,
    DRAFT_TARGET,
    DraftWireOp,
)
from zcu_tools.mcp.core.stdio_server import ToolTable

from .tool_context import MeasureToolContext

# References inside a tool's parameters resolve against the inputSchema root.
DRAFT_OPS_SCHEMA = TypeAdapter(list[DraftWireOp]).json_schema()
DRAFT_OPS_DEFS = DRAFT_OPS_SCHEMA.pop("$defs")


def build_draft_tools(ctx: MeasureToolContext) -> ToolTable:
    """Bind fixed tools that forward their arguments once to the live GUI.

    The GUI validates target and operations, owns all draft state, and supplies
    defaults. Returns its reply unchanged; GUI errors propagate without retry.
    """
    target = DRAFT_TARGET.json_schema()
    definitions = target.pop("$defs")
    path = DRAFT_PATH.json_schema()
    return {
        name: {
            "handler": partial(ctx.send_gui_rpc, method),
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": {"target": target, **properties},
                "required": required,
                "$defs": definitions | extra_defs,
            },
        }
        for name, method, description, properties, required, extra_defs in (
            (
                "draft_read",
                "draft.read",
                "Read authored input, ordinary values and errors for a tab, workflow or writeback draft. "
                "Only tab cfg has diagnostics. Omit path for the root. Allows observers and busy drafts.",
                {"path": path},
                ["target"],
                {},
            ),
            (
                "draft_describe",
                "draft.describe",
                "Describe active options, commands and direct children at a logical draft path. "
                "Returns same-turn input, value status, local errors, source and readonly facts.",
                {"path": path},
                ["target", "path"],
                {},
            ),
            (
                "draft_edit",
                "draft.edit",
                "Edit a tab, workflow or writeback draft with ordered {path, value}, {path, select}, or "
                "{path, command} ops. For writeback, use Spec paths for modules and [] for parameters. "
                "Record and arb items are read-only. "
                "Structural rejection preserves the draft. Invalid ordinary values remain editable. "
                "Returns changed and full errors; requires control.",
                {"ops": DRAFT_OPS_SCHEMA},
                ["target", "ops"],
                DRAFT_OPS_DEFS,
            ),
        )
    }
