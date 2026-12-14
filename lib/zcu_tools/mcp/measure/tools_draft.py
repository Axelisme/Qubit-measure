"""Fixed MCP tools for the GUI-owned measure drafts."""

from functools import partial

from zcu_tools.gui.app.measure.remote.draft_types import DRAFT_TARGET
from zcu_tools.mcp.core.stdio_server import ToolTable

from .tool_context import MeasureToolContext

_PATH = {
    "type": "array",
    "items": {"type": ["string", "integer"]},
    "description": "Logical field names and original list indexes; [] is the root.",
}
_OP_ACTIONS = {
    "value": {},
    "select": {"type": ["string", "null"]},
    "command": {"type": "string"},
}
_OPS = {
    "type": "array",
    "items": {
        "oneOf": [
            {
                "type": "object",
                "properties": {"path": _PATH, action: schema},
                "required": ["path", action],
                "additionalProperties": False,
            }
            for action, schema in _OP_ACTIONS.items()
        ]
    },
}


def build_draft_tools(ctx: MeasureToolContext) -> ToolTable:
    """Bind fixed tools that forward their arguments once to the live GUI.

    The GUI validates target and operations, owns all draft state, and supplies
    defaults. Returns its reply unchanged; GUI errors propagate without retry.
    """
    target = DRAFT_TARGET.json_schema()
    definitions = target.pop("$defs")
    return {
        name: {
            "handler": partial(ctx.send_gui_rpc, method),
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": {"target": target, **properties},
                "required": required,
                "$defs": definitions,
            },
        }
        for name, method, description, properties, required in (
            (
                "draft_read",
                "draft.read",
                "Read tab cfg or writeback authored input, ordinary values and errors at a logical path. "
                "Only tab cfg adds whole-tab diagnostics. Omit path for root. Allows observers and busy tabs.",
                {"path": _PATH},
                ["target"],
            ),
            (
                "draft_describe",
                "draft.describe",
                "Describe active options, commands and direct children at a tab cfg or writeback path. "
                "Returns same-turn input, value status, local errors, source and readonly facts.",
                {"path": _PATH},
                ["target", "path"],
            ),
            (
                "draft_edit",
                "draft.edit",
                "Edit tab cfg or a writeback item with ordered {path, value}, {path, select}, or "
                "{path, command} ops. Use Spec paths for modules and [] for a parameter value. "
                "Record and arb items are read-only. "
                "Structural rejection preserves the draft. Invalid ordinary values remain editable. "
                "Returns changed and full readiness errors; requires control.",
                {"ops": _OPS},
                ["target", "ops"],
            ),
        )
    }
