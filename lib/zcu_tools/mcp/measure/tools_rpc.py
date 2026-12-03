"""Fixed RPC and named-window tools backed by the live GUI catalog."""

from __future__ import annotations

from functools import partial
from typing import Any

from zcu_tools.mcp.core.images import png_rpc_reply
from zcu_tools.mcp.core.reply import ToolReply
from zcu_tools.mcp.measure.session import CatalogEntry, GuiRpcError
from zcu_tools.mcp.measure.tool_context import MeasureToolContext


def _entry(ctx: MeasureToolContext, name: object) -> CatalogEntry:
    catalog = ctx.gui.catalog
    if not isinstance(name, str) or name not in catalog:
        raise GuiRpcError(f"unknown GUI method {name!r}", reason="unknown_method")
    return catalog[name]


def rpc_list(ctx: MeasureToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
    catalog = ctx.gui.catalog
    domain = arguments.get("domain")
    if domain is not None and not isinstance(domain, str):
        raise ValueError("domain must be a string")
    return {
        "methods": [
            {
                "method": entry["method"],
                "description": entry["description"].split(".", 1)[0],
                "tool_names": entry["tool_names"],
            }
            for entry in catalog.values()
            if domain is None or entry["method"].split(".", 1)[0] == domain
        ]
    }


def rpc_describe(ctx: MeasureToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
    return dict(_entry(ctx, arguments.get("method")))


def rpc_call(ctx: MeasureToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
    ctx = ctx.bound()
    entry = _entry(ctx, arguments.get("method"))
    params = arguments.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    return ctx.gui.send_gui_rpc(entry["method"], params)


def _dialog_screenshot(ctx: MeasureToolContext, arguments: dict[str, Any]) -> ToolReply:
    ctx = ctx.bound()
    return png_rpc_reply(ctx.send_gui_rpc("view.dialog_screenshot", arguments))


RPC_TOOLS: dict[str, dict[str, Any]] = {
    "dialog_screenshot": {
        "handler": _dialog_screenshot,
        "description": (
            "Capture a named Measure window without opening or focusing it. "
            "Requires the control holder and an open, visible, non-minimized window. "
            "An unknown name, missing Qt view, or failed capture returns an error. "
            "Success returns one inline PNG and text metadata {name, bytes}, "
            "where bytes is the PNG byte count. No file is written."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "Open, visible, non-minimized window. "
                        "See rpc_describe for view.dialog_screenshot."
                    ),
                }
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    "rpc_list": {
        "handler": rpc_list,
        "description": "List public live GUI wire methods, optionally by domain. Tool names identify available higher-level helpers.",
        "inputSchema": {"type": "object", "properties": {"domain": {"type": "string"}}},
    },
    "rpc_describe": {
        "handler": rpc_describe,
        "description": "Describe a public live GUI method, its parameter schema and available tool helpers.",
        "inputSchema": {
            "type": "object",
            "properties": {"method": {"type": "string"}},
            "required": ["method"],
        },
    },
    "rpc_call": {
        "handler": rpc_call,
        "description": "Call a public live GUI method, including methods with tool helpers. GUI validates params; mutations are not retried.",
        "inputSchema": {
            "type": "object",
            "properties": {"method": {"type": "string"}, "params": {"type": "object"}},
            "required": ["method"],
        },
    },
}


def build_rpc_tools(ctx: MeasureToolContext) -> dict[str, dict[str, Any]]:
    return {
        name: {**entry, "handler": partial(entry["handler"], ctx)}
        for name, entry in RPC_TOOLS.items()
    }
