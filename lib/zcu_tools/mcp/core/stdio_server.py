"""MCP stdio server: tool generation from method specs and the JSON-RPC loop.

Every MCP server in this repo speaks the same stdio protocol to its host
(Claude / Gemini / VS Code). This module owns that protocol and the generic tool
surface, independent of any GUI connection:

  - :class:`McpServerConfig` carries the tool prefix, display name, and
    instructions. In-process servers need only this; GUI bridges
    extend it with launch knobs in :mod:`zcu_tools.mcp.core.bridge`.
  - ``coerce_arg`` / ``make_forwarder`` / ``generate_tools`` build one MCP tool per
    wire method spec; ``assemble_tools`` merges hand-written overrides.
  - ``build_initialize_result`` / ``run_stdio_loop`` run the MCP stdio protocol
    until stdin closes. Calls start in arrival order on the main thread; a call
    that returns ``DeferredReply`` finishes on its own thread.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import traceback
from collections.abc import Callable, Generator
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from functools import partial
from typing import Any, TextIO

from zcu_tools.gui.remote.param_spec import JsonType, build_input_schema
from zcu_tools.mcp.core.reply import DeferredReply, ToolReply
from zcu_tools.mcp.core.rpc import GuiInvocationError

_GENERATED_RPC_TRANSPORT_SLACK_SECONDS = 1.0

# The type of a generated/override MCP tool entry.
Tool = dict[str, Any]
ToolTable = dict[str, Tool]
# Issue one GUI RPC and return the result dict, or raise on error.
SendFn = Callable[..., dict[str, Any]]
# Finish one deferred tool call: block until its reply is ready, then encode it.
type _WaitingCall = Callable[[], dict[str, Any] | _WaitingCall]


@dataclass(frozen=True)
class McpServerConfig:
    """The minimal config the stdio loop + tool generation need.

    ``tool_prefix`` is prepended to generated tool names; Measure leaves it
    empty. :class:`MCPBridgeConfig` adds GUI launch fields.
    """

    tool_prefix: str
    server_display_name: str
    server_instructions: str


# ---------------------------------------------------------------------------
# Tool generation from a method-spec table (the wire SSOT)
# ---------------------------------------------------------------------------


# GUI admission owns scalar validation; forwarding retains original JSON types.
def coerce_arg(value: Any, json_type: JsonType) -> object:
    """Preserve decoded JSON types for GUI-owned primitive validation.

    ARRAY must be a list and is detached; all other values pass through, including
    invalid scalar types. The GUI rejects them rather than accepting a lossy MCP
    conversion (for example bool to integer identity or string to boolean).
    """
    if value is None:
        return None
    if json_type is JsonType.ARRAY:
        # param_spec.validate_params enforces this on the wire path, but the
        # forwarder calls coerce_arg directly, so the list guard lives here too.
        if not isinstance(value, list):
            raise TypeError(
                f"expected list for ARRAY param, got {type(value).__name__!r}"
            )
        return list(value)
    return value


def generated_rpc_timeout_seconds(spec: Any) -> float:
    """Transport ceiling for generated tools: handler budget plus wire slack."""

    return float(spec.timeout_seconds) + _GENERATED_RPC_TRANSPORT_SLACK_SECONDS


def make_forwarder(method: str, spec, send_fn: SendFn):
    """Build an MCP forwarder that projects arguments into RPC params per spec.

    ``send_fn`` issues the RPC through the app's error-raising bridge wrapper.
    Parameter defaults and primitive validation remain with the GUI owner;
    forwarded scalar values are not normalized to another JSON type.
    """
    rpc_timeout = generated_rpc_timeout_seconds(spec)

    def _forwarder(arguments: dict[str, Any]) -> dict[str, Any]:
        rpc_params: dict[str, Any] = {}
        for p in spec.params:
            if p.required:
                if p.name not in arguments or arguments[p.name] is None:
                    raise ValueError(f"missing {p.name!r}")
                rpc_params[p.name] = coerce_arg(arguments[p.name], p.json_type)
            elif arguments.get(p.name) is not None:
                rpc_params[p.name] = coerce_arg(arguments[p.name], p.json_type)
        return send_fn(method, rpc_params, timeout_seconds=rpc_timeout)

    return _forwarder


def generate_tools(
    config: McpServerConfig,
    method_specs: dict[str, Any],
    non_generated: frozenset[str],
    send_fn: SendFn,
) -> ToolTable:
    """Generate one MCP tool per method spec (skipping ``non_generated``).

    The spec description becomes the agent-facing tool description verbatim.
    Raises ``ValueError`` when a generated method has a blank description.
    """
    out: ToolTable = {}
    for method, spec in method_specs.items():
        if method in non_generated:
            continue
        tool_name = spec.tool_name or config.tool_prefix + method.replace(".", "_")
        if not spec.description.strip():
            raise ValueError(
                f"generated MCP tool {tool_name!r} for {method!r} has no description"
            )
        out[tool_name] = {
            "handler": make_forwarder(method, spec, send_fn),
            "description": spec.description,
            "inputSchema": build_input_schema(spec.params),
        }
    return out


def assemble_tools(
    generated: ToolTable, overrides: ToolTable, override_names: frozenset[str]
) -> ToolTable:
    """Merge generated + selected override tools; fail-fast on name collision."""
    selected = {
        name: spec for name, spec in overrides.items() if name in override_names
    }
    collisions = set(generated) & set(selected)
    if collisions:
        raise RuntimeError(f"override/generated tool collision: {sorted(collisions)}")
    return {**generated, **selected}


# ---------------------------------------------------------------------------
# MCP stdio protocol loop
# ---------------------------------------------------------------------------


def build_initialize_result(
    config: McpServerConfig, server_version: str = "1.0.0"
) -> dict[str, Any]:
    return {
        "protocolVersion": "2024-11-05",
        "capabilities": {"tools": {}},
        "serverInfo": {"name": config.server_display_name, "version": server_version},
        "instructions": config.server_instructions,
    }


@dataclass(frozen=True)
class StdioLoopHooks:
    """Optional lifecycle hooks for :func:`run_stdio_loop`.

    - ``on_start`` runs once after stdin/stdout are reconfigured to UTF-8, before
      the loop (measure-gui attaches its per-session file logging here).
    - ``on_cleanup`` runs once when stdin closes, before the loop joins the calls
      still waiting. It should end what they wait for (measure-gui closes its
      session here); otherwise the loop lasts as long as the longest wait.
    - ``on_each_reply`` lets an app append ready-made content blocks to each
      successful tool reply: a list of ``{"type": "text", "text": ...}`` dicts,
      appended after the tool's own content. The hook owns the wording (returns
      ``[]`` for nothing). Measure-gui does not register this hook; it reads
      Stop feedback through operation request/reply instead.
    - ``on_error`` is called from within each ``except`` block with a
      preformatted context message (measure-gui passes ``logger.exception``) so
      the active exception is logged with its traceback.
    """

    on_start: Callable[[], None] | None = None
    on_cleanup: Callable[[], None] | None = None
    on_each_reply: Callable[[], list[dict[str, Any]]] | None = None
    on_error: Callable[[str], None] | None = None


def run_stdio_loop(
    config: McpServerConfig,
    tools: ToolTable,
    *,
    hooks: StdioLoopHooks | None = None,
    server_version: str = "1.0.0",
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    """Run the MCP stdio JSON-RPC loop until stdin closes.

    ``server_version`` is the ``serverInfo.version`` reported on ``initialize``.
    input_stream/output_stream optionally supply caller-owned text streams; the
    loop does not close them. Defaults use process stdin/stdout; absent process
    streams raise RuntimeError before dispatch. From on_start until
    the loop ends, Python prints go to stderr, so they cannot mix with replies; a
    child process that inherits stdout still writes there.

    Handlers run in arrival order, one at a time, on this thread. A handler that
    returns DeferredReply releases the loop: a separate thread finishes that call
    and writes its reply when ready, so replies can arrive out of request order,
    and on_each_reply and on_error may then run on that thread. When stdin closes,
    on_cleanup runs, then every deferred reply is written before this returns.

    A ``RuntimeError`` carrying a ``reason`` attribute (set from the GUI wire error
    envelope) has its tag appended to the tool-error text, so an agent can branch
    on the machine-readable reason without parsing the prose.
    """
    hooks = hooks or StdioLoopHooks()
    # Injected text streams are already decoded and remain caller-owned.
    incoming = sys.stdin if input_stream is None else input_stream
    outgoing = sys.stdout if output_stream is None else output_stream
    if incoming is None or outgoing is None:
        raise RuntimeError("MCP stdio requires input and output text streams")
    if input_stream is None:
        _use_utf8(incoming)
    if output_stream is None:
        _use_utf8(outgoing)
    replies = _ReplyWriter(outgoing, hooks)
    # Tools may run user scripts; one stray print would corrupt the JSON stream.
    with redirect_stdout(sys.stderr):
        if hooks.on_start is not None:
            hooks.on_start()

        while True:
            with _reported_failures(hooks):
                line = incoming.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                replies.write(
                    _handle_request(
                        json.loads(line), config, tools, hooks, server_version
                    )
                )

        try:
            if hooks.on_cleanup is not None:
                hooks.on_cleanup()
        finally:
            replies.join()


class _ReplyWriter:
    """Writes one line per reply, holding a waiting call's reply until it is ready.

    Only the loop thread calls write and join.
    """

    def __init__(self, outgoing: TextIO, hooks: StdioLoopHooks) -> None:
        self._outgoing = outgoing
        self._hooks = hooks
        self._line_lock = threading.Lock()
        self._waiting: list[threading.Thread] = []

    def write(self, resp: dict[str, Any] | _WaitingCall | None) -> None:
        """Send a finished reply now, or finish a waiting call on a new thread.

        None sends nothing.
        """
        if resp is None:
            return
        if not callable(resp):
            self._send(resp)
            return
        self._waiting = [thread for thread in self._waiting if thread.is_alive()]
        thread = threading.Thread(target=self._finish, args=(resp,))
        try:
            thread.start()
        except RuntimeError:
            # No thread is available, but the call already acted: answer it here.
            self._finish(resp)
            return
        self._waiting.append(thread)

    def join(self) -> None:
        """Block until every waiting call has sent its reply."""
        for thread in self._waiting:
            thread.join()

    def _finish(self, waiting: _WaitingCall) -> None:
        with _reported_failures(self._hooks):
            resp: dict[str, Any] | _WaitingCall = waiting
            while callable(resp):
                resp = resp()
            self._send(resp)

    def _send(self, resp: dict[str, Any]) -> None:
        line = json.dumps(resp) + "\n"
        with self._line_lock:
            self._outgoing.write(line)
            self._outgoing.flush()


@contextmanager
def _reported_failures(hooks: StdioLoopHooks) -> Generator[None]:
    """Report an exception raised inside to the hook and stderr, then swallow it."""
    try:
        yield
    # tolerated: Any per-request failure is reported with its traceback so later requests can still run.
    except Exception as e:  # noqa: BLE001
        if hooks.on_error is not None:
            hooks.on_error("MCP loop exception")
        sys.stderr.write(f"MCP Loop Exception: {e}\n{traceback.format_exc()}\n")
        sys.stderr.flush()


def _use_utf8(stream: TextIO) -> None:
    if not isinstance(stream, io.TextIOWrapper):
        raise RuntimeError(
            f"MCP stdio needs text-wrapper streams, got {type(stream).__name__}"
        )
    stream.reconfigure(encoding="utf-8")


def _handle_request(
    req: dict[str, Any],
    config: McpServerConfig,
    tools: ToolTable,
    hooks: StdioLoopHooks,
    server_version: str,
) -> dict[str, Any] | _WaitingCall | None:
    """Return one request's JSON-RPC response, or None for a notification.

    A deferred tool call returns a function that blocks, then builds the response.
    """
    method = req.get("method")
    rid = req.get("id")
    if method == "initialize":
        result = build_initialize_result(config, server_version)
        return {"jsonrpc": "2.0", "id": rid, "result": result}
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        tools_list = [
            {
                "name": name,
                "description": info["description"],
                "inputSchema": info["inputSchema"],
            }
            for name, info in tools.items()
        ]
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": tools_list}}
    if method == "tools/call":
        params = req.get("params", {})
        return _call_tool(
            rid, params.get("name"), params.get("arguments", {}), tools, hooks
        )
    if rid is None:
        return None
    return _not_found(rid, method)


def _not_found(rid: object, name: object) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": rid,
        "error": {"code": -32601, "message": f"Method not found: {name}"},
    }


def _call_tool(
    rid: object,
    name: str | None,
    arguments: dict[str, Any],
    tools: ToolTable,
    hooks: StdioLoopHooks,
) -> dict[str, Any] | _WaitingCall:
    tool = tools.get(name) if name is not None else None
    if not tool:
        return _not_found(rid, name)
    handler: Callable[[dict[str, Any]], Any] = tool["handler"]
    return _tool_response(rid, name, partial(handler, arguments), hooks)


def _tool_response(
    rid: object, name: str | None, run: Callable[[], Any], hooks: StdioLoopHooks
) -> dict[str, Any] | _WaitingCall:
    """Run one call and encode its reply; any failure becomes an isError reply.

    A DeferredReply instead returns this same step for its finish, not yet run.
    """
    try:
        res = run()
        if isinstance(res, DeferredReply):
            return partial(_tool_response, rid, name, res.finish, hooks)
        # Compact separators (no indent, no spaces) keep the tool reply
        # token-light. ensure_ascii stays default (True): the outer JSON-RPC
        # envelope re-escapes non-ASCII anyway, so turning it off buys nothing.
        data = res.data if isinstance(res, ToolReply) else res
        text = (
            data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
        )
        content = [{"type": "text", "text": text}]
        if isinstance(res, ToolReply):
            content.extend(
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": base64.b64encode(image.data).decode("ascii"),
                }
                for image in res.images
            )
        if hooks.on_each_reply is not None:
            content.extend(hooks.on_each_reply())
    # tolerated: Arbitrary handler or wait failures must become isError replies, not end the loop.
    except Exception as e:  # noqa: BLE001
        if hooks.on_error is not None:
            hooks.on_error(f"MCP tool {name!r} dispatch failed")
        content = [{"type": "text", "text": _tool_error_text(name, e)}]
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {"isError": True, "content": content},
        }
    result: dict[str, Any] = {"content": content}
    if isinstance(res, ToolReply) and res.is_error:
        result["isError"] = True
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _tool_error_text(name: str | None, exc: Exception) -> str:
    # Control refusals are agent decisions, so preserve their native envelope.
    if isinstance(exc, GuiInvocationError) and exc.reason in {
        "not_holder",
        "control_locked",
        "control_held",
        "readonly_connection",
    }:
        return json.dumps(
            {
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "reason": exc.reason,
                    "data": exc.data,
                }
            },
            separators=(",", ":"),
        )
    # GUI-side business errors (RuntimeError with an already-clear message) carry
    # no useful Python stack for the agent: the traceback is always the same
    # forwarder frames. Keep the full traceback only for unexpected bridge-side
    # failures, where the stack is the actual debugging signal.
    if not isinstance(exc, RuntimeError):
        return f"Error executing tool {name!r}: {exc}\n{traceback.format_exc()}"
    text = f"Error executing tool {name!r}: {exc}"
    # Surface the machine-readable reason tag (e.g. no_run_result / no_project)
    # when the wire carried one, so the agent can branch on it without parsing.
    reason = getattr(exc, "reason", None)
    if reason:
        text += f"\nreason: {reason}"
    return text


__all__ = [
    "McpServerConfig",
    "SendFn",
    "StdioLoopHooks",
    "Tool",
    "ToolTable",
    "assemble_tools",
    "build_initialize_result",
    "coerce_arg",
    "generate_tools",
    "generated_rpc_timeout_seconds",
    "make_forwarder",
    "run_stdio_loop",
]
