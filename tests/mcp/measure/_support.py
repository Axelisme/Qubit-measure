"""Recording wire adapter for public measure MCP contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zcu_tools.gui.app.measure.remote.method_entries import METHOD_ENTRIES
from zcu_tools.gui.app.measure.remote.method_entries._registry import (
    build_agent_catalog,
)
from zcu_tools.gui.app.measure.remote.wire_version import WIRE_VERSION
from zcu_tools.gui.remote.errors import RemoteError
from zcu_tools.mcp.core.bridge import McpBridge, MCPBridgeConfig
from zcu_tools.mcp.core.reply import DeferredReply, ToolReply
from zcu_tools.mcp.core.stdio_server import ToolTable
from zcu_tools.mcp.measure.assembly import build_measure_tools
from zcu_tools.mcp.measure.session import (
    MeasureMcpSession,
    PortIsOpenFn,
    ResolveConnectPortFn,
)
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

from tests._recipe_files import write_recipe

if TYPE_CHECKING:
    from zcu_tools.mcp.measure.recipe_api import RecipeDeclaration
    from zcu_tools.mcp.measure.recipe_host import RecipeHostFactory

RpcResponder = Callable[[str, dict[str, Any]], dict[str, Any]]


@dataclass
class WireTransport:
    responder: RpcResponder | None = None
    replies: dict[str, dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]] = (
        field(default_factory=dict)
    )
    sent: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    deliver_reply: Callable[[dict[str, Any]], None] | None = None
    deliver_event: Callable[[dict[str, Any]], None] | None = None
    on_closed: Callable[[Exception | None], None] | None = None
    is_open: bool = True

    def attach(
        self,
        deliver_reply: Callable[[dict[str, Any]], None],
        deliver_event: Callable[[dict[str, Any]], None],
        on_closed: Callable[[Exception | None], None],
    ) -> None:
        self.deliver_reply = deliver_reply
        self.deliver_event = deliver_event
        self.on_closed = on_closed

    def send_line(self, payload: dict[str, Any]) -> None:
        method, params = payload["method"], payload["params"]
        self.sent.append((method, params))
        reply: dict[str, Any]
        if method in self.replies:
            response = self.replies[method]
            reply = response(params) if callable(response) else response
        elif method in {"control.connect", "control.status"}:
            reply = {
                "ok": True,
                "result": {
                    "holder": "rpc:agent",
                    "locked": False,
                    "online": True,
                    "me": True,
                },
            }
        elif method == "resources.versions":
            reply = {"ok": True, "result": {"versions": {}}}
        elif method == "wire.version":
            reply = {
                "ok": True,
                "result": {"wire_version": WIRE_VERSION, "gui_version": 79},
            }
        elif method == "tab.writeback_begin" and self.responder is None:
            identity = sum(name == method for name, _ in self.sent)
            reply = {
                "ok": True,
                "result": {"submission_id": f"wb-{identity}", "status": "pending"},
            }
        elif self.responder is not None:
            try:
                reply = {"ok": True, "result": self.responder(method, params)}
            except RemoteError as error:
                reply = {
                    "ok": False,
                    "error": {
                        "code": error.code,
                        "message": error.message,
                        "reason": error.reason,
                        "data": error.data,
                    },
                }
        else:
            raise AssertionError(f"Unexpected RPC: {method}")
        if self.deliver_reply is None:
            raise AssertionError("Transport has not been attached")
        self.deliver_reply({**reply, "id": payload["id"]})

    def close(self) -> None:
        self.is_open = False


def call_tool(tools: ToolTable, name: str, arguments: dict[str, Any]) -> Any:
    """Run one tool handler and finish its wait, if any, on the calling thread."""
    reply = tools[name]["handler"](arguments)
    return reply.finish() if isinstance(reply, DeferredReply) else reply


@dataclass
class MeasureClient:
    context: MeasureToolContext
    transport: WireTransport
    tools: ToolTable
    recipes: dict[str, tuple[Path, RecipeDeclaration]] = field(default_factory=dict)
    """Files written for make_client's recipes by name, keeping each one alive."""

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        """Return the tool's final reply, waiting for it as the stdio loop would."""
        return call_tool(self.tools, name, arguments)

    def recipe_path(self, name: str) -> Path:
        """Return the file that runs the named recipe given to make_client."""
        return self.recipes[name][0]

    def recipe_source(self, name: str) -> dict[str, str]:
        """Return the fields by which every reply names that recipe and file."""
        return {"recipe": name, "path": str(self.recipe_path(name))}

    def run_recipe(self, name: str, inputs: dict[str, Any], **wait: object) -> Any:
        """Call recipe_run on that file; wait optionally holds its timeout."""
        return self.call(
            "recipe_run",
            {"path": str(self.recipe_path(name)), "inputs": inputs, **wait},
        )


def full_execution_reply(client: MeasureClient, reply: ToolReply) -> ToolReply:
    """Read explicit full detail for tests of captured native facts."""
    data = client.call(
        "status", {"execution": reply.data["execution"], "detail": "full"}
    )
    if "elapsed_s" in reply.data:
        data["elapsed_s"] = reply.data["elapsed_s"]
    return ToolReply(data, reply.images, reply.is_error)


def business_effects_after_initial_control(
    recorded: Sequence[tuple[str, Mapping[str, object]]],
) -> list[tuple[str, Mapping[str, object]]]:
    """Project a caller's existing observation after one default initialization.

    Callers retain their own metadata exclusions. Only a first exact agent/owner
    control.connect is removed; absent initialization preserves the entire flow.
    Wrong initialization fails, and later control calls remain visible so an
    unexpected reconnect or retry cannot disappear from sequence assertions.
    This never clears or changes the recording transport's sent requests.
    """
    effects = list(recorded)
    if effects and effects[0][0] == "control.connect":
        assert effects[0] == ("control.connect", {"label": "agent", "mode": "owner"})
        return effects[1:]
    return effects


def make_client(
    tmp_path: Path,
    responder: RpcResponder | None = None,
    *,
    recipes: Sequence[RecipeDeclaration] = (),
    recipe_host_factory: RecipeHostFactory | None = None,
    resolve_connect_port: ResolveConnectPortFn | None = None,
    port_is_open: PortIsOpenFn | None = None,
) -> MeasureClient:
    config = MCPBridgeConfig(
        tool_prefix="",
        server_display_name="measure-test",
        server_instructions="",
        app_name="gui",
        default_port=8765,
        mcp_version=75,
        wire_version=WIRE_VERSION,
        pid_file=tmp_path / "unused.pid",
        log_file=tmp_path / "unused.log",
        gui_module="synthetic.measure",
    )
    resolver = resolve_connect_port or (
        lambda config, requested: (
            config.default_port if requested is None else requested
        )
    )
    session = MeasureMcpSession(
        config,
        lab_package="synthetic_lab",
        recipe_host_factory=recipe_host_factory,
        resolve_connect_port=resolver,
        port_is_open=port_is_open or (lambda port: False),
    )
    bridge = McpBridge(config)
    session.attach_bridge(bridge)
    transport = WireTransport(responder)
    transport.replies["rpc.catalog"] = {
        "ok": True,
        "result": {"methods": build_agent_catalog(METHOD_ENTRIES)},
    }
    bridge.set_transport(transport)
    context = MeasureToolContext(
        config,
        session,
        resolve_connect_port=resolver,
    )
    return MeasureClient(
        context,
        transport,
        build_measure_tools(context),
        {
            recipe.name: (write_recipe(tmp_path / "recipes", recipe), recipe)
            for recipe in recipes
        },
    )
