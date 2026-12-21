"""Measure MCP connection, live GUI catalog and operation handles."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event, Lock, RLock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import psutil

from zcu_tools.mcp.core.bridge import (
    GuiAuthenticationError,
    GuiTransportTimeoutError,
    McpBridge,
    MCPBridgeConfig,
)
from zcu_tools.mcp.core.control import ControlConnection
from zcu_tools.mcp.core.rpc import GuiInvocationError

if TYPE_CHECKING:
    from zcu_tools.mcp.measure.recipe_host import RecipeHostFactory


class GuiRpcError(GuiInvocationError):
    """A GUI or MCP boundary error with a stable agent-facing reason."""

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        code: str | None = None,
        request_rejected: bool = False,
        data: dict[str, Any] | None = None,
        wire_message: str | None = None,
    ) -> None:
        super().__init__(
            message, reason=reason, code=code, data=data, wire_message=wire_message
        )
        self.request_rejected = request_rejected


@dataclass(frozen=True)
class GuiStartupPaths:
    """Launch-only paths, forwarded verbatim for the GUI launcher to validate.

    script selects trusted startup(ctx) code; None uses the launcher default.
    clean=True in connect_to_gui skips all scripts and rejects an explicit script.
    project_root selects the data root; None uses the repo-root default.
    Neither field changes code/catalog lookup or an existing GUI process.
    """

    script: str | None = None
    project_root: str | None = None

    def cli_args(self) -> list[str]:
        """Encode explicit paths as GUI launch arguments, preserving their strings."""
        args: list[str] = []
        if self.script is not None:
            args.extend(["--script", self.script])
        if self.project_root is not None:
            args.extend(["--project-root", self.project_root])
        return args


_DEFAULT_STARTUP_PATHS = GuiStartupPaths()


def _reject_launch_options_attach(
    paths: GuiStartupPaths, launch: str, *, existing: bool
) -> None:
    """Script and data-root options may only select a new GUI process."""
    if paths.script is not None and launch != "new" and (launch == "never" or existing):
        raise GuiRpcError(
            'Existing GUI unchanged; close it first, then use launch="new" with script.',
            reason="script_requires_new_gui",
        )
    if (
        paths.project_root is not None
        and launch != "new"
        and (launch == "never" or existing)
    ):
        raise GuiRpcError(
            'Existing GUI unchanged; close it first, then use launch="new" with project_root.',
            reason="project_root_requires_new_gui",
        )


def _port_owner(port: int) -> str:
    """Describe local IPv4 listener PIDs without attaching to or inspecting the GUI.

    Process visibility is best-effort. Permission failures and a listener that
    exits during inspection leave the original occupied-port error actionable.
    """
    try:
        listeners = psutil.net_connections(kind="tcp4")
    except (psutil.Error, OSError):
        return "owner unknown (process information unavailable)"
    pids = sorted(
        {
            connection.pid
            for connection in listeners
            if connection.status == psutil.CONN_LISTEN
            and connection.laddr
            and connection.laddr.port == port
            and connection.laddr.ip in ("127.0.0.1", "0.0.0.0")
            and connection.pid is not None
        }
    )
    return ", ".join(f"pid={pid}" for pid in pids) or "owner unknown"


def _transport_timeout(exc: GuiTransportTimeoutError) -> GuiRpcError:
    """Use the same uncertain transport error for public and internal reads."""
    return GuiRpcError(
        f"GUI Transport Timeout: {exc}. Reconnect on the next call; review before retrying.",
        reason="gui_transport_timeout",
        code="timeout",
    )


class CatalogEntry(TypedDict):
    method: str
    description: str
    params: dict[str, object]
    timeout_seconds: float
    exposure: Literal["rpc", "tool"]
    tool_names: list[str]
    operation_key: str | None


ResolveConnectPortFn = Callable[[MCPBridgeConfig, int | None], int]
PortIsOpenFn = Callable[[int], bool]


def _catalog_strings(raw: object) -> list[str]:
    """Validate catalog names before storing typed lists."""
    if not isinstance(raw, list):
        raise GuiRpcError("invalid GUI rpc.catalog list", reason="incompatible_wire")
    strings: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item:
            raise GuiRpcError(
                "invalid GUI rpc.catalog list entry", reason="incompatible_wire"
            )
        strings.append(item)
    return strings


def _parse_catalog(raw: object) -> dict[str, CatalogEntry]:
    """Validate the untrusted GUI reply before installing the live catalog."""
    if not isinstance(raw, dict) or not isinstance(raw.get("methods"), list):
        raise GuiRpcError("invalid GUI rpc.catalog reply", reason="incompatible_wire")
    methods: dict[str, CatalogEntry] = {}
    for value in raw["methods"]:
        if not isinstance(value, dict):
            raise GuiRpcError(
                "invalid GUI rpc.catalog entry", reason="incompatible_wire"
            )
        method = value.get("method")
        exposure = value.get("exposure")
        timeout = value.get("timeout_seconds")
        tools = _catalog_strings(value.get("tool_names"))
        schema = value.get("params")
        operation_key = value.get("operation_key")
        if (
            not isinstance(method, str)
            or not method
            or method in methods
            or exposure not in ("rpc", "tool")
            or not isinstance(value.get("description"), str)
            or not isinstance(schema, dict)
            or schema.get("type") != "object"
            or isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
            or (exposure == "tool") != bool(tools)
            or (operation_key is not None and not isinstance(operation_key, str))
        ):
            raise GuiRpcError(
                "invalid or duplicate GUI rpc.catalog entry", reason="incompatible_wire"
            )
        methods[method] = CatalogEntry(
            method=method,
            description=value["description"],
            params=schema,
            timeout_seconds=float(timeout),
            exposure=exposure,
            tool_names=tools,
            operation_key=operation_key,
        )
    return methods


@dataclass(frozen=True)
class ConnectIdentity:
    """Optional socket-identity changes; None retains that previous field."""

    label: str | None = None
    mode: Literal["owner", "readonly"] | None = None

    def resolve(self, previous: ControlConnection) -> ControlConnection:
        return ControlConnection(
            previous.label if self.label is None else self.label,
            previous.mode if self.mode is None else self.mode,
        )


_DEFAULT_CONNECT_IDENTITY = ConnectIdentity()


class MeasureMcpSession:
    """One MCP session; bridge transport remains independent of method policy."""

    @dataclass(frozen=True)
    class GuiConnection:
        """A captured GUI incarnation; calls serialize and never reconnect.

        Obtain this capability with session.bind(), then share it across the steps
        of one operation. A changed or disconnected GUI expires the capability.
        """

        _session: MeasureMcpSession
        _generation: int

        @property
        def catalog(self) -> Mapping[str, CatalogEntry]:
            with self._session._rpc_lock:
                self._session._require_connection(self._generation)
                return self._session.catalog

        def read_internal(
            self,
            method: str,
            params: dict[str, Any],
            *,
            operation_handle: int | None = None,
        ) -> dict[str, Any]:
            """Read orientation or control on this GUI only."""
            with self._session._rpc_lock:
                return self._session._read_internal(
                    self._generation, method, params, operation_handle=operation_handle
                )

        def send_gui_rpc(
            self,
            method: str,
            params: dict[str, Any],
            timeout_seconds: float | None = None,
            *,
            operation_handle: int | None = None,
            run_operation_handle: int | None = None,
            before_send: Callable[[], None] | None = None,
        ) -> dict[str, Any]:
            """Send once, admitting immediately before dispatch under the RPC lock.

            before_send may reject by raising. It must not send RPCs or block.
            """
            with self._session._rpc_lock:
                self._session._require_connection(self._generation)
                if run_operation_handle is not None:
                    params = self._session._params_for_operation(
                        params, run_operation_handle, field="run_operation_id"
                    )
                return self._session._send_gui_rpc(
                    self._generation,
                    method,
                    params,
                    timeout_seconds,
                    operation_handle=operation_handle,
                    before_send=before_send,
                )

        def expose_operation(self, gui_id: object) -> int:
            with self._session._rpc_lock:
                self._session._require_generation(self._generation)
                return self._session._expose_operation(gui_id)

    def __init__(
        self,
        config: MCPBridgeConfig,
        *,
        lab_package: str,
        recipe_host_factory: RecipeHostFactory | None = None,
        bridge: McpBridge | None = None,
        resolve_connect_port: ResolveConnectPortFn,
        port_is_open: PortIsOpenFn,
    ) -> None:
        """Own recipe runs, analysis workers and one GUI connection lifetime.

        lab_package names the top-level package recipes import lab code from; its
        modules are reloaded for every recipe run. bridge may be
        attached now or later; resolver/probe supply the existing connection policy.
        recipe_host_factory optionally binds a script declaration's session and
        operation lifetime after inputs validate; omission uses raise stubs.
        close drains workers, never closes the GUI or stops hardware.
        """
        from zcu_tools.mcp.measure.analysis_execution import AnalysisExecutions
        from zcu_tools.mcp.measure.recipe_execution import RecipeExecutions

        self._config = config
        self._rpc_lock = RLock()
        self._close_lock = Lock()
        self._closed = Event()
        self.executions = AnalysisExecutions(self, self._closed)
        self.recipes = RecipeExecutions(
            self._closed, lab_package=lab_package, host_factory=recipe_host_factory
        )
        self._recipe_preview_root: TemporaryDirectory[str] | None = None
        self._generation = 0
        self._bridge = bridge
        self._resolve_connect_port = resolve_connect_port
        self._port_is_open = port_is_open
        self._operation_handles: dict[str, int] = {}
        # GUI IDs restart at 1. Agent handles stay unique within this MCP session.
        self._gui_operations: dict[int, int] = {}
        self._next_operation_handle = 1
        self._catalog: dict[str, CatalogEntry] = {}
        self._connected_port: int | None = None
        self._requested_port: int | None = None
        self._auth_token: str | None = None
        self._versions: dict[str, int] = {}
        self._launched = False
        self._control_connection = ControlConnection()

    def close(self) -> None:
        """Permanently stop admission, disconnect, drain work and remove preview files."""
        self._closed.set()
        self.recipes.stop_admission()
        self.executions.stop_admission()
        with self._close_lock:
            if self._bridge is not None:
                self._bridge.disconnect()
            # Disconnect must wake the holder before waiting for this lock.
            # A connect already in flight may still attach; drain it, then detach.
            with self._rpc_lock:
                pass
            if self._bridge is not None:
                self._bridge.disconnect()
            self.recipes.join()
            self.executions.join()
            # ADR-0075: retain all review PNGs until workers drain at session shutdown.
            if self._recipe_preview_root is not None:
                self._recipe_preview_root.cleanup()

    def pause(self, seconds: float) -> None:
        """Block the calling thread for seconds, or until close() begins.

        Holds no lock, so other calls can use the GUI connection meanwhile.
        """
        self._closed.wait(seconds)

    def new_recipe_preview_directory(self) -> Path:
        """Allocate one execution's private preview directory until MCP shutdown.

        Call on the recipe worker. Allocation errors propagate to the recipe.
        """
        with self._rpc_lock:
            self._require_open()
            if self._recipe_preview_root is None:
                self._recipe_preview_root = TemporaryDirectory(prefix="measure-mcp-")
            return Path(mkdtemp(prefix="recipe-", dir=self._recipe_preview_root.name))

    def _require_open(self) -> None:
        if self._closed.is_set():
            raise GuiRpcError("MCP session is closed", reason="session_closed")

    @property
    def bridge(self) -> McpBridge:
        if self._bridge is None:
            raise RuntimeError("MeasureMcpSession has no attached McpBridge")
        return self._bridge

    @property
    def catalog(self) -> Mapping[str, CatalogEntry]:
        """A detached snapshot; nested schema and tool lists are not live aliases."""
        with self._rpc_lock:
            return MappingProxyType(deepcopy(self._catalog))

    @property
    def operation_handles(self) -> Mapping[str, int]:
        with self._rpc_lock:
            return MappingProxyType(dict(self._operation_handles))

    def attach_bridge(self, bridge: McpBridge) -> None:
        with self._rpc_lock:
            self._require_open()
            if self._bridge is not None and self._bridge is not bridge:
                raise RuntimeError("MeasureMcpSession bridge is already attached")
            self._bridge = bridge

    def bind(self, *, require_connected: bool = False) -> GuiConnection:
        """Capture a generation-bound GuiConnection for this session.

        require_connected=True requires an existing open GUI transport, raising
        GuiRpcError when disconnected instead of attaching or reconnecting.
        False preserves lazy attach to the configured existing GUI. Either mode
        may read the live catalog and fail on handshake/query errors. The returned
        connection never reconnects; its RPCs reject a lost/replaced GUI.
        """
        with self._rpc_lock:
            self._ensure_connected(require_connected=require_connected)
            return GuiConnection(self, self._generation)

    def _require_generation(self, generation: int) -> None:
        if generation != self._generation:
            raise GuiRpcError(
                "GUI connection changed; binding expired", reason="connection_lost"
            )

    def _require_connection(self, generation: int) -> None:
        self._require_open()
        self._require_generation(generation)
        if not self._catalog or not self.bridge.is_connected:
            raise GuiRpcError(
                "GUI is not connected; binding expired", reason="connection_lost"
            )

    def _clear_connection(self) -> None:
        self._generation += 1
        self._catalog = {}
        self._operation_handles.clear()
        self._gui_operations.clear()
        self._connected_port = None
        self._requested_port = None
        self._versions = {}
        self._launched = False

    def _load_catalog(
        self, port: int, *, launched: bool, requested_port: int | None = None
    ) -> dict[str, Any]:
        """Wire compatibility must be established before reading live policy."""
        self._clear_connection()
        try:
            version = self.bridge.send_rpc_raw("wire.version", {}, 5.0)
            result = version.get("result")
            if not version.get("ok") or not isinstance(result, dict):
                raise GuiRpcError(
                    "invalid GUI wire.version reply", reason="incompatible_wire"
                )
            wire = result.get("wire_version")
            gui = result.get("gui_version")
            if (
                isinstance(wire, bool)
                or not isinstance(wire, int)
                or wire != self._config.wire_version
            ):
                raise GuiRpcError(
                    f"incompatible GUI wire version {wire!r}; expected {self._config.wire_version}",
                    reason="incompatible_wire",
                )
            if isinstance(gui, bool) or not isinstance(gui, int):
                raise GuiRpcError(
                    "invalid GUI wire.version revision", reason="incompatible_wire"
                )
            try:
                control = self._control_connection.initialize(self.bridge)
            except GuiInvocationError as exc:
                if exc.code != "unauthorized":
                    raise
                raise GuiRpcError(
                    "GUI authentication is required; provide its control token",
                    reason="unauthorized",
                    code="unauthorized",
                    data=exc.data,
                    wire_message=exc.message,
                ) from exc
            reply = self.bridge.send_rpc_raw("rpc.catalog", {}, 5.0)
            if not reply.get("ok"):
                error = reply.get("error")
                if isinstance(error, dict) and error.get("code") == "unauthorized":
                    raise GuiRpcError(
                        "GUI authentication is required; provide its control token",
                        reason="unauthorized",
                        code="unauthorized",
                    )
                raise GuiRpcError("GUI rpc.catalog failed", reason="incompatible_wire")
            self._catalog = _parse_catalog(reply.get("result"))
            self._connected_port = port
            self._requested_port = requested_port
            self._versions = {"wire": wire, "gui": gui, "mcp": self._config.mcp_version}
            self._launched = launched
            return {
                "launched": launched,
                "port": port,
                "versions": dict(self._versions),
                "control": control,
            }
        except Exception:  # Any failed handshake invalidates this socket.
            self.bridge.disconnect()
            self._clear_connection()
            self._auth_token = None
            raise

    def connect_to_gui(
        self,
        *,
        port: int | None,
        launch: str,
        clean: bool,
        token: str | None = None,
        identity: ConnectIdentity = _DEFAULT_CONNECT_IDENTITY,
        startup_paths: GuiStartupPaths = _DEFAULT_STARTUP_PATHS,
    ) -> dict[str, Any]:
        """Attach and initialize identity before catalog; report native control.

        Omitted label/mode retain the prior identity (initially agent/owner).
        Changing them explicitly reconnects, since socket identity is immutable.
        Auth/wire failures discard the socket. A GUI lock does not fail connect.
        startup_paths configures a new process only; attach rejects explicit paths
        without changing the GUI. Paths are forwarded for launcher validation.
        clean skips every script; combining it with startup_paths.script raises
        ValueError before network work. Trusted scripts may connect hardware.
        Call synchronously from the MCP caller thread; this session owns the
        connection, not the script or its resources.
        """
        if clean and startup_paths.script is not None:
            raise ValueError("clean and script are mutually exclusive")
        with self._rpc_lock:
            self._require_open()
            connection_identity = identity.resolve(self._control_connection)
            return self._connect_to_gui(
                port=port,
                launch=launch,
                clean=clean,
                token=token,
                identity=connection_identity,
                startup_paths=startup_paths,
            )

    def _attach_existing_gui(self, selected: int, token: str | None) -> None:
        """Attach once and clear stale connection state on transport/authentication failure."""
        try:
            self.bridge.connect(selected, token=token)
        except GuiAuthenticationError as exc:
            self.bridge.disconnect()
            self._clear_connection()
            self._auth_token = None
            reason = "unauthorized" if exc.code == "unauthorized" else "auth_disabled"
            raise GuiRpcError(
                f"GUI authentication failed: {exc}", reason=reason, code=exc.code
            ) from exc
        except RuntimeError as exc:
            self.bridge.disconnect()
            self._clear_connection()
            self._auth_token = None
            raise GuiRpcError(f"GUI attach failed: {exc}", reason="no_gui") from exc

    def _connect_to_gui(
        self,
        *,
        port: int | None,
        launch: str,
        clean: bool,
        token: str | None = None,
        identity: ControlConnection,
        startup_paths: GuiStartupPaths = _DEFAULT_STARTUP_PATHS,
    ) -> dict[str, Any]:
        """Attach or launch once; incompatible GUI contracts fail before mutations.

        A repeated attach returns the connected GUI. GUI code revision is shown
        but never compared. No failed or stale mutation is resent automatically.
        """
        _reject_launch_options_attach(
            startup_paths, launch, existing=self.bridge.is_connected
        )
        if (
            launch != "new"
            and self.bridge.is_connected
            and self._catalog
            and (port is None or port == self._connected_port)
            and (token is None or token == self._auth_token)
            and identity == self._control_connection
        ):
            return {
                "launched": self._launched,
                "port": self._connected_port,
                "versions": dict(self._versions),
                "control": self._read_internal(self._generation, "control.status", {}),
            }
        selected = self._resolve_connect_port(self._config, port)
        existing = self._port_is_open(selected)
        _reject_launch_options_attach(startup_paths, launch, existing=existing)
        if launch == "new" and existing:
            raise GuiRpcError(
                f"GUI port {selected} is in use ({_port_owner(selected)}). "
                'Choose an unused port with the port parameter, e.g. connect(launch="new", port=<unused_port>).',
                reason="port_in_use",
            )
        if launch == "never" and not existing:
            raise GuiRpcError(
                f"no GUI is listening on port {selected}", reason="no_gui"
            )
        launched = launch == "new" or (launch == "if_missing" and not existing)
        if launched:
            if self.bridge.launched_gui:
                raise GuiRpcError(
                    "this MCP process already launched a GUI; attach to its port or close it before launching another",
                    reason="busy",
                )
            repo_root = Path(__file__).resolve().parents[4]
            self.bridge.launch(
                repo_root,
                selected,
                token=token,
                auto_connect=True,
                extra_args=(["--clean"] if clean else []) + startup_paths.cli_args(),
            )
            if not self.bridge.is_connected:
                raise GuiRpcError(
                    "GUI launched but is not ready to attach", reason="no_gui"
                )
        else:
            self._attach_existing_gui(selected, token)
        self._control_connection = identity
        connection = self._load_catalog(
            selected, launched=launched, requested_port=port
        )
        self._auth_token = token
        return connection

    def ensure_connected(self) -> None:
        """A lazy attach always reloads the catalog after GUI restart."""
        with self._rpc_lock:
            self._ensure_connected()

    def _ensure_connected(self, *, require_connected: bool = False) -> None:
        self._require_open()
        if self.bridge.is_connected and self._catalog:
            return
        if self.bridge.is_connected:
            selected = self._resolve_connect_port(self._config, self._requested_port)
            self._load_catalog(
                selected, launched=False, requested_port=self._requested_port
            )
            return
        if require_connected:
            raise GuiRpcError(
                "GUI is not connected; call connect explicitly before setup",
                reason="connection_lost",
            )
        self.connect_to_gui(
            port=self._requested_port,
            launch="never",
            clean=False,
            token=self._auth_token,
        )

    def read_internal(
        self,
        method: str,
        params: dict[str, Any],
        *,
        operation_handle: int | None = None,
    ) -> dict[str, Any]:
        """A single orientation/control call, lazily attaching when needed."""
        return self.bind().read_internal(
            method, params, operation_handle=operation_handle
        )

    def _read_internal(
        self,
        generation: int,
        method: str,
        params: dict[str, Any],
        *,
        operation_handle: int | None = None,
    ) -> dict[str, Any]:
        self._require_connection(generation)
        if operation_handle is not None:
            params = self._params_for_operation(params, operation_handle)
        try:
            reply = self._bound_rpc(generation, method, params, 6.0)
        except GuiTransportTimeoutError as exc:
            raise _transport_timeout(exc) from exc
        if not reply.get("ok"):
            error = reply.get("error", {})
            raise GuiRpcError(
                f"GUI Error ({error.get('code')}): {error.get('message')}",
                reason=error.get("reason"),
                code=error.get("code"),
                data=error.get("data"),
                wire_message=error.get("message"),
            )
        result = reply.get("result")
        if not isinstance(result, dict):
            raise GuiRpcError(
                f"invalid GUI reply for {method}", reason="incompatible_wire"
            )
        return result

    def send_gui_rpc(
        self,
        method: str,
        params: dict[str, Any],
        timeout_seconds: float | None = None,
        *,
        operation_handle: int | None = None,
    ) -> dict[str, Any]:
        """A single catalog call; never retry an ambiguous mutation."""
        return self.bind().send_gui_rpc(
            method, params, timeout_seconds, operation_handle=operation_handle
        )

    def _send_gui_rpc(
        self,
        generation: int,
        method: str,
        params: dict[str, Any],
        timeout_seconds: float | None = None,
        *,
        operation_handle: int | None = None,
        before_send: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        self._require_connection(generation)
        if operation_handle is not None:
            params = self._params_for_operation(params, operation_handle)
        entry = self._catalog.get(method)
        if entry is None:
            raise GuiRpcError(f"unknown GUI method {method!r}", reason="unknown_method")
        if timeout_seconds is None:
            timeout_seconds = entry["timeout_seconds"] + 1.0
        if before_send is not None:
            before_send()
        try:
            resp = self._bound_rpc(generation, method, params, timeout_seconds)
        except GuiTransportTimeoutError as exc:
            raise _transport_timeout(exc) from exc
        if not resp.get("ok", False):
            err = resp.get("error", {})
            code = err.get("code")
            reason = err.get("reason")
            if code == "timeout" and reason is None:
                reason = "gui_handler_timeout"
            raise GuiRpcError(
                f"GUI Error ({code}): {err.get('message')}",
                reason=reason,
                code=code,
                data=err.get("data"),
                wire_message=err.get("message"),
                # Only explicit admission errors prove that dispatch did not start.
                # Handler timeout and internal failures can follow side effects.
                request_rejected=code
                in {
                    "unknown_method",
                    "invalid_params",
                    "precondition_failed",
                    "unauthorized",
                    "busy",
                    "shutting_down",
                },
            )
        result = resp.get("result")
        if not isinstance(result, dict):
            raise GuiRpcError(
                f"invalid GUI reply for {method}", reason="incompatible_wire"
            )
        pattern = entry["operation_key"]
        if pattern is not None and "operation_id" in result:
            # A delivered reply stays known even if its socket has just closed.
            self._require_generation(generation)
            result = dict(result)
            handle = self._expose_operation(result.pop("operation_id"))
            key = pattern.format(
                tab_id=params.get("tab_id", ""),
                name=params.get("name", ""),
                run_id=params.get("run_id", ""),
            )
            self._operation_handles[key] = handle
            result["handle"] = handle
        return result

    def expose_operation(self, gui_id: object) -> int:
        """Expose a GUI ID after ensuring the current connection."""
        return self.bind().expose_operation(gui_id)

    def _expose_operation(self, gui_id: object) -> int:
        """Issue one stable integer handle for a GUI operation in this connection."""
        if isinstance(gui_id, bool) or not isinstance(gui_id, int) or gui_id <= 0:
            raise GuiRpcError("invalid GUI operation id", reason="incompatible_wire")
        handle = self._gui_operations.get(gui_id)
        if handle is None:
            handle = self._next_operation_handle
            self._next_operation_handle += 1
            self._gui_operations[gui_id] = handle
        return handle

    def _bound_rpc(
        self,
        generation: int,
        method: str,
        params: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        try:
            reply = self.bridge.send_rpc_raw(method, params, timeout_seconds)
        except GuiTransportTimeoutError:
            # Preserve the ambiguous timeout classification; never replay.
            raise
        except (RuntimeError, OSError):
            # A disconnect may wake a pending RPC before its reply arrives.
            self._require_connection(generation)
            raise
        # A received reply remains known even if this socket subsequently closes.
        # A replacement GUI, however, must never supply this call's result.
        self._require_generation(generation)
        return reply

    def _params_for_operation(
        self, params: dict[str, Any], handle: int, *, field: str = "operation_id"
    ) -> dict[str, Any]:
        """Resolve the handle on the selected GUI before sending, without reconnecting."""
        if field in params:
            raise ValueError("pass an operation handle, not a GUI operation id")
        for gui_id, exposed in self._gui_operations.items():
            if exposed == handle:
                return {**params, field: gui_id}
        raise GuiRpcError("unknown or expired operation", reason="unknown_op")

    def operation_handle_for_key(self, key: str) -> int | None:
        with self._rpc_lock:
            return self._operation_handles.get(key)

    def debug_operations(self) -> dict[str, dict[str, dict[str, int]]]:
        with self._rpc_lock:
            return {
                "handles": {
                    key: {"operation_id": op_id}
                    for key, op_id in self._operation_handles.items()
                }
            }


# The capability is nested with its owner so session state stays private.
GuiConnection = MeasureMcpSession.GuiConnection
