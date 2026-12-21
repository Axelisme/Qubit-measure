"""Shared test helpers for the RemoteControlAdapter remote test suites.

Single source of fixture + socket-pumping helpers so the remote test files do
not duplicate the boilerplate. Anything suite-specific (e.g. event-push
reception) lives next to the tests that need it.
"""

from __future__ import annotations

import json
import logging
import socket
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image
from PyQt6 import sip
from qtpy.QtCore import QCoreApplication, QEventLoop, QSocketNotifier, QTimer
from zcu_tools.cfg_model import ConfigBase, TemplateDef
from zcu_tools.gui.app.measure.adapter import SessionEnv
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import RegisteredAdapter, Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.remote.dialogs import DialogName
from zcu_tools.gui.app.measure.remote.wire_version import WIRE_VERSION
from zcu_tools.gui.app.measure.services.tab_form import TabFormResource
from zcu_tools.gui.app.measure.state import Session, State
from zcu_tools.gui.event_bus import BaseEventBus as EventBus
from zcu_tools.gui.expected_error import ExpectedError
from zcu_tools.gui.form_adapter import Form
from zcu_tools.gui.remote.errors import remote_error_from_expected
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.ports import DeviceRegistryPort, DriverFactoryPort
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.mcp.core.bridge import McpBridge, MCPBridgeConfig
from zcu_tools.mcp.core.reply import ToolReply
from zcu_tools.mcp.core.stdio_server import ToolTable
from zcu_tools.mcp.measure.assembly import build_measure_tools
from zcu_tools.mcp.measure.session import MeasureMcpSession
from zcu_tools.mcp.measure.tool_context import MeasureToolContext
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests._recipe_files import forget_modules_under
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._form_fakes import form_sources
from tests.gui.app.measure._synthetic import SampleAdapter, register_all
from tests.mcp.measure._support import call_tool
from tests.program._profiles import load_soccfg

logger = logging.getLogger(__name__)


def make_ctx(root: Path) -> SessionEnv:
    """Return an ACTIVE fixed capture backed by a real entry, point and ledger.

    The caller owns root and its cleanup (normally a pytest tmp_path).
    The SoC handles are synthetic and never connect to hardware.
    """
    entry = ResultEntry.create(
        "fake_qubit", result_root=root / "result", database_root=root / "Database"
    )
    state = State(
        SessionEnv(
            parameters=None,
            soc=MagicMock(),
            soccfg=load_soccfg(),
        )
    )
    context = ContextService(state, EventBus(), bind_assets=ArbWaveformDatabase.info_at)
    context.install_entry(entry)
    context.new_point(PointCreateRequest("ctx001", "", CommandOrigin("gui")))
    return state.session_env


def observe_run_inputs(
    fx, tab_id: str, invoke: Callable[[str, dict[str, Any]], Any]
) -> None:
    """Explicitly read each run dependency; tab cfg exists without a widget."""
    for method, params in (
        ("tab.snapshot", {"tab_id": tab_id}),
        ("draft.read", {"target": {"kind": "tab", "tab_id": tab_id}}),
        ("soc.info", {"include_cfg": True}),
    ):
        invoke(method, params)
    devices = invoke("device.list", {})["devices"]
    for device in devices:
        invoke("device.snapshot", {"name": device["name"]})


def make_png() -> bytes:
    """A complete decodable PNG for an in-process render collaborator."""
    buffer = BytesIO()
    Image.new("RGBA", (1, 1)).save(buffer, format="PNG")
    return buffer.getvalue()


def make_view() -> MagicMock:
    view = MagicMock()
    view.show_status_message = MagicMock()
    view.show_error_dialog = MagicMock()
    # Wire-contract tests have no Qt presentation owners. Unconfigured Mock
    # containers would retain attached canvases in their call histories.
    view.make_run_container = MagicMock(return_value=None)
    view.make_analysis_container = MagicMock(return_value=None)
    view.make_post_analysis_container = MagicMock(return_value=None)
    # shaped View surface so Controller.open_dialog / take_figure_screenshot_for_subtab
    # / get_view_snapshot have somewhere to land in tests.
    view._open_dialogs = []

    def _open_dialog(name: DialogName) -> None:
        if name not in view._open_dialogs:
            view._open_dialogs.append(name)

    def _close_dialog(name: DialogName) -> None:
        if name in view._open_dialogs:
            view._open_dialogs.remove(name)

    view.open_dialog = MagicMock(side_effect=_open_dialog)
    view.close_dialog = MagicMock(side_effect=_close_dialog)
    view.list_open_dialogs = MagicMock(side_effect=lambda: list(view._open_dialogs))
    view.get_view_snapshot = MagicMock(
        return_value={
            "active_tab_id": None,
            "tab_ids": [],
            "context_label": "ctx001",
            "status": "Ready",
            "open_dialogs": [],
        }
    )
    png = make_png()
    view.take_figure_screenshot_for_subtab = MagicMock(return_value=png)
    view.take_dialog_screenshot = MagicMock(return_value=png)
    view.take_window_screenshot = MagicMock(return_value=png)
    return view


class Fixture:
    """Hold Controller and service for socket tests until explicit stop().

    templates optionally injects the caller-owned persistent TemplateDef catalog
    into Registry for library creation; omission supplies an empty catalog.
    """

    def __init__(
        self,
        opts: ControlOptions | None = None,
        *,
        project_root: str,
        active_label: str | None = None,
        templates: Mapping[str, TemplateDef] | None = None,
        empty_project: bool = False,
        headless: bool = False,
        device_registry: DeviceRegistryPort | None = None,
        driver_factory: DriverFactoryPort | None = None,
    ) -> None:
        self.state = State(SessionEnv(parameters=None, soc=None, soccfg=None))
        # templates is the caller-owned persistent catalog for library creation.
        self.registry = Registry(templates=templates)
        register_all(self.registry)
        if not self.registry.has("fake"):
            self.registry.register("fake", SampleAdapter)
        self.view = None if headless else make_view()
        self.bus = EventBus()
        self.ctrl = Controller(
            state=self.state,
            registry=self.registry,
            view=self.view,
            bus=self.bus,
            project_root=project_root,
            device_registry=device_registry,
            driver_factory=driver_factory,
        )
        if not empty_project:
            self.ctrl.entry_control.new_entry(EntryRequest("fake_qubit"))
            self.ctrl.entry_control.new_point(
                PointCreateRequest(active_label or "ctx001", "", CommandOrigin("gui"))
            )
            self.state.set_context(
                replace(self.state.session_env, soc=MagicMock(), soccfg=load_soccfg())
            )
        if opts is None:
            opts = ControlOptions(port=0)
        self.service = RemoteControlAdapter(
            controller=self.ctrl,
            opts=opts,
            owner_scheduler=QtOwnerScheduler(),
            render_view=self.view,
        )

    def prepare_tab[C: ConfigBase](
        self,
        tab_id: str,
        adapter: RegisteredAdapter,
        form: Form[C],
        *,
        adapter_name: str = "fake",
    ) -> TabFormResource:
        """Install a synthetic Form through the application's resource owner."""
        cfg = self.ctrl.cfg_resources.create(
            tab_id,
            lambda _ctx: form,
            capture=lambda aliases: form_sources(self.state, aliases),
        )
        self.state.add_tab(
            tab_id, Session(adapter_name=adapter_name, adapter=adapter, cfg=cfg)
        )

        def published() -> None:
            self.state.version.bump(f"tab:{tab_id}:cfg")

        cfg.subscribe(published)
        return cfg

    def start(self) -> int:
        return self.service.start()

    def stop(self) -> None:
        self.service.stop()
        self.ctrl.close()


def dispatch_handler(
    ctrl: Any, method: str, params: Mapping[str, object]
) -> Mapping[str, object]:
    """Invoke a handler plus the shared expected-error projection boundary.

    Pass ``params`` unchanged to the handler without copying or validating it.
    Handlers now receive the ``RemoteControlAdapter`` (not the bare ctrl) and
    reach the façade via ``adapter.ctrl`` (ADR-0068). This wraps ``ctrl`` in a
    minimal adapter stub so unit tests can drive a single handler without a live
    socket. The lightweight adapter delegates nominal ``ExpectedError`` mapping
    to the production translator; unexpected exceptions escape unchanged.
    """
    from types import SimpleNamespace

    from zcu_tools.gui.app.measure.remote.dispatch import METHOD_REGISTRY

    def _facet_or_self(name: str) -> Any:
        if isinstance(ctrl, MagicMock) and name not in ctrl.__dict__:
            return ctrl
        return getattr(ctrl, name, ctrl)

    adapter = SimpleNamespace(
        ctrl=ctrl,
        tab_control=_facet_or_self("tab_control"),
        run_analyze_control=_facet_or_self("run_analyze_control"),
        operation_control=_facet_or_self("operation_control"),
        save_control=_facet_or_self("save_control"),
        writeback_control=_facet_or_self("writeback_control"),
        context_control=_facet_or_self("context_control"),
        device_control=_facet_or_self("device_control"),
        predictor_control=_facet_or_self("predictor_control"),
        cfg_lookup=lambda tab_id: _facet_or_self("cfg_resources").lookup(tab_id),
        render_view=_facet_or_self("render_view"),
    )
    try:
        return METHOD_REGISTRY[method].handler(adapter, params)
    except ExpectedError as exc:
        raise remote_error_from_expected(exc) from exc


def send[K, V](sock: socket.socket, obj: dict[K, V]) -> None:
    """Send obj as one UTF-8 NDJSON frame on a connected stream socket.

    obj must be serializable by json.dumps. Serialization, encoding and socket
    exceptions propagate unchanged.
    """
    sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))


# Per-socket inbox: lines arriving while a caller was waiting for a different
# match get parked here so a subsequent ``recv_*`` call can still observe
# them. Keyed by socket fileno (sockets are not hashable across all qtpy
# backends but their fileno is stable).
_INBOX: dict[int, list[dict[str, object]]] = {}
_INBOX_BUF: dict[int, bytearray] = {}


def _inbox(sock: socket.socket) -> list[dict[str, object]]:
    return _INBOX.setdefault(sock.fileno(), [])


def _inbox_buf(sock: socket.socket) -> bytearray:
    return _INBOX_BUF.setdefault(sock.fileno(), bytearray())


def _read_matching_frame(
    sock: socket.socket,
    buf: bytearray,
    inbox: list[dict[str, Any]],
    accept: Callable[[dict[str, Any]], bool],
) -> dict[str, Any] | None:
    """Consume complete NDJSON frames, parking nonmatches until recv would block."""
    while True:
        nl = buf.find(b"\n")
        if nl >= 0:
            line = bytes(buf[:nl])
            del buf[: nl + 1]
            if not line:
                continue
            msg = json.loads(line.decode("utf-8"))
            if not isinstance(msg, dict):
                raise ValueError("NDJSON frame must be a JSON object")
            if accept(msg):
                return msg
            inbox.append(msg)
            continue
        try:
            chunk = sock.recv(4096)
        except BlockingIOError:
            return None
        if not chunk:
            raise AssertionError("peer closed without a matching line")
        buf.extend(chunk)


def recv_until(
    sock: socket.socket,
    accept: Callable[[dict[str, object]], bool],
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Wait for the first NDJSON object where ``accept(msg)`` is True.

    Non-object frames raise ValueError before reaching the matcher or inbox.
    Objects that ``accept`` rejects are **parked** in a per-socket inbox so a
    later ``recv_*`` call can still observe them — this is important when
    a test waits for a reply that may arrive interleaved with event pushes,
    or vice versa. Runs the Qt owner loop while waiting for socket readiness so
    marshalled handlers and EventBus emits make progress. Socket readiness
    resumes framing; it does not imply a complete or matching frame. The
    independent watchdog bounds a missing reply, never decides success.
    """
    app = QCoreApplication.instance()
    assert app is not None
    inbox = _inbox(sock)
    # Scan the parked queue first before touching the socket.
    for idx, msg in enumerate(inbox):
        if accept(msg):
            return inbox.pop(idx)
    buf = _inbox_buf(sock)
    sock.setblocking(False)
    loop = QEventLoop()
    notifier = QSocketNotifier(sip.voidptr(sock.fileno()), QSocketNotifier.Type.Read)
    watchdog = QTimer()
    watchdog.setSingleShot(True)
    matched: list[dict[str, Any]] = []
    errors: list[Exception] = []

    def receive() -> None:
        try:
            msg = _read_matching_frame(sock, buf, inbox, accept)
            if msg is not None:
                matched.append(msg)
                loop.quit()
        except Exception as exc:
            # Qt callbacks cannot raise to the waiting caller; replay after exec().
            logger.exception("Socket frame reception failed")
            errors.append(exc)
            loop.quit()

    notifier.activated.connect(receive)
    watchdog.timeout.connect(loop.quit)
    try:
        receive()  # A complete frame may already be buffered from the previous read.
        if not matched and not errors:
            # The sent request / emitted event must produce a matching complete frame.
            watchdog.start(int(timeout_s * 1000))
            loop.exec()
    finally:
        notifier.setEnabled(False)
        notifier.activated.disconnect(receive)
        watchdog.stop()
    if errors:
        raise errors[0]
    assert matched, "no matching message before socket watchdog"
    return matched[0]


def reset_inbox(sock: socket.socket) -> None:
    """Clear any parked messages for ``sock`` (call between unrelated tests)."""
    _INBOX.pop(sock.fileno(), None)
    _INBOX_BUF.pop(sock.fileno(), None)


def recv_response(
    sock: socket.socket, rid: str, timeout_s: float = 30.0
) -> dict[str, Any]:
    """Wait for ``id == rid``; park nonmatches for later ``recv_*`` calls.

    Non-object frames raise ValueError.
    """
    return recv_until(
        sock,
        lambda msg: msg.get("id") == rid,
        timeout_s,
    )


def recv_push(
    sock: socket.socket, event: str, timeout_s: float = 30.0
) -> dict[str, Any]:
    """Wait for the matching ``event``; park nonmatches for later ``recv_*`` calls.

    Non-object frames raise ValueError.
    """
    return recv_until(
        sock,
        lambda msg: msg.get("event") == event,
        timeout_s,
    )


def open_client(port: int) -> socket.socket:
    # The fixture listener is already started; only guard a stuck loopback connect.
    sock = socket.create_connection(("127.0.0.1", port), timeout=30.0)
    # The OS may recycle a closed socket's fileno from an earlier test.
    reset_inbox(sock)
    reply = call(sock, "control.connect", rid="control-initialize")
    if not reply["ok"] and reply["error"]["code"] != "unauthorized":
        raise AssertionError(reply)
    return sock


def call(
    sock: socket.socket,
    method: str,
    params: Mapping[str, object] | None = None,
    *,
    rid: str = "1",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Send a single RPC and wait for its matching reply.

    params must be a JSON-serializable dictionary with string keys. None or an
    empty dictionary sends {}; a nonempty dictionary is passed through without
    copying. Serialization, socket and receiver errors propagate unchanged.
    """
    send(sock, {"id": rid, "method": method, "params": params or {}})
    return recv_response(sock, rid, timeout_s)


def await_operation(sock: socket.socket, operation_id: int) -> dict[str, Any]:
    """Ask until the operation ends and return that reply, or the first error reply.

    Each call pumps Qt, so owner-thread completion can arrive between questions.
    An operation still pending after 30 seconds fails the test.
    """
    deadline = time.monotonic() + 30.0
    while True:
        reply = call(sock, "operation.await", {"operation_id": operation_id})
        if not reply["ok"] or reply["result"]["reason"] == "completed":
            return reply
        assert time.monotonic() < deadline, f"operation {operation_id} never ended"
        time.sleep(0.01)


def call_mcp_with_qt(
    tools: ToolTable, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    # A Future propagates the worker's exception when the Qt-pumping owner reads it.
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        worker = pool.submit(call_tool, tools, name, arguments)
        # The submitted tool completes after its GUI reply; pump its real owner delivery.
        qt_until(worker.done, label="MCP GUI reply")
        reply = worker.result()
        # These GUI contracts inspect structured data; stdio image delivery has its own owner.
        return reply.data if isinstance(reply, ToolReply) else reply
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def mcp_client(
    port: int,
    tmp_path: Path,
    *,
    request: pytest.FixtureRequest | None = None,
) -> tuple[McpBridge, Callable[[str, dict[str, Any]], dict[str, Any]]]:
    """Build a fixed-session MCP caller for the test-owned loopback GUI.

    port is the fixture service port. tmp_path owns unused launch paths; no GUI
    process is launched. request registers session.close and the removal
    of recipe modules loaded from tmp_path for teardown when given.
    Return the bridge and a Qt-pumping caller that propagates tool failures.
    """
    config = MCPBridgeConfig(
        tool_prefix="",
        server_display_name="measure-test",
        server_instructions="",
        app_name="gui",
        default_port=port,
        mcp_version=82,
        wire_version=WIRE_VERSION,
        pid_file=tmp_path / "unused.pid",
        log_file=tmp_path / "unused.log",
        gui_module="synthetic.measure",
    )

    def resolver(config: MCPBridgeConfig, requested: int | None) -> int:
        return config.default_port if requested is None else requested

    session = MeasureMcpSession(
        config,
        lab_package="synthetic_lab",
        resolve_connect_port=resolver,
        port_is_open=lambda _: True,
    )
    bridge = McpBridge(config)
    session.attach_bridge(bridge)
    if request is not None:
        # Finalizers run last-in first-out: close the session, then drop its recipes.
        request.addfinalizer(partial(forget_modules_under, tmp_path))
        request.addfinalizer(session.close)
    tools = build_measure_tools(
        MeasureToolContext(config, session, resolve_connect_port=resolver),
    )
    return bridge, partial(call_mcp_with_qt, tools)


__all__ = [
    "Fixture",
    "call",
    "call_mcp_with_qt",
    "mcp_client",
    "make_ctx",
    "make_view",
    "open_client",
    "recv_push",
    "recv_response",
    "recv_until",
    "send",
    "Any",  # re-export for type-loose tests
]
