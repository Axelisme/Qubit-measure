"""RemoteControlAdapter transport / dispatch / query tests.

Each test spins up a real TCP socket on an ephemeral loopback port and drives
a fixture Controller (already wired up with a fake adapter). The Qt event loop
is not freely running under pytest, so a helper interleaves
``QApplication.processEvents()`` between socket reads to give marshalled
handlers a chance to execute.
"""

from __future__ import annotations

import socket
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from qtpy.QtCore import QTimer
from zcu_tools.gui.app.measure.remote import (
    ControlOptions,
    RemoteControlAdapter,
)
from zcu_tools.gui.app.measure.remote.wire_version import (
    GUI_VERSION,
    WIRE_VERSION,
)
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.mcp.core.bridge import McpBridge, MCPBridgeConfig
from zcu_tools.mcp.measure.assembly import build_measure_tools
from zcu_tools.mcp.measure.session import MeasureMcpSession
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

from tests.gui._qt_waits import qt_until

from ._helpers import call as _raw_call
from ._helpers import call_mcp_with_qt as _call_mcp_with_qt
from ._helpers import (
    observe_run_inputs,
    recv_push,
    recv_response,
    recv_until,
    reset_inbox,
)
from ._remote_core_support import (
    RemoteCoreFixture as _Fixture,
)
from ._remote_core_support import (
    open_client as _open_client,
)
from ._remote_core_support import (
    recv_response as _recv_response,
)
from ._remote_core_support import (
    send as _send,
)


@pytest.fixture()
def fx(tmp_path, qapp):
    f = _Fixture(project_root=str(tmp_path / "project"))
    f.start()
    yield f
    f.stop()


pytestmark = pytest.mark.uses_wall_clock


def test_service_binds_loopback_only(tmp_path, qapp, monkeypatch):
    addresses: list[tuple[str, int]] = []
    original_socket = socket.socket

    class RecordingSocket(original_socket):
        def bind(self, address):
            # Observe the OS socket boundary and still perform the real bind.
            addresses.append(address)
            return super().bind(address)

    monkeypatch.setattr(socket, "socket", RecordingSocket)
    fixture = _Fixture(project_root=str(tmp_path / "project"))
    fixture.start()
    try:
        assert addresses == [("127.0.0.1", 0)]
        with _open_client(fixture.service.port) as client:
            assert client.getpeername() == ("127.0.0.1", fixture.service.port)
            assert _raw_call(client, "state.has_active_context")["result"] == {
                "value": True
            }
    finally:
        fixture.stop()


def test_external_requires_token(qapp):
    with pytest.raises(RuntimeError, match="token"):
        RemoteControlAdapter(
            controller=MagicMock(),
            opts=ControlOptions(port=0, allow_external=True),
            owner_scheduler=QtOwnerScheduler(),
        )


def test_unknown_method_returns_error_code(fx):
    sock = _open_client(fx.service.port)
    try:
        _send(sock, {"id": "1", "method": "nope", "params": {}})
        resp = _recv_response(sock)
        assert resp["ok"] is False
        assert resp["error"]["code"] == "unknown_method"
    finally:
        sock.close()


def test_catalog_exposes_live_params_and_policy_on_the_control_socket(fx):
    sock = _open_client(fx.service.port)
    try:
        _send(sock, {"id": "catalog", "method": "rpc.catalog", "params": {}})
        reply = _recv_response(sock)
        assert reply["ok"] is True
        methods = {entry["method"]: entry for entry in reply["result"]["methods"]}
        assert "rpc.catalog" not in methods
        assert methods["adapter.guide"]["exposure"] == "rpc"
        assert methods["adapter.guide"]["tool_names"] == []
        assert methods["adapter.guide"]["params"]["required"] == ["adapter_name"]
        assert methods["soc.info"]["exposure"] == "rpc"
        assert methods["soc.info"]["timeout_seconds"] == 5.0
        assert methods["tab.run_start"]["exposure"] == "rpc"
        assert methods["tab.run_start"]["tool_names"] == []
        assert methods["tab.run_start"]["operation_key"] == "tab:{tab_id}"

        _send(sock, {"id": "bad", "method": "adapter.guide", "params": {}})
        assert _recv_response(sock)["error"]["code"] == "invalid_params"
    finally:
        sock.close()


def test_tab_new_list_close_roundtrip(fx):
    sock = _open_client(fx.service.port)
    try:
        _send(
            sock, {"id": "1", "method": "tab.new", "params": {"adapter_name": "fake"}}
        )
        resp = _recv_response(sock)
        assert resp["ok"] is True, resp
        tab_id = resp["result"]["tab_id"]
        assert tab_id

        # tab.list_all returns the named shape {tabs, active_tab_id, running_tab_id}
        # where tabs is a list of {tab_id, adapter_name, is_running} objects.
        _send(sock, {"id": "2", "method": "tab.list_all", "params": {}})
        resp = _recv_response(sock)
        assert resp["ok"] is True
        tabs_list = resp["result"]["tabs"]
        ids = [t["tab_id"] for t in tabs_list]
        assert tab_id in ids

        _send(sock, {"id": "3", "method": "tab.close", "params": {"tab_id": tab_id}})
        resp = _recv_response(sock)
        assert resp["ok"] is True

        _send(sock, {"id": "4", "method": "tab.list_all", "params": {}})
        resp = _recv_response(sock)
        assert resp["result"]["tabs"] == []  # no tabs open
    finally:
        sock.close()


def test_invalid_typed_request_rejected(fx):
    sock = _open_client(fx.service.port)
    try:
        # missing 'kind'
        _send(sock, {"id": "1", "method": "soc.connect", "params": {}})
        resp = _recv_response(sock)
        assert resp["ok"] is False
        assert resp["error"]["code"] == "invalid_params"

        # wrong type for native entry name
        _send(
            sock,
            {
                "id": "2",
                "method": "entry.new",
                "params": {"name": 42},
            },
        )
        resp = _recv_response(sock)
        assert resp["ok"] is False
        assert resp["error"]["code"] == "invalid_params"
    finally:
        sock.close()


@pytest.mark.parametrize("operation_id", [True, "1", 1.5, None])
def test_cancel_rejects_invalid_operation_id_over_socket(fx, operation_id):
    sock = _open_client(fx.service.port)
    try:
        _send(
            sock,
            {
                "id": "invalid-cancel",
                "method": "operation.cancel",
                "params": {"operation_id": operation_id},
            },
        )
        reply = _recv_response(sock)
        assert reply["ok"] is False
        assert reply["error"]["code"] == "invalid_params"
    finally:
        sock.close()


def test_wire_version_reported(fx):
    sock = _open_client(fx.service.port)
    try:
        _send(sock, {"id": "1", "method": "wire.version", "params": {}})
        resp = _recv_response(sock)
        assert resp["ok"] is True
        assert resp["result"]["wire_version"] == WIRE_VERSION
        # The handshake also reports the (independent) GUI code revision.
        assert resp["result"]["gui_version"] == GUI_VERSION
    finally:
        sock.close()


def test_wire_version_is_no_auth(tmp_path, qapp):
    # wire.version is a handshake probe: it must answer before auth even on a
    # token-gated service, so a caller can detect a stale process on connect.
    f = _Fixture(
        ControlOptions(port=0, token="s3cr3t"), project_root=str(tmp_path / "project")
    )
    f.start()
    try:
        sock = _open_client(f.service.port)
        try:
            _send(sock, {"id": "1", "method": "wire.version", "params": {}})
            resp = _recv_response(sock)
            assert resp["ok"] is True
            assert resp["result"]["wire_version"] == WIRE_VERSION

            # A normal method is still gated.
            _send(sock, {"id": "2", "method": "state.has_active_context", "params": {}})
            assert _recv_response(sock)["error"]["code"] == "unauthorized"
        finally:
            sock.close()
    finally:
        f.stop()


def test_token_gated_when_set(tmp_path, qapp):
    f = _Fixture(
        ControlOptions(port=0, token="s3cr3t"), project_root=str(tmp_path / "project")
    )
    f.start()
    try:
        sock = _open_client(f.service.port)
        try:
            # Before auth: non-auth method rejected.
            _send(sock, {"id": "1", "method": "state.has_active_context", "params": {}})
            resp = _recv_response(sock)
            assert resp["ok"] is False
            assert resp["error"]["code"] == "unauthorized"

            # Bad token rejected.
            _send(sock, {"id": "2", "method": "auth", "params": {"token": "wrong"}})
            resp = _recv_response(sock)
            assert resp["ok"] is False
            assert resp["error"]["code"] == "unauthorized"

            # Good token authenticates.
            _send(sock, {"id": "3", "method": "auth", "params": {"token": "s3cr3t"}})
            assert _recv_response(sock)["ok"] is True

            _send(sock, {"id": "4", "method": "state.has_active_context", "params": {}})
            assert _recv_response(sock)["ok"] is True
        finally:
            sock.close()
    finally:
        f.stop()


def test_measure_connect_authenticates_and_reconnects_to_token_gated_gui(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZCU_MCP_CALL_LOG", "0")
    # This test owns authentication, not the unrelated status orientation reads.
    monkeypatch.setattr("zcu_tools.mcp.measure.tools_lifecycle.status", lambda *_: {})
    first = _Fixture(
        ControlOptions(port=0, token="test-secret"),
        project_root=str(tmp_path / "project"),
    )
    port = first.start()
    config = MCPBridgeConfig(
        tool_prefix="",
        server_display_name="measure-test",
        server_instructions="",
        app_name="gui",
        default_port=port,
        mcp_version=80,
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
    tools = build_measure_tools(
        MeasureToolContext(config, session, resolve_connect_port=resolver)
    )
    call = partial(_call_mcp_with_qt, tools)

    second: _Fixture | None = None
    try:
        for credential in (None, "wrong"):
            args: dict[str, Any] = {"port": port}
            if credential is not None:
                args["token"] = credential
            with pytest.raises(RuntimeError) as exc_info:
                call("connect", args)
            assert getattr(exc_info.value, "reason", None) == "unauthorized"
        assert call("connect", {"port": port, "token": "test-secret"})["port"] == port
        assert call("rpc_list", {"domain": "adapter"})["methods"]

        first.stop()
        second = _Fixture(
            ControlOptions(port=port, token="test-secret"),
            project_root=str(tmp_path / "reconnected-project"),
        )
        assert second.start() == port
        # first.stop() closes the old transport; its reader publishes disconnection.
        qt_until(lambda: not bridge.is_connected, label="transport disconnect")
        assert not bridge.is_connected
        assert call("rpc_list", {"domain": "adapter"})["methods"]
    finally:
        bridge.disconnect()
        first.stop()
        if second is not None:
            second.stop()


def test_shutdown_closes_clients(fx):
    sock = _open_client(fx.service.port)
    try:
        fx.service.stop()
        # After stop, the service closes the client socket. Depending on
        # timing the peer observes either a clean EOF (recv -> b"") or a
        # reset (ConnectionResetError); both mean "socket is gone".
        sock.setblocking(True)
        sock.settimeout(30.0)
        try:
            data = sock.recv(4096)
        except (ConnectionResetError, ConnectionAbortedError, OSError):
            data = b""
        assert data == b""
    finally:
        sock.close()


def test_malformed_json_returns_invalid_params(fx):
    sock = _open_client(fx.service.port)
    try:
        sock.sendall(b"not json\n")
        resp = _recv_response(sock)
        assert resp["ok"] is False
        assert resp["error"]["code"] == "invalid_params"
    finally:
        sock.close()


def test_run_start_then_finishes(fx):
    """Drive a fake adapter from open to its real remote operation terminal."""
    sock = _open_client(fx.service.port)
    try:
        _send(
            sock, {"id": "1", "method": "tab.new", "params": {"adapter_name": "fake"}}
        )
        tab_id = _recv_response(sock)["result"]["tab_id"]
        observe_run_inputs(
            fx, tab_id, lambda method, params: _raw_call(sock, method, params)["result"]
        )

        _send(
            sock,
            {
                "id": "2",
                "method": "tab.run_start",
                "params": {
                    "tab_id": tab_id,
                },
            },
        )
        started = _recv_response(sock)
        assert started["ok"] is True

        # The submitted fake Run must complete; await the real remote operation terminal.
        terminal = _raw_call(
            sock,
            "operation.await",
            {"operation_id": started["result"]["operation_id"], "timeout": 30},
        )
        assert terminal["result"] == {"reason": "completed", "status": "finished"}

        _send(sock, {"id": "3", "method": "tab.snapshot", "params": {"tab_id": tab_id}})
        snap = _recv_response(sock)
        assert snap["ok"] is True
        # tab.snapshot always returns {tabs: [...]} (a single tab_id → a one-element list).
        tab_snapshot = snap["result"]["tabs"][0]
        assert tab_snapshot["interaction"]["has_run_result"] is True
    finally:
        sock.close()


@pytest.mark.requires_loopback
def test_socket_reader_preserves_fragmented_frames_and_parked_pushes(qapp):
    """Readiness is not a full frame; unmatched pushes and trailing bytes survive."""
    reader, writer = socket.socketpair()
    with reader, writer:
        reset_inbox(reader)
        try:
            writer.sendall(b'\n{"event":"notice","payload":1}\n{"id":"one","ok":')
            QTimer.singleShot(
                0, lambda: writer.sendall(b'true}\n{"id":"two","ok":true}\n')
            )
            assert recv_response(reader, "one") == {"id": "one", "ok": True}
            assert recv_push(reader, "notice") == {"event": "notice", "payload": 1}
            assert recv_response(reader, "two") == {"id": "two", "ok": True}
        finally:
            reset_inbox(reader)


@pytest.mark.requires_loopback
@pytest.mark.parametrize(
    "frame", [b"[]", b"null", b"7"], ids=["array", "null", "scalar"]
)
@pytest.mark.parametrize(
    "receiver",
    [
        pytest.param(partial(recv_response, rid="one"), id="response"),
        pytest.param(partial(recv_push, event="notice"), id="push"),
        pytest.param(
            partial(
                recv_until, accept=lambda message: message == {"id": "one", "ok": True}
            ),
            id="until",
        ),
    ],
)
def test_socket_reader_rejects_non_object_frames(
    qapp, frame: bytes, receiver: Callable[[socket.socket], dict[str, object]]
):
    reader, writer = socket.socketpair()
    with reader, writer:
        reset_inbox(reader)
        try:
            # Matching tails make a missing rejection fail without the watchdog.
            writer.sendall(frame + b'\n{"id":"one","ok":true}\n{"event":"notice"}\n')
            with pytest.raises(ValueError, match="JSON object"):
                receiver(reader)
        finally:
            reset_inbox(reader)


@pytest.mark.requires_loopback
def test_socket_reader_reports_eof_before_matching_frame(qapp):
    reader, writer = socket.socketpair()
    with reader, writer:
        reset_inbox(reader)
        try:
            writer.sendall(b'{"id":"incomplete"')
            writer.shutdown(socket.SHUT_WR)
            with pytest.raises(AssertionError, match="peer closed"):
                recv_response(reader, "incomplete")
        finally:
            reset_inbox(reader)


@pytest.mark.requires_loopback
def test_socket_reader_propagates_matcher_failure(qapp):
    def broken_matcher(_message):
        raise ValueError("matcher failed")

    reader, writer = socket.socketpair()
    with reader, writer:
        reset_inbox(reader)
        try:
            writer.sendall(b'{"id":"one"}\n')
            with pytest.raises(ValueError, match="matcher failed"):
                recv_until(reader, broken_matcher)
        finally:
            reset_inbox(reader)
