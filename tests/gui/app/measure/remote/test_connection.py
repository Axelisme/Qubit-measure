"""Connecting to the GUI: versions, token, method catalog, control and startup."""

import socket
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.remote.wire_version import GUI_VERSION, WIRE_VERSION
from zcu_tools.gui.remote.rpc_endpoint import NdjsonRpcEndpoint

from ._helpers import call, make_view, open_client, recv_response
from ._point_application import PointApplication

pytestmark = pytest.mark.requires_loopback
VERSIONS = {"wire_version": WIRE_VERSION, "gui_version": GUI_VERSION}


def serve(controller: Controller, options: ControlOptions) -> RemoteControlAdapter:
    """Build an RPC service for controller; the caller starts and stops it."""
    return RemoteControlAdapter(
        controller, options, controller.owner_scheduler, render_view=make_view()
    )


@pytest.fixture
def observer(application: PointApplication) -> Iterator[socket.socket]:
    """A second connection that only watches."""
    address = ("127.0.0.1", application.remote.port)
    with socket.create_connection(address) as client:
        params = {"label": "observer", "mode": "readonly"}
        assert call(client, "control.connect", params)["result"]["me"] is False
        yield client


def test_token_is_needed_for_everything_except_the_version(
    application: PointApplication,
) -> None:
    gated = serve(application.controller, ControlOptions(port=0, token="secret"))
    with open_client(gated.start()) as client:
        try:
            versions = call(client, "wire.version")["result"]
            assert versions.items() >= VERSIONS.items()
            for method, params in (
                ("rpc.catalog", {}),
                ("state.readiness", {}),
                ("entry.new", {"name": "intruder"}),
                ("auth", {"token": "wrong"}),
                ("entry.new", {"name": "intruder"}),
            ):
                assert call(client, method, params)["error"]["code"] == "unauthorized"
            assert application.result("entry.info", {})["entry"] is None

            assert call(client, "auth", {"token": "secret"})["ok"]
            assert call(client, "state.readiness")["ok"]
        finally:
            gated.stop()


def test_catalog_describes_methods_that_all_answer(
    application: PointApplication, observer: socket.socket
) -> None:
    application.open_entry()
    methods = {
        entry["method"]: entry
        for entry in call(observer, "rpc.catalog")["result"]["methods"]
    }

    assert "rpc.catalog" not in methods
    run = methods["tab.run_start"]
    assert run["operation_key"] == "tab:{tab_id}"
    assert run["params"]["required"] == ["tab_id"]
    assert methods["soc.info"]["timeout_seconds"] == 5.0
    for method in methods:
        reply = call(observer, method, {})
        if not reply["ok"]:
            code = reply["error"]["code"]
            assert code in {"invalid_params", "precondition_failed"}, (method, reply)


def test_observer_reads_and_moves_the_view_but_cannot_change_anything(
    application: PointApplication, observer: socket.socket
) -> None:
    application.open_entry()
    tab = application.result("tab.new", {"adapter_name": "pointed"})["tab_id"]
    assert call(observer, "entry.info")["result"]["entry"]["name"] == "entry"
    assert call(observer, "tab.set_active", {"tab_id": tab})["ok"]

    edit = {
        "target": {"kind": "tab", "tab_id": tab},
        "ops": [{"path": ["gain"], "value": 0.5}],
    }
    for method, params in (("draft.edit", edit), ("tab.run_start", {"tab_id": tab})):
        error = call(observer, method, params)["error"]
        assert (error["code"], error["reason"]) == ("precondition_failed", "not_holder")
        assert error["data"] == {"holder": "rpc:agent", "locked": False, "online": True}
    application.controller.control_identity.reclaim_local()
    assert application.refusal("draft.edit", edit)["reason"] == "not_holder"
    assert call(observer, "control.status")["result"] == {
        "holder": "gui",
        "locked": True,
        "online": True,
        "me": False,
    }
    draft = application.result("draft.read", {"target": edit["target"]})
    assert isinstance(draft["input"], dict) and draft["input"]["gain"] == 0.1


def test_malformed_request_is_answered_and_the_connection_stays_usable(
    application: PointApplication,
) -> None:
    application.client.sendall(b"not json\n")
    assert recv_response(application.client, "")["error"]["code"] == "invalid_params"
    assert application.refusal("nope", {})["code"] == "unknown_method"
    for params, named in (({}, "'name'"), ({"name": 42}, "'name'"), ({"x": 1}, "x")):
        error = application.refusal("entry.new", params)
        assert error["code"] == "invalid_params"
        assert named in str(error["message"])
    assert application.result("entry.info", {})["entry"] is None


def test_service_listens_on_this_computer_only_unless_a_token_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound: list[object] = []

    class RecordingSocket(socket.socket):
        def bind(self, address, /):
            bound.append(address)
            super().bind(address)

    monkeypatch.setattr(socket, "socket", RecordingSocket)
    local = serve(MagicMock(), ControlOptions(port=0))
    local.start()
    local.stop()
    assert bound == [("127.0.0.1", 0)]
    with pytest.raises(RuntimeError, match="token"):
        serve(MagicMock(), ControlOptions(port=0, allow_external=True))


@pytest.mark.parametrize("failing", ["bind", "announce"])
def test_failed_start_takes_back_what_it_opened(failing: str) -> None:
    controller = MagicMock()
    service = serve(controller, ControlOptions(port=0, app_slug="measure"))
    ports: list[int] = []
    start = NdjsonRpcEndpoint.start

    def start_or_fail(endpoint: NdjsonRpcEndpoint) -> int:
        if failing == "bind":
            raise RuntimeError("cannot start")
        ports.append(start(endpoint))
        return ports[0]

    # Neither step can be made to fail through ControlOptions on a healthy machine.
    with (
        patch.object(NdjsonRpcEndpoint, "start", start_or_fail),
        patch(
            "zcu_tools.gui.remote.control_service.write_session",
            side_effect=RuntimeError("cannot start"),
        ),
        pytest.raises(RuntimeError, match="cannot start"),
    ):
        service.start()

    controller.add_diagnostic_sink.assert_called_once_with(service)
    controller.remove_diagnostic_sink.assert_called_once_with(service)
    for port in ports:
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=5.0)
