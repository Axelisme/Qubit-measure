"""Real RPC dispatch on the test's own thread, without a socket."""

import json
from collections.abc import Callable
from typing import Any

import pytest
from zcu_tools.gui.app.measure.controller import Controller, RenderView
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.remote.errors import RemoteError
from zcu_tools.gui.remote.rpc_endpoint import ClientLink
from zcu_tools.gui.remote.wire import Request

from tests.gui.app.measure.remote._helpers import make_view


class ImmediateScheduler:
    """Dispatch on the test's current owner thread."""

    def is_owner_thread(self) -> bool:
        return True

    def post(self, callback: Callable[[], None]) -> None:
        callback()

    def call[T](self, callback: Callable[[], T]) -> T:
        return callback()


class FormRpc:
    """A client of controller's real RPC dispatch, without a socket.

    view shows what commands do; omitted, a recording stand-in takes them.
    """

    def __init__(
        self,
        controller: Controller,
        view: RenderView | None = None,
        *,
        mode: str = "owner",
    ) -> None:
        self.controller = controller
        self._remote = RemoteControlAdapter(
            controller,
            ControlOptions(port=0),
            ImmediateScheduler(),
            render_view=make_view() if view is None else view,
        )
        self._link = ClientLink("form-test", token_required=False)
        self._remote.on_client_open(self._link)
        self.call("control.connect", {"mode": mode})

    def close(self) -> None:
        self._remote.on_client_close(self._link, on_owner_thread=True)

    def call(self, method: str, params: dict[str, object]) -> dict[str, Any]:
        self._remote.route(self._link, Request("form-request", method, params))
        return json.loads(self._link.outbound.get(timeout=2.0))

    def result(self, method: str, **params: object) -> dict[str, Any]:
        """Return the reply's result, or raise its error as an MCP client sees it."""
        reply = self.call(method, params)
        if reply["ok"]:
            return reply["result"]
        error = reply["error"]
        raise RemoteError(
            error["code"],
            error["message"],
            reason=error.get("reason"),
            data=error.get("data"),
        )

    def refusal(self, method: str, **params: object) -> RemoteError:
        """Return the error that method must answer with."""
        with pytest.raises(RemoteError) as refused:
            self.result(method, **params)
        return refused.value
