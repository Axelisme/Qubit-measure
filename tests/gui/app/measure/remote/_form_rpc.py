"""Real RPC dispatch on the test's own thread, without a socket."""

import json
from collections.abc import Callable
from typing import Any

from zcu_tools.gui.app.measure.remote import RemoteControlAdapter
from zcu_tools.gui.remote.errors import RemoteError
from zcu_tools.gui.remote.rpc_endpoint import ClientLink
from zcu_tools.gui.remote.wire import Request


class ImmediateScheduler:
    """Dispatch on the test's current owner thread."""

    def is_owner_thread(self) -> bool:
        return True

    def post(self, callback: Callable[[], None]) -> None:
        callback()

    def call[T](self, callback: Callable[[], T]) -> T:
        return callback()


class FormRpc:
    """Record real dispatch replies without a socket or a rendered window."""

    def __init__(self, remote: RemoteControlAdapter, *, mode: str = "owner") -> None:
        self.remote = remote
        self.link = ClientLink("form-test", token_required=False)
        remote.on_client_open(self.link)
        self.call("control.connect", {"mode": mode})

    def call(self, method: str, params: dict[str, object]) -> dict[str, Any]:
        self.remote.route(self.link, Request("form-request", method, params))
        return json.loads(self.link.outbound.get(timeout=2.0))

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
