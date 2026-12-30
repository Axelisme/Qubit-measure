"""Real parameter-container application shared by the RPC contract tests."""

from collections.abc import Mapping
from dataclasses import dataclass
from socket import socket
from threading import Event
from typing import Any
from unittest.mock import MagicMock

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import RegisteredAdapter
from zcu_tools.gui.app.measure.remote import RemoteControlAdapter
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.session.context_types import EntryInfo, EntryRequest

from tests.experiment._saving_support import SavingCfg, SavingResult
from tests.gui.app.measure._pane_adapter import PaneAdapter, saving_run
from tests.gui.app.measure._synthetic import SampleAdapter
from tests.program._profiles import load_soccfg

from ._helpers import await_operation, recv_response, send

PointAdapter = Adapter(
    spec=SampleAdapter.spec,
    make_form=SampleAdapter.make_form,
    run=SampleAdapter.run,
    guide=None,
    analysis=SampleAdapter.analysis,
    post_analysis=SampleAdapter.post_analysis,
)


class GatedRun:
    """A PaneAdapter Run that a test can hold halfway or make fail.

    Clear release before starting to hold the Run; entered is set once it has
    begun. The Run then stands in two nested scopes, both named schedule. error,
    when set, is raised instead of returning a record.
    """

    def __init__(self) -> None:
        self.entered = Event()
        self.release = Event()
        self.release.set()
        self.error: Exception | None = None

    @property
    def adapter(self) -> RegisteredAdapter:
        return Adapter(
            spec=PaneAdapter.spec,
            make_form=PaneAdapter.make_form,
            run=self._run,
            guide=None,
            analysis=PaneAdapter.analysis,
            post_analysis=PaneAdapter.post_analysis,
        )

    def _run(
        self, cfg: SavingCfg, *, context: RunContext
    ) -> RunRecord[SavingCfg, SavingResult]:
        with context.scope.branch("schedule"), context.scope.branch("schedule"):
            self.entered.set()
            if not self.release.wait(30):
                raise TimeoutError("the test did not release its Run")
        if self.error is not None:
            raise self.error
        return saving_run(cfg, context=context)


@dataclass
class PointApplication:
    state: State
    controller: Controller
    remote: RemoteControlAdapter
    client: socket

    @property
    def view(self) -> MagicMock:
        """The stand-in for the window that RPC selects panes and renders in."""
        view = self.remote.render_view
        assert isinstance(view, MagicMock)
        return view

    def rpc(self, method: str, params: Mapping[str, object]) -> dict[str, object]:
        send(
            self.client,
            {"id": "point-contract", "method": method, "params": dict(params)},
        )
        return recv_response(self.client, "point-contract")

    def result(self, method: str, params: Mapping[str, object]) -> dict[str, object]:
        reply = self.rpc(method, params)
        assert reply["ok"] is True, reply
        result = reply["result"]
        assert isinstance(result, dict)
        return result

    def refusal(self, method: str, params: Mapping[str, object]) -> dict[str, object]:
        """Return the error of a call that must be refused."""
        reply = self.rpc(method, params)
        assert reply["ok"] is False, reply
        error = reply["error"]
        assert isinstance(error, dict)
        return error

    def open_entry(self) -> EntryInfo:
        self.controller.entry_control.new_entry(EntryRequest("entry"))
        info = self.controller.context_control.get_entry_info()
        assert info is not None
        return info

    def prepare_run(self) -> None:
        """Open an entry and a point, bind $qubit and install an offline board."""
        self.open_entry()
        context = self.controller.context_control
        context.add_component("Q1", "fake/drive/a", {}, point=None)
        context.apply_aliases({"qubit": "Q1"}, point=None)
        self.result("point.new", {"label": "base"})
        connection = self.controller.session_services.soc_connection
        connection.install_soc(MagicMock(), load_soccfg())

    def open_tab(self, adapter: str) -> str:
        tab_id = self.result("tab.new", {"adapter_name": adapter})["tab_id"]
        assert isinstance(tab_id, str)
        return tab_id


@dataclass
class PaneTab:
    """One open tab of the gated PaneAdapter, driven over RPC."""

    app: PointApplication
    id: str
    run: GatedRun

    def result(self, method: str, **params: object) -> dict[str, object]:
        return self.app.result(method, {"tab_id": self.id, **params})

    def refusal(self, method: str, **params: object) -> dict[str, object]:
        return self.app.refusal(method, {"tab_id": self.id, **params})

    def start(self, method: str, **params: object) -> int:
        operation_id = self.result(method, **params)["operation_id"]
        assert isinstance(operation_id, int)
        return operation_id

    def finish(self, method: str, **params: object) -> int:
        """Start an operation and return its number once it has succeeded."""
        operation_id = self.start(method, **params)
        reply = await_operation(self.app.client, operation_id)
        assert reply["result"]["status"] == "finished", reply
        return operation_id

    def snapshot(self) -> dict[str, Any]:
        tabs = self.result("tab.snapshot")["tabs"]
        assert isinstance(tabs, list)
        [tab] = tabs
        return tab
