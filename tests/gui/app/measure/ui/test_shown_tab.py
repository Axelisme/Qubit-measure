"""The visible experiment tab lives in the window and needs no control to change."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from qtpy.QtWidgets import QTabWidget
from zcu_tools.gui.app.measure.adapter import SessionEnv
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.app.measure.ui.exp_tab_widget import ExpTabWidget
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.event_bus import BaseEventBus

from tests.gui.app.measure._reload_fakes import Loader, OldAdapter
from tests.gui.app.measure.remote._form_rpc import FormRpc, ImmediateScheduler


@dataclass
class AgentSession:
    """A real window whose control an in-process agent holds, with tabs a and b."""

    ctrl: Controller
    window: MainWindow
    rpc: FormRpc
    a: str
    b: str

    def shown(self) -> str:
        """Return the tab whose page is on screen, from Qt rather than from RPC."""
        [page] = [w for w in self.window.findChildren(ExpTabWidget) if w.isVisible()]
        return page.tab_id

    def result(self, method: str, **params: object) -> dict[str, object]:
        reply = self.rpc.call(method, params)
        assert reply["ok"], reply
        return reply["result"]


@pytest.fixture
def agent(qapp, tmp_path: Path) -> Iterator[AgentSession]:
    registry = Registry()
    registry.register("demo", OldAdapter)
    ctrl = Controller(
        state=State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        registry=registry,
        view=None,
        bus=BaseEventBus(),
        catalog_loader=Loader(),
        project_root=str(tmp_path),
    )
    window = MainWindow(ctrl, templates=lambda: {})
    ctrl.add_view(window)
    window.show()
    remote = RemoteControlAdapter(
        ctrl, ControlOptions(port=0), ImmediateScheduler(), render_view=window
    )
    a, b = ctrl.tab_control.new_tab("demo"), ctrl.tab_control.new_tab("demo")
    rpc = FormRpc(remote)
    try:
        yield AgentSession(ctrl, window, rpc, a, b)
    finally:
        remote.on_client_close(rpc.link, on_owner_thread=True)
        ctrl.close()
        window.dispose()
        qapp.processEvents()


def test_set_active_shows_the_tab_after_the_view_moved_elsewhere(
    agent: AgentSession,
) -> None:
    agent.result("tab.set_active", tab_id=agent.a)
    agent.result("tab.set_active", tab_id=agent.b)
    agent.result("tab.refresh_sources", tab_id=agent.a)
    assert agent.shown() == agent.a

    agent.result("tab.set_active", tab_id=agent.b)

    assert agent.shown() == agent.b
    assert agent.result("tab.list_all")["active_tab_id"] == agent.b


def test_set_active_returns_from_the_workflow_tabs(agent: AgentSession) -> None:
    agent.window.toggle_workflows()

    agent.result("tab.set_active", tab_id=agent.b)

    assert agent.shown() == agent.b


def test_set_active_needs_no_control(agent: AgentSession) -> None:
    agent.ctrl.control_identity.toggle_local()
    assert not agent.rpc.call("tab.new", {"adapter_name": "demo"})["ok"]

    agent.result("tab.set_active", tab_id=agent.a)

    assert agent.shown() == agent.a


def test_user_switches_tabs_while_the_agent_holds_control(agent: AgentSession) -> None:
    assert agent.ctrl.control_identity.status().holder.startswith("rpc:")
    page = next(
        w for w in agent.window.findChildren(ExpTabWidget) if w.tab_id == agent.a
    )
    tabs = next(
        w for w in agent.window.findChildren(QTabWidget) if w.indexOf(page) >= 0
    )

    tabs.setCurrentWidget(page)

    assert agent.shown() == agent.a
    assert agent.result("tab.list_all")["active_tab_id"] == agent.a
