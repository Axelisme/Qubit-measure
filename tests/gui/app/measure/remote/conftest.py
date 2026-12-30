"""Fixtures shared only by real point and context-snapshot socket contracts."""

from collections.abc import Generator, Iterator
from pathlib import Path

import pytest
from zcu_tools.cfg_model import TemplateDef
from zcu_tools.gui.app.measure.adapter import SessionEnv
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import RegisteredAdapter, Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus

from tests.gui.app.measure.remote._helpers import make_view
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry

from ._form_rpc import FormRpc, ImmediateScheduler
from ._helpers import Fixture, open_client
from ._point_application import GatedRun, PaneTab, PointAdapter, PointApplication


@pytest.fixture(scope="module")
def point_models() -> Generator[None]:
    before = registry_state()
    try:
        register_fakes()
        installed = registry_state()
        yield
        assert registry_state() == installed, "point RPC module polluted registries"
    finally:
        restore_registry(before)


@pytest.fixture
def point_registry_guard(request: pytest.FixtureRequest) -> Generator[None]:
    before = registry_state()
    yield
    assert registry_state() == before, f"registry polluter: {request.node.nodeid}"


@pytest.fixture
def application_templates() -> dict[str, TemplateDef]:
    return {}


@pytest.fixture
def gated_run() -> GatedRun:
    return GatedRun()


@pytest.fixture
def application_adapters(gated_run: GatedRun) -> dict[str, RegisteredAdapter]:
    return {"pointed": PointAdapter, "panes": gated_run.adapter}


@pytest.fixture
def application(
    qapp,
    tmp_path: Path,
    point_models,
    point_registry_guard,
    application_templates,
    application_adapters,
) -> Generator[PointApplication]:
    registry = Registry(templates=application_templates)
    for name, adapter in application_adapters.items():
        registry.register(name, adapter)
    state = State(SessionEnv(parameters=None, soc=None, soccfg=None))
    controller = Controller(
        state, registry, None, BaseEventBus(), project_root=str(tmp_path)
    )
    remote = RemoteControlAdapter(
        controller,
        ControlOptions(port=0, app_slug=""),
        controller.owner_scheduler,
        render_view=make_view(),
    )
    client = open_client(remote.start())
    try:
        yield PointApplication(state, controller, remote, client)
    finally:
        client.close()
        remote.stop()
        controller.close()
        for tab_id in tuple(state.list_tab_ids()):
            controller.tab_control.close_tab(tab_id)
        qapp.processEvents()


@pytest.fixture
def pane_tab(application: PointApplication, gated_run: GatedRun) -> Iterator[PaneTab]:
    """An open tab of the gated adapter, without an entry or a board."""
    yield PaneTab(application, application.open_tab("panes"), gated_run)
    # The application waits for its workers, so a held Run must end first.
    gated_run.release.set()


@pytest.fixture
def ready_tab(pane_tab: PaneTab) -> PaneTab:
    """A tab that can Run, Analyze, write back and Save."""
    pane_tab.app.prepare_run()
    pane_tab.result("tab.reset_cfg")
    pane_tab.app.view.reset_mock()
    return pane_tab


@pytest.fixture
def fx(qapp, tmp_path):
    fixture = Fixture(active_label="recipe-test", project_root=str(tmp_path))
    fixture.start()
    yield fixture
    fixture.stop()
    qapp.processEvents()


@pytest.fixture
def form_rpc(tmp_path, qapp) -> Iterator[tuple[Fixture, str, FormRpc]]:
    fixture = Fixture(project_root=str(tmp_path / "project"))
    tab_id = fixture.ctrl.tab_control.new_tab("fake")
    remote = RemoteControlAdapter(
        fixture.ctrl,
        ControlOptions(port=0),
        ImmediateScheduler(),
        render_view=fixture.view,
    )
    rpc = FormRpc(remote)
    try:
        yield fixture, tab_id, rpc
    finally:
        fixture.ctrl.close()
        fixture.ctrl.tab_control.close_tab(tab_id)
        remote.on_client_close(rpc.link, on_owner_thread=True)
