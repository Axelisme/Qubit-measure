"""Local UI and remote-facing controller facets share the reload lifecycle."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue
from unittest.mock import MagicMock

import pytest
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.catalog import CatalogReloadError
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.remote import (
    ControlOptions,
    RemoteControlAdapter,
)
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.app.measure.ui.exp_tab_widget import ExpTabWidget
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.types import SessionEnv

from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._reload_fakes import Loader, NewAdapter, OldAdapter
from tests.gui.app.measure.remote._helpers import (
    open_client,
    recv_response,
    send,
)
from tests.program._profiles import load_soccfg


@dataclass
class WindowApp:
    ctrl: Controller
    window: MainWindow
    state: State
    loader: Loader
    dialogs: RecordingDialogPresenter


@pytest.fixture
def window_app(qapp, tmp_path: Path) -> Iterator[WindowApp]:
    state = State(SessionEnv(parameters=None, soc=None, soccfg=None))
    registry = Registry()
    registry.register("demo", OldAdapter)
    loader = Loader()
    ctrl = Controller(
        state=state,
        registry=registry,
        view=None,
        bus=BaseEventBus(),
        catalog_loader=loader,
        project_root=str(tmp_path),
    )
    dialogs = RecordingDialogPresenter()
    window = MainWindow(ctrl, templates=lambda: {}, dialog_presenter=dialogs)
    ctrl.add_view(window)
    window.show()
    try:
        yield WindowApp(ctrl, window, state, loader, dialogs)
    finally:
        ctrl.close()
        window.dispose()
        qapp.processEvents()


def test_reload_button_cancellation_and_successful_restore(
    window_app: WindowApp,
) -> None:
    app = window_app
    first = app.ctrl.tab_control.new_tab("demo")
    app.ctrl.tab_control.new_tab("demo")
    app.window.select_tab_pane(first, None)
    driver = ComponentDriver(app.window)
    app.dialogs.queue_destructive_confirm(False)
    driver.select_menu("More ▾", ("Reload experiments",))
    assert app.ctrl.tab_control.list_tab_ids()[0] == first
    assert app.loader.loads == 0
    app.dialogs.queue_destructive_confirm(True)
    driver.select_menu("More ▾", ("Reload experiments",))
    assert app.loader.loads == 1
    assert len(app.ctrl.tab_control.list_tab_ids()) == 2
    assert first not in app.ctrl.tab_control.list_tab_ids()
    assert (
        app.window.get_view_snapshot()["active_tab_id"]
        == app.ctrl.tab_control.list_tab_ids()[0]
    )
    assert app.window.view_tab_ids() == app.ctrl.tab_control.list_tab_ids()
    app.dialogs.assert_no_unexpected_messages()


def test_reload_returns_to_the_tab_chosen_while_an_agent_held_control(
    window_app: WindowApp,
) -> None:
    app = window_app
    first = app.ctrl.tab_control.new_tab("demo")
    app.ctrl.tab_control.new_tab("demo")
    app.ctrl.control_identity.connect("client", "agent", "owner")
    app.window.select_tab_pane(first, None)
    app.ctrl.control_identity.toggle_local()
    app.dialogs.queue_destructive_confirm(True)

    app.window.reload_experiments()

    assert (
        app.window.get_view_snapshot()["active_tab_id"]
        == (app.ctrl.tab_control.list_tab_ids()[0])
    )


def test_restored_valid_tab_reenables_run_without_an_extra_form_action(
    window_app: WindowApp,
) -> None:
    app = window_app
    app.ctrl.entry_control.new_entry(EntryRequest("reload"))
    app.ctrl.entry_control.new_point(
        PointCreateRequest("point", "", CommandOrigin("gui"))
    )
    app.ctrl.session_services.soc_connection.install_soc(MagicMock(), load_soccfg())
    driver = ComponentDriver(app.window)
    driver.select_menu("New Tab ▾", ("demo",))
    driver.enter_text(object_name="form.input.knob", value="11")
    assert driver.observe("Run").enabled
    app.dialogs.queue_destructive_confirm(True)
    driver.select_menu("More ▾", ("Reload experiments",))
    assert driver.status().text == "Restored 1 experiment tabs"
    assert driver.observe(object_name="form.input.knob").text == "11"
    assert driver.observe("Run").enabled, driver.observe("Run").tooltip
    app.dialogs.assert_no_unexpected_messages()


class RenamedCfg(ConfigBase):
    """The reloaded experiment replaced knob, so saved knob input has no place."""

    level: int = 3


def install_renamed_experiment(
    loader: Loader, make_form: Callable[[FormContext], Form[ConfigBase]]
) -> None:
    """Make the next reload replace demo with an adapter that renamed its field."""
    loader.candidate = Registry()
    loader.candidate.register(
        "demo",
        Adapter(
            spec=replace(NewAdapter.spec, cfg_type=RenamedCfg),
            make_form=make_form,
            run=NewAdapter.run,
            guide=None,
            analysis=NewAdapter.analysis,
            post_analysis=NewAdapter.post_analysis,
        ),
    )


def test_reload_status_counts_tabs_whose_fields_were_reset(
    window_app: WindowApp, caplog: pytest.LogCaptureFixture
) -> None:
    app = window_app
    app.ctrl.entry_control.new_entry(EntryRequest("reload"))
    app.ctrl.entry_control.new_point(
        PointCreateRequest("point", "", CommandOrigin("gui"))
    )
    app.ctrl.session_services.soc_connection.install_soc(MagicMock(), load_soccfg())
    app.ctrl.tab_control.new_tab("demo")
    install_renamed_experiment(app.loader, lambda ctx: Form(RenamedCfg, {}))
    driver = ComponentDriver(app.window)
    app.dialogs.queue_destructive_confirm(True)
    driver.select_menu("More ▾", ("Reload experiments",))

    assert driver.status().text == (
        "Restored 1 experiment tabs; tabs with fields reset to defaults: 1 (see log)"
    )
    assert "demo" in caplog.text and "knob" in caplog.text
    assert driver.observe("Run").enabled, driver.observe("Run").tooltip
    app.dialogs.assert_no_unexpected_messages()


def test_reload_and_retry_status_each_count_their_own_restored_tabs(
    window_app: WindowApp,
) -> None:
    app = window_app
    app.ctrl.tab_control.new_tab("demo")
    app.ctrl.tab_control.new_tab("demo")
    calls = 0

    def make_form(ctx: FormContext) -> Form[ConfigBase]:
        nonlocal calls
        del ctx
        calls += 1
        if calls == 2:
            raise ValueError("missing calibration")
        return Form(RenamedCfg, {})

    install_renamed_experiment(app.loader, make_form)
    driver = ComponentDriver(app.window)
    app.dialogs.queue_destructive_confirm(True)
    driver.select_menu("More ▾", ("Reload experiments",))

    app.dialogs.consume_message_containing("critical", "missing calibration")
    expected = (
        "Restored 1 experiment tabs; tabs with fields reset to defaults: 1 (see log)"
    )
    assert driver.status().text == expected
    app.window.show_status_message("another message")
    driver.select_menu("More ▾", ("Retry skipped tabs (1)",))
    assert driver.status().text == expected
    assert len(app.ctrl.tab_control.list_tab_ids()) == 2
    app.dialogs.assert_no_unexpected_messages()


def test_reload_recovery_keeps_the_shown_tab_on_screen(window_app: WindowApp) -> None:
    app = window_app
    skipped, shown, _last = (app.ctrl.tab_control.new_tab("demo") for _ in range(3))
    app.ctrl.cfg_resources.lookup(shown).write({("knob",): 42})
    app.window.select_tab_pane(shown, None)
    calls = 0

    def fail_first(ctx: FormContext) -> Form[ConfigBase]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("missing calibration")
        return NewAdapter.make_form(ctx)

    app.loader.candidate = Registry()
    app.loader.candidate.register(
        "demo",
        Adapter(
            spec=NewAdapter.spec, make_form=fail_first, run=NewAdapter.run, guide=None
        ),
    )

    def shown_knob() -> object:
        tab_id = app.window.get_view_snapshot()["active_tab_id"]
        assert tab_id is not None and tab_id not in (skipped, shown)
        return app.ctrl.cfg_resources.lookup(tab_id).input.data["knob"]

    app.loader.failure = CatalogReloadError("broken import")
    app.dialogs.queue_destructive_confirm(True)
    app.window.reload_experiments()
    app.dialogs.consume_message_containing("critical", "broken import")

    app.loader.failure = None
    app.window.reload_experiments()
    app.dialogs.consume_message_containing("critical", "missing calibration")
    assert shown_knob() == 42

    app.window.retry_skipped_experiment_tabs()
    assert len(app.ctrl.tab_control.list_tab_ids()) == 3
    assert shown_knob() == 42
    app.dialogs.assert_no_unexpected_messages()


def test_catalog_failure_retry_button_reuses_original_snapshot(
    window_app: WindowApp,
) -> None:
    app = window_app
    app.ctrl.tab_control.new_tab("demo")
    app.loader.failure = CatalogReloadError("broken import")
    app.dialogs.queue_destructive_confirm(True)
    app.window.reload_experiments()
    assert app.ctrl.tab_control.list_tab_ids() == []
    app.dialogs.consume_message_containing("critical", "broken import")
    driver = ComponentDriver(app.window)
    app.loader.failure = None
    driver.select_menu("More ▾", ("Retry reload",))
    assert len(app.ctrl.tab_control.list_tab_ids()) == 1
    app.dialogs.assert_no_unexpected_messages()


def test_remote_facing_facets_cannot_reenter_during_import(
    window_app: WindowApp,
) -> None:
    app = window_app
    previous = app.ctrl.tab_control.new_tab("demo")
    assert app.ctrl.cfg_resources.lookup(previous).input.data == {"knob": 7}

    def during_load() -> None:
        with pytest.raises(FailedPreconditionError, match="reload"):
            app.ctrl.tab_control.new_tab("demo")
        with pytest.raises(FailedPreconditionError, match="reload"):
            app.ctrl.run_analyze_control.start_run(previous)
        with pytest.raises(FailedPreconditionError, match="reload"):
            app.ctrl.run_analyze_control.load_tab_result(previous, "unused.h5")

    app.loader.during_load = during_load
    app.dialogs.queue_destructive_confirm(True)
    app.window.reload_experiments()
    assert len(app.ctrl.tab_control.list_tab_ids()) == 1
    app.dialogs.assert_no_unexpected_messages()


def test_cancel_after_shutdown_settles_restores_experiment_access(
    window_app: WindowApp, qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = window_app
    previous = app.ctrl.tab_control.new_tab("demo")
    unsaved = False
    operations = 1
    monkeypatch.setattr(ExpTabWidget, "has_unsaved_data", lambda self: unsaved)
    monkeypatch.setattr(app.ctrl, "active_operation_count", lambda: operations)

    def settle(on_closed: Callable[[], None]) -> None:
        nonlocal unsaved, operations
        with pytest.raises(FailedPreconditionError):
            app.ctrl.tab_control.new_tab("demo")
        unsaved = True
        operations = 0
        on_closed()

    driver = MagicMock()
    driver.begin.side_effect = settle
    monkeypatch.setattr(app.ctrl, "_shutdown_driver", driver)
    app.dialogs.queue_confirm(True)
    app.dialogs.queue_destructive_confirm(False)
    app.window.close()
    qapp.processEvents()

    driver.begin.assert_called_once()
    assert [call.kind for call in app.dialogs.calls] == [
        "confirm",
        "destructive_confirm",
    ]
    assert app.window.isVisible()
    assert app.ctrl.tab_control.list_tab_ids() == [previous]
    assert app.ctrl.tab_control.new_tab("demo") != previous
    app.ctrl.prepare_experiment_reload()
    app.dialogs.assert_no_unexpected_messages()


def test_shutdown_begin_failure_restores_access(
    window_app: WindowApp, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = window_app
    driver = MagicMock()
    driver.begin.side_effect = RuntimeError("shutdown failed")
    monkeypatch.setattr(app.ctrl, "_shutdown_driver", driver)
    with pytest.raises(RuntimeError, match="shutdown failed"):
        app.ctrl.begin_shutdown(lambda: None)
    app.ctrl.tab_control.new_tab("demo")
    app.ctrl.prepare_experiment_reload()


class ObservedOwnerScheduler(QtOwnerScheduler):
    """Observe queue admission without dispatching inside the reload callback."""

    def __init__(self) -> None:
        super().__init__()
        self.record = False
        self.posted: Queue[None] = Queue()

    def post(self, callback: Callable[[], None]) -> None:
        super().post(callback)
        if self.record:
            self.posted.put(None)


@pytest.mark.parametrize("request_kind", ["gone", "new"])
def test_remote_requests_queued_during_reload_use_fresh_state(
    window_app: WindowApp, request_kind: str
) -> None:
    app = window_app
    previous = app.ctrl.tab_control.new_tab("demo")
    cfg = app.ctrl.cfg_resources.lookup(previous)
    cfg.write({("knob",): 8})
    scheduler = ObservedOwnerScheduler()
    remote = RemoteControlAdapter(
        controller=app.ctrl,
        opts=ControlOptions(port=0),
        owner_scheduler=scheduler,
        render_view=app.window,
    )
    port = remote.start()
    owner_client_id = "reload-test-owner"
    try:
        with open_client(port) as client:
            send(client, {"id": "ready", "method": "tab.list_all", "params": {}})
            assert recv_response(client, "ready")["ok"]
            send(client, {"id": "release", "method": "control.release", "params": {}})
            assert recv_response(client, "release")["ok"]

            def during_load() -> None:
                app.ctrl.control_identity.connect(owner_client_id, "agent", "owner")
                assert app.ctrl.control_identity.status().holder == "rpc:agent"
                scheduler.record = True
                params: dict[str, object] = {"tab_id": previous}
                method = "tab.close"
                if request_kind == "new":
                    method = "tab.new"
                    params = {"adapter_name": "demo"}
                send(client, {"id": "queued", "method": method, "params": params})
                scheduler.posted.get(timeout=3)
                scheduler.record = False
                # No event pumping: the command is admitted but not executed.
                assert app.ctrl.tab_control.list_tab_ids() == []

            app.loader.during_load = during_load
            app.dialogs.queue_destructive_confirm(True)
            app.window.reload_experiments()
            restored = app.ctrl.tab_control.list_tab_ids()
            assert len(restored) == 1
            assert previous not in restored
            reply = recv_response(client, "queued")
            if request_kind == "new":
                assert reply["ok"]
                created = reply["result"]["tab_id"]
                assert app.ctrl.tab_control.list_tab_ids() == [*restored, created]
                assert app.state.get_tab(created).adapter is NewAdapter
            else:
                assert not reply["ok"]
                assert app.ctrl.tab_control.list_tab_ids() == restored
                assert reply["error"]["reason"] == "unknown_tab"
            app.dialogs.assert_no_unexpected_messages()
    finally:
        app.ctrl.control_identity.disconnect(owner_client_id)
        remote.stop()
