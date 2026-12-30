"""Why a tab action is refused, and what the view shows before one starts."""

from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest
from zcu_tools.gui.app.measure.registry import RegisteredAdapter
from zcu_tools.gui.app.measure.services import TabAction
from zcu_tools.gui.app.measure.services.form_contracts import (
    CfgPreconditionError,
    CfgPreconditionReason,
)

from tests.gui.app.measure._pane_adapter import PaneAdapter
from tests.program._profiles import load_soccfg

from ._helpers import await_operation
from ._point_application import PointApplication

EXCITED: dict[str, object] = {"updates": {"initial_state": "excited"}}


@pytest.fixture
def application_adapters() -> dict[str, RegisteredAdapter]:
    return {"panes": PaneAdapter}


@dataclass
class Tab:
    """One open tab and the view its actions select a pane in."""

    app: PointApplication
    id: str
    view: MagicMock

    def refusal(self, method: str, params: dict[str, object]) -> dict[str, object]:
        return self.app.refusal(method, {"tab_id": self.id, **params})

    def finish(self, method: str, params: dict[str, object]) -> None:
        """Start an operation and wait until it has succeeded."""
        started = self.app.result(method, {"tab_id": self.id, **params})
        operation_id = started["operation_id"]
        assert isinstance(operation_id, int)
        reply = await_operation(self.app.client, operation_id)
        assert reply["result"]["status"] == "finished", reply


@pytest.fixture
def tab(application: PointApplication) -> Tab:
    tab_id = application.result("tab.new", {"adapter_name": "panes"})["tab_id"]
    assert isinstance(tab_id, str)
    view = application.remote.render_view
    assert isinstance(view, MagicMock)
    return Tab(application, tab_id, view)


@pytest.fixture
def analyzed(tab: Tab) -> Tab:
    """A tab with a finished Run and Analyze, so every action is allowed."""
    app = tab.app
    app.open_entry()
    context = app.controller.context_control
    context.add_component("Q1", "fake/drive/a", {}, point=None)
    context.apply_aliases({"qubit": "Q1"}, point=None)
    app.result("point.new", {"label": "base"})
    connection = app.controller.session_services.soc_connection
    connection.install_soc(MagicMock(), load_soccfg())
    app.result("tab.reset_cfg", {"tab_id": tab.id})
    tab.finish("tab.run_start", {})
    tab.finish("tab.analyze", EXCITED)
    return tab


ADMITTED = [
    ("tab.run_start", {}, TabAction.RUN),
    ("tab.load_data", {"data_path": "missing.h5"}, TabAction.LOAD),
    ("tab.analyze", {"updates": {}, "run_operation_id": 999}, TabAction.ANALYZE),
    ("tab.post_analyze", {"updates": {}, "operation_id": 999}, TabAction.POST_ANALYZE),
    ("tab.writeback_apply", {}, TabAction.WRITEBACK),
]


@pytest.mark.parametrize(("method", "params", "action"), ADMITTED)
def test_refused_action_gives_the_reason_the_gui_shows(
    tab: Tab, method: str, params: dict[str, object], action: TabAction
) -> None:
    # Loading only needs an idle tab; the other actions lack a context or a result.
    tab.app.state.set_tab_running(tab.id, running=action is TabAction.LOAD)
    tab.view.select_tab_pane.reset_mock()
    shown = tab.app.controller.admit(tab.id, action)
    assert not shown.allowed

    assert tab.refusal(method, params) == {
        "code": "precondition_failed",
        "message": shown.message,
        "reason": shown.reason,
    }
    tab.view.select_tab_pane.assert_not_called()
    tab.app.state.set_tab_running(tab.id, running=False)


def test_shutdown_is_the_first_reason_even_for_an_unknown_tab(tab: Tab) -> None:
    tab.app.controller.begin_shutdown(lambda: None)
    try:
        for method, params, _ in ADMITTED:
            for tab_id in (tab.id, "missing"):
                error = tab.app.refusal(method, {"tab_id": tab_id, **params})
                assert error["reason"] == "experiment_unavailable", (method, tab_id)
    finally:
        tab.app.controller.abort_shutdown()


def test_every_method_names_an_unknown_tab(application: PointApplication) -> None:
    others: dict[str, object] = {
        "data_path": "missing.h5",
        "module_refs": [],
        "paths": [],
        "subtab_id": "analysis",
    }
    methods = application.result("rpc.catalog", {})["methods"]
    assert isinstance(methods, list)
    checked = set()
    for entry in methods:
        required = entry["params"].get("required", [])
        method = entry["method"]
        if "tab_id" not in required or method.startswith("workflow."):
            continue
        params = {name: others[name] for name in required if name != "tab_id"}
        error = application.refusal(method, {**params, "tab_id": "missing"})
        assert (error["code"], error["reason"]) == ("invalid_params", "unknown_tab"), (
            method,
            error,
        )
        assert "'missing'" in str(error["message"])
        checked.add(method)
    assert {method for method, _, _ in ADMITTED} < checked


@pytest.mark.parametrize(
    ("method", "params", "pane", "owner", "command"),
    [
        ("tab.run_start", {}, "run", "run_analyze_control", "start_run"),
        ("tab.analyze", EXCITED, "analysis", "run_analyze_control", "analyze"),
        (
            "tab.post_analyze",
            {"updates": {}},
            "post_analysis",
            "run_analyze_control",
            "start_post_analyze",
        ),
        (
            "tab.writeback_apply",
            {"subtab_id": "analysis", "names": ["$qubit.ext.pane_sample.score"]},
            "analysis",
            "writeback_control",
            "submit_writeback",
        ),
        ("tab.save_artifacts", {}, "data", "save_control", "save_artifacts"),
    ],
)
def test_action_shows_its_pane_first_and_never_starts_without_it(
    analyzed: Tab,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    params: dict[str, object],
    pane: str,
    owner: str,
    command: str,
) -> None:
    order: list[object] = []

    def start(*args: object, **kwargs: object) -> None:
        order.append("started")
        raise RuntimeError("programming error")

    monkeypatch.setattr(getattr(analyzed.app.remote, owner), command, start)
    select = analyzed.view.select_tab_pane
    select.side_effect = lambda tab_id, shown: order.append((tab_id, shown))

    # An unplanned failure is not passed off as a refusal the client could fix.
    assert analyzed.refusal(method, params) == {
        "code": "controller_error",
        "message": "programming error",
    }
    assert order == [(analyzed.id, pane), "started"]

    order.clear()
    select.side_effect = ValueError("no such pane")
    assert analyzed.refusal(method, params)["message"] == "no such pane"
    assert order == []


def test_save_without_a_result_and_run_with_a_changing_draft_say_so(
    tab: Tab, analyzed: Tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tab.app.result("tab.new", {"adapter_name": "panes"})["tab_id"]
    save = tab.app.refusal("tab.save_artifacts", {"tab_id": empty})
    assert (save["code"], save["reason"]) == ("precondition_failed", "no_run_result")

    def start(*args: object, **kwargs: object) -> None:
        raise CfgPreconditionError(
            CfgPreconditionReason.REENTRANT_MUTATION,
            "Cannot accept during notification",
            path=("gain",),
            edit_index=2,
        )

    monkeypatch.setattr(analyzed.app.remote.run_analyze_control, "start_run", start)
    assert analyzed.refusal("tab.run_start", {}) == {
        "code": "precondition_failed",
        "message": "Cannot accept during notification",
        "reason": "reentrant_mutation",
        "data": {"path": ["gain"], "edit_index": 2},
    }
