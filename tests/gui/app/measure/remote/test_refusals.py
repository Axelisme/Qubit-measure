"""Why a tab action is refused, and what the view shows before one starts."""

import pytest
from zcu_tools.gui.app.measure.services import TabAction
from zcu_tools.gui.app.measure.services.form_contracts import (
    CfgPreconditionError,
    CfgPreconditionReason,
)

from ._point_application import PaneTab, PointApplication

EXCITED: dict[str, object] = {"updates": {"initial_state": "excited"}}


@pytest.fixture
def analyzed(ready_tab: PaneTab) -> PaneTab:
    """A tab with a finished Run and Analyze, so every action is allowed."""
    ready_tab.finish("tab.run_start")
    ready_tab.finish("tab.analyze", **EXCITED)
    return ready_tab


ADMITTED = [
    ("tab.run_start", {}, TabAction.RUN),
    ("tab.load_data", {"data_path": "missing.h5"}, TabAction.LOAD),
    ("tab.analyze", {"updates": {}, "run_operation_id": 999}, TabAction.ANALYZE),
    ("tab.post_analyze", {"updates": {}, "operation_id": 999}, TabAction.POST_ANALYZE),
    ("tab.writeback_apply", {}, TabAction.WRITEBACK),
]


@pytest.mark.parametrize(("method", "params", "action"), ADMITTED)
def test_refused_action_gives_the_reason_the_gui_shows(
    pane_tab: PaneTab, method: str, params: dict[str, object], action: TabAction
) -> None:
    tab = pane_tab
    # Loading only needs an idle tab; the other actions lack a context or a result.
    tab.app.state.set_tab_running(tab.id, running=action is TabAction.LOAD)
    tab.app.view.select_tab_pane.reset_mock()
    shown = tab.app.controller.admit(tab.id, action)
    assert not shown.allowed

    assert tab.refusal(method, **params) == {
        "code": "precondition_failed",
        "message": shown.message,
        "reason": shown.reason,
    }
    tab.app.view.select_tab_pane.assert_not_called()
    tab.app.state.set_tab_running(tab.id, running=False)


def test_shutdown_is_the_first_reason_even_for_an_unknown_tab(
    pane_tab: PaneTab,
) -> None:
    tab = pane_tab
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
        "form": "plan",
        "module_refs": [],
        "paths": [],
        "subtab_id": "analysis",
    }
    methods = application.result("rpc.catalog", {})["methods"]
    assert isinstance(methods, list)
    requests: list[tuple[str, dict[str, object]]] = [
        ("draft.read", {"target": {"kind": "tab", "tab_id": "missing"}}),
        (
            "draft.read",
            {"target": {"kind": "workflow", "form": "plan", "tab_id": "missing"}},
        ),
    ]
    for entry in methods:
        if "tab_id" in entry["params"].get("properties", {}):
            required = set(entry["params"].get("required", ())) - {"tab_id"}
            params = {name: others[name] for name in required}
            requests.append((entry["method"], {**params, "tab_id": "missing"}))

    for method, params in requests:
        error = application.refusal(method, params)
        got = (error["code"], error.get("reason"))
        assert got == ("invalid_params", "unknown_tab"), (method, error)
        assert "'missing'" in str(error["message"])
    checked = {method for method, _ in requests}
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
    analyzed: PaneTab,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    params: dict[str, object],
    pane: str,
    owner: str,
    command: str,
) -> None:
    order: list[object] = []

    def start(*args: object, before_submit=lambda: None, **kwargs: object) -> None:
        before_submit()
        order.append("started")
        raise RuntimeError("programming error")

    # A client sees neither the order of the two steps nor a bug in the command.
    monkeypatch.setattr(getattr(analyzed.app.remote, owner), command, start)
    select = analyzed.app.view.select_tab_pane
    select.side_effect = lambda tab_id, shown: order.append((tab_id, shown))

    # An unplanned failure is not passed off as a refusal the client could fix.
    assert analyzed.refusal(method, **params) == {
        "code": "controller_error",
        "message": "programming error",
    }
    assert order == [(analyzed.id, pane), "started"]

    order.clear()
    select.side_effect = ValueError("no such pane")
    assert analyzed.refusal(method, **params)["message"] == "no such pane"
    assert order == []


def test_save_without_a_result_and_run_with_a_changing_draft_say_so(
    analyzed: PaneTab, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = analyzed.app.open_tab("panes")
    save = analyzed.app.refusal("tab.save_artifacts", {"tab_id": empty})
    assert (save["code"], save["reason"]) == ("precondition_failed", "no_run_result")

    def start(*args: object, **kwargs: object) -> None:
        raise CfgPreconditionError(
            CfgPreconditionReason.REENTRANT_MUTATION,
            "Cannot accept during notification",
            path=("gain",),
            edit_index=2,
        )

    # Requests run one at a time, so no request can arrive during a notification.
    monkeypatch.setattr(analyzed.app.remote.run_analyze_control, "start_run", start)
    assert analyzed.refusal("tab.run_start") == {
        "code": "precondition_failed",
        "message": "Cannot accept during notification",
        "reason": "reentrant_mutation",
        "data": {"path": ["gain"], "edit_index": 2},
    }
