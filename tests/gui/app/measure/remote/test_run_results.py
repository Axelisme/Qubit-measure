"""Which Run a tab's result came from, and refusing a result that was replaced."""

import base64

from ._helpers import await_operation
from ._point_application import PaneTab

EXCITED: dict[str, object] = {"updates": {"initial_state": "excited"}}


def test_snapshot_names_the_run_that_made_the_result(ready_tab: PaneTab) -> None:
    tab, app = ready_tab, ready_tab.app
    empty: dict[str, object] = {
        "revision": 0,
        "available": False,
        "source_path": None,
        "source_operation_id": None,
        "stop_requested": False,
    }
    assert tab.snapshot()["result_state"] == empty

    first = tab.finish("tab.run_start")
    tab.finish("tab.analyze")
    before = tab.snapshot()
    result = before["result_state"]
    assert (result["available"], result["source_operation_id"]) == (True, first)
    assert before["analysis_state"]["available"] is True

    tab.run.release.clear()
    second = tab.start("tab.run_start")
    during = tab.snapshot()
    assert during["interaction"]["is_running"] is True
    assert app.result("tab.list_all", {})["running_tab_id"] == tab.id
    assert during["result_state"]["available"] is False
    assert during["result_state"]["source_operation_id"] is None
    stopping = app.result("operation.cancel", {"operation_id": second})
    assert stopping == {"status": "cancelling"}
    tab.run.release.set()
    await_operation(app.client, second)

    stopped = tab.snapshot()
    partial = stopped["result_state"]
    assert (partial["available"], partial["stop_requested"]) == (True, True)
    assert partial["source_operation_id"] == second
    assert stopped["analysis_state"]["available"] is False

    tab.finish("tab.run_start")
    replaced = tab.snapshot()["result_state"]
    assert replaced["stop_requested"] is False
    assert 0 < result["revision"] < partial["revision"] < replaced["revision"]

    saved = tab.result("tab.save_artifacts", artifacts=["data"])["artifacts"]
    assert isinstance(saved, dict)
    path = saved["data"]["files"][0]["path"]
    tab.result("tab.load_data", data_path=path)
    loaded = tab.snapshot()["result_state"]
    assert loaded["source_path"] == path
    assert loaded["source_operation_id"] is None


def test_failed_run_leaves_no_result_but_says_which_run_failed(
    ready_tab: PaneTab,
) -> None:
    ready_tab.run.error = InterruptedError("stopped before any acquisition")
    operation_id = ready_tab.start("tab.run_start")

    ended = await_operation(ready_tab.app.client, operation_id)["result"]

    assert (ended["reason"], ended["status"]) == ("completed", "failed")
    assert "stopped before any acquisition" in ended["error"]["message"]
    snapshot = ready_tab.snapshot()
    state = snapshot["result_state"]
    assert (state["available"], state["source_operation_id"]) == (False, operation_id)
    assert snapshot["raw_data"] == {"run_id": None, "saved": False}


def test_replaced_result_is_neither_shown_nor_analyzed(ready_tab: PaneTab) -> None:
    tab, view = ready_tab, ready_tab.app.view
    old_run = tab.finish("tab.run_start")
    old_analysis = tab.finish("tab.analyze", **EXCITED)
    run = tab.finish("tab.run_start")
    analysis = tab.finish("tab.analyze", **EXCITED)
    view.reset_mock()
    before = tab.snapshot()

    run_figure = {"subtab_id": "run"}
    analysis_figure = {"subtab_id": "analysis"}
    for method, params in (
        ("tab.get_figure", {**run_figure, "run_operation_id": old_run}),
        ("tab.get_figure", {**analysis_figure, "operation_id": old_analysis}),
        (
            "tab.get_figure",
            {**analysis_figure, "operation_id": old_analysis, "name": "fit"},
        ),
        ("tab.analyze", {"run_operation_id": old_run}),
        ("tab.post_analyze", {"operation_id": old_analysis}),
        ("tab.post_analyze", {"run_operation_id": old_run}),
        ("tab.get_analyze_result", {"operation_id": old_analysis}),
    ):
        error = tab.refusal(method, **params)
        assert error["code"] == "precondition_failed", (method, error)
        assert error["reason"] == "result_superseded", (method, error)
    assert tab.snapshot() == before
    assert tab.app.result("operation.active", {}) == {"operations": []}
    view.select_tab_pane.assert_not_called()
    view.take_figure_screenshot_for_subtab.assert_not_called()

    shown = tab.result("tab.get_figure", **run_figure, run_operation_id=run)
    png = base64.b64decode(str(shown["png_b64"]), validate=True)
    assert (png[:4], shown["bytes"]) == (b"\x89PNG", len(png))
    view.take_figure_screenshot_for_subtab.assert_called_once_with(tab.id, "run")
    named = {**analysis_figure, "operation_id": analysis, "name": "fit"}
    assert base64.b64decode(str(tab.result("tab.get_figure", **named)["png_b64"]))
    tab.finish("tab.analyze", run_operation_id=run, **EXCITED)
    summary = tab.result("tab.get_analyze_result")["summary"]
    assert summary == {"initial_state": "excited"}


def test_figure_request_that_contradicts_itself_is_refused(ready_tab: PaneTab) -> None:
    run = ready_tab.finish("tab.run_start")
    for params in (
        {"subtab_id": "data"},
        {"subtab_id": "analysis", "run_operation_id": run},
        {"subtab_id": "run", "operation_id": run},
        {"subtab_id": "run", "operation_id": run, "run_operation_id": run},
        {"subtab_id": "analysis", "name": "fit"},
    ):
        error = ready_tab.refusal("tab.get_figure", **params)
        assert error["code"] == "invalid_params", params
    ready_tab.app.view.take_figure_screenshot_for_subtab.assert_not_called()


def test_reading_tabs_or_failing_to_open_a_file_changes_no_tab(
    ready_tab: PaneTab,
) -> None:
    app = ready_tab.app
    other = app.open_tab("pointed")
    app.view.get_view_snapshot.return_value = {"active_tab_id": other}
    app.view.select_tab_pane.reset_mock()
    listed = app.result("tab.list_all", {})
    assert listed == {
        "tabs": [
            {"tab_id": ready_tab.id, "adapter_name": "panes", "is_running": False},
            {"tab_id": other, "adapter_name": "pointed", "is_running": False},
        ],
        "active_tab_id": other,
        "running_tab_id": None,
    }
    snapshots = app.result("tab.snapshot", {})["tabs"]
    assert isinstance(snapshots, list)
    assert [tab["tab_id"] for tab in snapshots] == [ready_tab.id, other]

    missing = {"adapter_name": "panes", "data_path": "missing.h5"}
    error = app.refusal("tab.open_file", missing)
    assert error["reason"] == "data_file_read_failed"
    assert app.result("tab.list_all", {}) == listed
    app.view.select_tab_pane.assert_not_called()

    app.result("tab.set_active", {"tab_id": ready_tab.id})
    app.view.select_tab_pane.assert_called_once_with(ready_tab.id, None)
