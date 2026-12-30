"""Explicit write commands select the view before starting their mutation."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from zcu_tools.experiment.artifacts import SaveReport
from zcu_tools.gui.app.measure.adapter import AnalysisMode
from zcu_tools.gui.app.measure.remote.handlers.analysis import (
    h_tab_analyze,
    h_tab_post_analyze,
)
from zcu_tools.gui.app.measure.remote.handlers.run_save import (
    h_tab_run_start,
    h_tab_save_artifacts,
)
from zcu_tools.gui.app.measure.remote.handlers.writeback import (
    h_tab_writeback_apply,
)
from zcu_tools.gui.app.measure.services import AdmissionDecision, TabAction
from zcu_tools.gui.app.measure.writeback import Submission
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.context_types import CommandOrigin


@dataclass
class Params:
    threshold: float = 0.5


@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize(
    "handler,pane,method",
    [
        (h_tab_run_start, "run", "start_run"),
        (h_tab_analyze, "analysis", "analyze"),
        (h_tab_post_analyze, "post_analysis", "start_post_analyze"),
    ],
)
def test_write_follow_precedes_mutation_and_headless_still_works(
    handler, pane, method, headless
):
    adapter = MagicMock()
    control = adapter.run_analyze_control
    control.get_tab_snapshot.return_value = SimpleNamespace(
        interaction=None,
        artifacts=(),
        run=None,
        capabilities=SimpleNamespace(analysis=AnalysisMode.FIT),
        analysis=SimpleNamespace(params=Params(), has_writeback_draft=False),
        post_analysis=SimpleNamespace(
            params=Params(), has_writeback_draft=False, result=None, has_result=False
        ),
    )
    adapter.tab_control.get_running_tab_id.return_value = None
    owner = control
    order = []
    if headless:
        adapter.render_view = None
    else:
        adapter.render_view.select_tab_pane.side_effect = lambda tab, selected: (
            order.append((tab, selected))
        )
    getattr(owner, method).side_effect = lambda *args, **kwargs: (
        order.append("mutation") or MagicMock()
    )
    handler(
        adapter,
        {
            "tab_id": "t",
            "updates": {},
            "edits": [],
            "agent_edit": True,
        },
    )
    assert order == (["mutation"] if headless else [("t", pane), "mutation"])


@pytest.mark.parametrize("headless", [False, True])
def test_save_selects_data_before_start_and_supports_headless(headless):
    adapter = MagicMock()
    order = []
    if headless:
        adapter.render_view = None
    else:
        adapter.render_view.select_tab_pane.side_effect = lambda tab, pane: (
            order.append((tab, pane))
        )

    def save(*args, **kwargs):
        order.append("save")
        return SaveReport(run_id="run-t", outputs=())

    adapter.save_control.save_artifacts.side_effect = save
    adapter.tab_control.get_tab_snapshot.return_value = SimpleNamespace(artifacts=())
    result = h_tab_save_artifacts(
        adapter,
        {
            "tab_id": "t",
            "artifacts": "all",
            "run_operation_id": None,
            "operation_id": None,
            "comment": None,
        },
    )
    assert result == {"run_id": "run-t", "artifacts": {}}
    assert order == (["save"] if headless else [("t", "data"), "save"])


def test_failed_save_view_selection_does_not_start_save():
    adapter = MagicMock()
    adapter.render_view.select_tab_pane.side_effect = ValueError("unavailable pane")
    with pytest.raises(ValueError, match="unavailable pane"):
        h_tab_save_artifacts(
            adapter,
            {
                "tab_id": "t",
                "artifacts": "all",
                "run_operation_id": None,
                "operation_id": None,
                "comment": None,
            },
        )
    adapter.save_control.save_artifacts.assert_not_called()


@pytest.mark.parametrize(
    "panes", [("analysis",), ("post_analysis",), ("analysis", "post_analysis")]
)
@pytest.mark.parametrize("headless", [False, True])
def test_writeback_shows_the_last_pane_it_writes_before_editing_drafts(panes, headless):
    adapter = MagicMock()
    order = []
    if headless:
        adapter.render_view = None
    else:
        adapter.render_view.select_tab_pane.side_effect = lambda tab, selected: (
            order.append((tab, selected))
        )

    def write(*args):
        order.append("write")
        return Submission(())

    adapter.writeback_control.submit_writeback.side_effect = write
    stages = [{"subtab_id": pane, "ids": ["param-1"]} for pane in panes]
    assert h_tab_writeback_apply(adapter, {"tab_id": "t", "stages": stages}) == {
        "status": "completed",
        "items": [],
        "error": None,
    }
    assert order == (["write"] if headless else [("t", panes[-1]), "write"])


def test_malformed_complex_value_is_invalid_params() -> None:
    edit = {"id": "param-1", "value": {"__complex__": [1]}}
    stage = {"subtab_id": "analysis", "ids": ["param-1"], "edits": [edit]}
    with pytest.raises(RemoteError, match="__complex__|component") as caught:
        h_tab_writeback_apply(MagicMock(), {"tab_id": "tab", "stages": [stage]})
    assert caught.value.code is ErrorCode.INVALID_PARAMS


@pytest.mark.parametrize("extra", [{"names": ["x"]}, {"subtab_id": "analysis"}])
def test_writeback_refuses_two_ways_of_choosing_items(extra):
    adapter = MagicMock()
    with pytest.raises(RemoteError, match="stages excludes") as caught:
        h_tab_writeback_apply(adapter, {"tab_id": "t", "stages": [], **extra})
    assert caught.value.code is ErrorCode.INVALID_PARAMS
    adapter.writeback_control.submit_writeback.assert_not_called()


@pytest.mark.parametrize("pane", ["analysis", "post_analysis"])
@pytest.mark.parametrize(
    ("reason", "message", "code", "wire_reason"),
    [
        ("unknown_tab", "Unknown tab", ErrorCode.INVALID_PARAMS, ""),
        (
            "experiment_unavailable",
            "Experiments are unavailable during reload or shutdown",
            ErrorCode.PRECONDITION_FAILED,
            "experiment_unavailable",
        ),
        (
            "no_context",
            "No active context",
            ErrorCode.PRECONDITION_FAILED,
            "no_context",
        ),
        (
            "no_analyze_result",
            "No primary analyze result",
            ErrorCode.PRECONDITION_FAILED,
            "no_analyze_result",
        ),
        ("tab_busy", "Tab is busy", ErrorCode.PRECONDITION_FAILED, "tab_busy"),
    ],
)
def test_denied_writeback_does_not_follow_or_write(
    pane, reason, message, code, wire_reason
):
    """Every WRITEBACK denial precedes view selection and draft mutation."""
    adapter = MagicMock()
    adapter.ctrl.admit.return_value = AdmissionDecision(False, reason, message)
    with pytest.raises(RemoteError) as caught:
        h_tab_writeback_apply(
            adapter,
            {"tab_id": "t", "stages": [{"subtab_id": pane, "ids": ["param-1"]}]},
        )
    error = caught.value
    assert (error.code, error.message, error.reason, error.data) == (
        code,
        "unknown tab_id: 't'" if reason == "unknown_tab" else message,
        wire_reason,
        None,
    )
    adapter.ctrl.admit.assert_called_once_with("t", TabAction.WRITEBACK)
    adapter.render_view.select_tab_pane.assert_not_called()
    adapter.writeback_control.submit_writeback.assert_not_called()


def test_failed_writeback_view_selection_leaves_draft_untouched():
    adapter = MagicMock()
    adapter.render_view.select_tab_pane.side_effect = ValueError("unavailable pane")
    with pytest.raises(ValueError, match="unavailable pane"):
        h_tab_writeback_apply(
            adapter,
            {"tab_id": "t", "stages": [{"subtab_id": "analysis", "ids": ["param-1"]}]},
        )
    adapter.writeback_control.submit_writeback.assert_not_called()


def test_run_forwards_without_editing_sources():
    adapter = MagicMock()
    adapter.render_view = None
    adapter.run_analyze_control.start_run.return_value = 19
    assert h_tab_run_start(adapter, {"tab_id": "t"}) == {"operation_id": 19}
    adapter.run_analyze_control.start_run.assert_called_once_with(
        "t",
        origin=CommandOrigin("mcp"),
    )


def test_failed_view_selection_does_not_start_an_operation():
    adapter = MagicMock()
    failure = ValueError("unavailable pane")
    adapter.render_view.select_tab_pane.side_effect = failure
    with pytest.raises(ValueError, match="unavailable pane") as caught:
        h_tab_run_start(
            adapter,
            {
                "tab_id": "t",
            },
        )
    assert caught.value is failure
    adapter.run_analyze_control.start_run.assert_not_called()
