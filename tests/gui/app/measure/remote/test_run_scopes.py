"""Run scope positions, cancel receipts and completion facts cross RPC unchanged."""

from threading import Event

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.app.measure.services.pane_commit import commit_run
from zcu_tools.gui.app.measure.state import RunPaneState

from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._synthetic import SampleAdapter


def test_tab_snapshot_keeps_partial_fact_without_metadata_and_resets_on_replacement(
    form_rpc,
) -> None:
    fixture, tab_id, rpc = form_rpc
    state = fixture.state
    commit_run(
        state,
        tab_id,
        RunPaneState(result=RunRecord(None, object()), stop_requested=True),
    )
    snapshot = fixture.ctrl.tab_control.get_tab_snapshot(tab_id)
    assert snapshot.run is not None
    assert snapshot.run.stop_requested
    response = rpc.call("tab.snapshot", {"tab_id": tab_id})
    assert response["ok"], response
    assert response["result"]["tabs"][0]["result_state"]["stop_requested"] is True
    assert response["result"]["tabs"][0]["raw_data"]["run_id"] is None
    commit_run(state, tab_id, RunPaneState(result=RunRecord(None, object())))
    response = rpc.call("tab.snapshot", {"tab_id": tab_id})
    assert response["ok"], response
    assert response["result"]["tabs"][0]["result_state"]["stop_requested"] is False


def test_scope_rpc_reports_live_branches_and_receipts_of_the_exact_run(
    form_rpc,
) -> None:
    fixture, tab_id, rpc = form_rpc
    forked, release = Event(), Event()
    paths = ["run/schedule#1", "run/schedule#2"]

    def run(cfg: ConfigBase, *, context: RunContext):
        with context.scope.branch("schedule"), context.scope.branch("schedule"):
            forked.set()
            # The test releases this worker after reading both live branches.
            if not release.wait(30):
                raise TimeoutError("forked Run release was not signalled")
        return SampleAdapter.run(cfg, context=context)

    fixture.state.get_tab(tab_id).adapter = Adapter(
        spec=SampleAdapter.spec,
        make_form=SampleAdapter.make_form,
        run=run,
        guide=None,
    )
    handle = {"operation_id": fixture.ctrl.run_analyze_control.start_run(tab_id)}
    try:
        qt_until(forked.is_set, label="Run holds two live schedules")
        position = rpc.call("operation.status_scope", handle)
        assert position["result"] == {"live_paths": paths}
        refused = rpc.call("operation.cancel_scope", {**handle, "scope": "schedule"})
        assert refused["result"] == {
            "accepted": False,
            "reason": "ambiguous",
            "candidates": paths,
        }
        accepted = rpc.call("operation.cancel_scope", {**handle, "scope": paths[1]})
        assert accepted["result"] == {
            "accepted": True,
            "reason": "scope cancellation requested",
            "candidates": [],
        }
    finally:
        release.set()
    qt_until(
        lambda: rpc.call("operation.active", {})["result"] == {"operations": []},
        label="Run terminal delivery",
    )
    assert rpc.call("operation.status_scope", handle)["result"] == {"live_paths": []}
