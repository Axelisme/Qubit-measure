"""A refused Run leaves the window as it was."""

import pytest
from zcu_tools.gui.app.measure.ui.main_window import MainWindow
from zcu_tools.gui.session.operation_handles import OperationOutcome
from zcu_tools.gui.session.operation_runner import ExclusionRequest, OperationSpec
from zcu_tools.gui.session.ports import OperationConflictError
from zcu_tools.mcp.measure.session import GuiRpcError

from tests.gui.app.measure._offline_app import draw, experiment, offline_app, press


def test_a_run_refused_by_hardware_or_the_window_keeps_the_view(
    qapp, tmp_path, monkeypatch
):
    shown = experiment(run_figures=lambda plots: draw(plots, "kept"))
    with offline_app(qapp, tmp_path, shown) as (launched, flow, tab_id):
        press(flow, "Run")
        flow.select_tab("Data")
        busy = launched.controller.session_services.runner.open_lease(
            OperationSpec("run", "run", ExclusionRequest(), "other", False, None)
        )
        launched.invoke("connect", {"port": launched.remote.port, "mode": "owner"})
        request = {"method": "tab.run_start", "params": {"tab_id": tab_id}}
        with pytest.raises(GuiRpcError, match="Cannot start run"):
            launched.invoke("rpc_call", request)
        assert flow.tabs("Data").current == "Data"
        flow.select_tab("Run")
        with pytest.raises(OperationConflictError):
            launched.controller.run_analyze_control.start_run(tab_id)
        assert flow.legends().texts == ("kept",)
        busy.settle(OperationOutcome("finished"))
        monkeypatch.delattr(MainWindow, "select_tab_pane")
        with pytest.raises(GuiRpcError):
            launched.invoke("rpc_call", request)
        assert flow.legends().texts == ("kept",), "No page to show, so no run"
