"""One MCP connection takes a tab from opening to a saved, closed measurement."""

from pathlib import Path
from typing import Any

import pytest

from ._helpers import mcp_client
from ._point_application import PointApplication


def test_one_connection_runs_analyzes_writes_back_saves_and_closes(
    application: PointApplication, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    application.prepare_run()
    port = application.remote.port
    bridge, invoke = mcp_client(port, tmp_path, request=request)
    request.addfinalizer(bridge.disconnect)

    def rpc(method: str, **params: object) -> dict[str, Any]:
        return invoke("rpc_call", {"method": method, "params": params})

    status = invoke("connect", {"port": port})["status"]
    assert status["soc"]["connected"] is True
    tab = rpc("tab.new", adapter_name="panes")["tab_id"]

    run = rpc("tab.run_start", tab_id=tab)["handle"]
    assert invoke("wait", {"op": run, "timeout": 30})["status"] == "finished"
    analyzed = invoke("tab_analyze", {"tab": tab, "timeout": 30})
    assert analyzed["status"] == "finished"

    target = "$qubit.ext.pane_sample.score"
    preview = rpc("tab.writeback_preview", tab_id=tab, subtab_id="analysis")
    assert target in [item["target_name"] for item in preview["items"]]
    applied = rpc("tab.writeback_apply", tab_id=tab, names=[target])
    assert [item["value"] for item in applied["items"]] == [1.0]
    assert "pane_sample" in str(rpc("context.snapshot"))

    saved = rpc("tab.save_artifacts", tab_id=tab)
    paths = [
        Path(file["path"])
        for artifact in saved["artifacts"].values()
        for file in artifact["files"]
    ]
    assert paths and all(path.is_file() for path in paths)

    # Saved data needs no permission to discard.
    assert invoke("tab_close", {"tab": tab}) == {"closed": tab}
    assert rpc("tab.list_all")["tabs"] == []
