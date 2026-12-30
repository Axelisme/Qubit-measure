"""Which pane a multi-stage writeback shows, and the requests it refuses."""

from unittest.mock import MagicMock

import pytest
from zcu_tools.gui.app.measure.remote.handlers.writeback import (
    h_tab_writeback_apply,
)
from zcu_tools.gui.app.measure.writeback import Submission
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError


@pytest.mark.parametrize(
    "panes", [("analysis",), ("post_analysis",), ("analysis", "post_analysis")]
)
def test_writeback_shows_the_last_pane_it_writes_before_editing_drafts(panes):
    adapter = MagicMock()
    order = []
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
    assert order == [("t", panes[-1]), "write"]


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
