"""apply_writeback writes the current drafts of a real writeback owner by name."""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from zcu_tools.mcp.measure.session import GuiRpcError

from ._recipe_writeback_support import WritebackGui
from ._support import MeasureClient, make_client

FIRST, SECOND = "general.ext.first", "general.ext.second"
DESTINATION = {"entry_name": "entry", "point": "point"}
PRIMARY_ROW = {
    "subtab_id": "analysis",
    "id": "param-1",
    "kind": "parameter",
    "target": FIRST,
    "value": 20.0,
    "destination": DESTINATION,
}
POST_ROW = PRIMARY_ROW | {
    "subtab_id": "post_analysis",
    "target": SECOND,
    "value": 30.0,
}


@pytest.fixture
def connect(tmp_path: Path) -> Iterator[Callable[[WritebackGui], MeasureClient]]:
    clients: list[MeasureClient] = []

    def create(gui: WritebackGui) -> MeasureClient:
        clients.append(make_client(tmp_path, gui.respond))
        return clients[-1]

    yield create
    for client in clients:
        client.context.session.close()


def writeback_calls(client: MeasureClient) -> list[str]:
    """Return the writeback RPC methods the tool sent, in order."""
    return [method for method, _ in client.transport.sent if method.startswith("tab.")]


@pytest.mark.parametrize(
    ("arguments", "rows"),
    [
        ({}, [PRIMARY_ROW, POST_ROW]),
        ({"stage": None, "items": None}, [PRIMARY_ROW, POST_ROW]),
        ({"items": [SECOND, FIRST]}, [PRIMARY_ROW, POST_ROW]),
        ({"items": [SECOND]}, [POST_ROW]),
        ({"items": []}, []),
        ({"stage": "primary"}, [PRIMARY_ROW]),
        ({"stage": "post", "items": [SECOND]}, [POST_ROW]),
    ],
)
def test_apply_writes_chosen_names_in_pane_order_and_reports_stored_values(
    writeback_gui: Callable[[bool, bool], WritebackGui],
    connect: Callable[[WritebackGui], MeasureClient],
    arguments: dict[str, object],
    rows: list[dict[str, object]],
) -> None:
    gui = writeback_gui(False, False)
    # An unchecked box only affects the operator's own Apply button.
    gui.owner.submit(
        gui.writeback_control.set_writeback_item_for_pane,
        "tab-1",
        "analysis",
        "param-1",
        selected=False,
    ).result()
    client = connect(gui)
    receipt = client.call("apply_writeback", {"tab": "tab-1", **arguments})
    assert receipt["status"] == "completed"
    assert receipt["error"] is None
    assert list(receipt["items"]) == rows
    current = gui.read_context()
    for row in (PRIMARY_ROW, POST_ROW):
        stored = current.lookup(str(row["target"]))
        assert stored.present == (row in rows)
        assert not stored.present or stored.value == row["value"]
    assert writeback_calls(client) == ["tab.writeback_apply"]


@pytest.mark.parametrize(
    ("items", "message"),
    [
        (["absent"], "Unknown writeback item names: absent"),
        ([FIRST, FIRST], "Repeated writeback item names"),
        (FIRST, "list"),
        ([FIRST, 1], "string"),
    ],
)
def test_apply_refuses_bad_names_without_writing(
    writeback_gui: Callable[[bool, bool], WritebackGui],
    connect: Callable[[WritebackGui], MeasureClient],
    items: object,
    message: str,
) -> None:
    gui = writeback_gui(False, False)
    client = connect(gui)
    with pytest.raises(GuiRpcError, match=message) as error:
        client.call("apply_writeback", {"tab": "tab-1", "items": items})
    assert error.value.code == "invalid_params"
    assert not gui.read_context().lookup(FIRST).present


def test_apply_needs_a_stage_when_both_stages_share_a_name(
    writeback_gui: Callable[[bool, bool], WritebackGui],
    connect: Callable[[WritebackGui], MeasureClient],
) -> None:
    gui = writeback_gui(False, False)
    gui.owner.submit(
        gui.writeback_control.set_writeback_item_for_pane,
        "tab-1",
        "post_analysis",
        "param-1",
        target_name=FIRST,
    ).result()
    client = connect(gui)
    for arguments in ({}, {"items": [FIRST]}):
        with pytest.raises(GuiRpcError, match=f"Ambiguous .*{FIRST}"):
            client.call("apply_writeback", {"tab": "tab-1", **arguments})
    assert not gui.read_context().lookup(FIRST).present
    receipt = client.call("apply_writeback", {"tab": "tab-1", "stage": "post"})
    assert list(receipt["items"]) == [POST_ROW | {"target": FIRST}]
    assert gui.read_context().value(FIRST) == 30.0


def test_apply_reports_the_confirmed_items_of_a_write_that_stopped(
    writeback_gui: Callable[[bool, bool], WritebackGui],
    connect: Callable[[WritebackGui], MeasureClient],
) -> None:
    gui = writeback_gui(False, True)
    client = connect(gui)
    receipt = client.call("apply_writeback", {"tab": "tab-1"})
    assert receipt["status"] == "failed"
    assert receipt["error"] == "synthetic setter refused the value"
    assert list(receipt["items"]) == [PRIMARY_ROW]
    current = gui.read_context()
    assert current.value(FIRST) == 20.0
    for name in (SECOND, "general.ext.rejected", "general.ext.later"):
        assert not current.lookup(name).present
    assert writeback_calls(client) == ["tab.writeback_apply"]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"tab": ""},
        {"tab": 1},
        {"tab": "tab-1", "stage": "invalid"},
        {"tab": "tab-1", "stage": []},
        {"tab": "tab-1", "extra": "post"},
    ],
)
def test_apply_rejects_invalid_arguments_before_transport(
    tmp_path: Path, arguments: dict[str, object]
) -> None:
    client = make_client(tmp_path)
    with pytest.raises(ValueError, match="tab|stage"):
        client.call("apply_writeback", arguments)
    assert client.transport.sent == []


def test_apply_timeout_is_an_error_and_is_not_resent(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    client.transport.replies["tab.writeback_apply"] = {
        "ok": False,
        "error": {"code": "timeout", "message": "handler budget expired"},
    }
    try:
        with pytest.raises(GuiRpcError, match="budget expired") as error:
            client.call("apply_writeback", {"tab": "tab-1"})
        assert error.value.code == "timeout"
        assert writeback_calls(client) == ["tab.writeback_apply"]
    finally:
        client.context.session.close()
