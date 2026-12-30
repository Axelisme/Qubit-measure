"""Point RPCs through real remote dispatch, context and tab owners."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import TypeAdapter
from zcu_tools.cfg_model import WaveformAssetInfo
from zcu_tools.gui.app.measure.remote.handlers.point import PointListReply, h_point_new
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.context_types import (
    DocumentSetRef,
    EntryInfo,
    EntryRequest,
    PointBindingError,
)
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.resources.entry import ResultEntry, source_path
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target
from tests.program._profiles import load_soccfg

from ._point_application import PointApplication


def new_params(label: str, **extra: object) -> dict[str, object]:
    return {"label": label, **extra}


def opened_resource(info: EntryInfo) -> ResultEntry:
    return ResultEntry.open(
        info.name,
        result_root=info.result_path.parent,
        database_root=info.database_path.parent,
    )


def test_readiness_follows_the_entry_the_point_and_the_board(
    application: PointApplication,
) -> None:
    ready: dict[str, object] = {
        "entry": False,
        "active_context": False,
        "soc": False,
        "point": None,
    }
    assert application.result("state.readiness", {}) == ready
    application.open_entry()
    ready |= {"entry": True, "active_context": True}
    assert application.result("state.readiness", {}) == ready
    application.result("point.new", new_params("base"))
    ready["point"] = "base"
    assert application.result("state.readiness", {}) == ready
    connection = application.controller.session_services.soc_connection
    connection.install_soc(MagicMock(), load_soccfg())
    assert application.result("state.readiness", {}) == ready | {"soc": True}


@pytest.mark.parametrize("label", ["seed", None])
def test_use_selects_point_or_global_with_destination_projection(
    application: PointApplication, label: str | None
) -> None:
    info = application.open_entry()
    application.result("point.new", new_params("seed"))
    capture = capture_focus(application.controller.context_control)
    assert application.result("point.use", {"label": label}) == {
        "entry_name": info.name,
        "point": label,
    }
    context = application.controller.context_control
    assert context.current_point_label() == label
    assert application.controller.get_session_env().readiness.value == (
        "global" if label is None else "point"
    )
    assert capture_focus(context).target is not None
    assert capture.target == DocumentSetRef(entry_name=info.name, point="seed")


@pytest.mark.parametrize("params", [{}, {"label": False}, {"label": ""}])
def test_use_invalid_label_preserves_selection(
    application: PointApplication, params
) -> None:
    application.open_entry()
    application.result("point.new", new_params("seed"))
    reply = application.rpc("point.use", params)
    assert reply["ok"] is False
    error = reply["error"]
    assert isinstance(error, dict)
    assert error["code"] == ErrorCode.INVALID_PARAMS
    assert application.controller.context_control.current_point_label() == "seed"


@pytest.mark.parametrize(
    "params",
    [
        {"clone_from": "seed"},
        {"mode": "empty", "clone_from": "seed"},
        {"mode": "clone"},
        {"mode": "unknown"},
    ],
)
def test_new_rejects_invalid_modes_without_changing_selection(
    application: PointApplication, params
) -> None:
    application.open_entry()
    application.result("point.new", new_params("seed"))
    reply = application.rpc("point.new", new_params("rejected", **params))
    assert reply["ok"] is False
    error = reply["error"]
    assert isinstance(error, dict)
    assert error["code"] == ErrorCode.INVALID_PARAMS
    assert application.controller.context_control.current_point_label() == "seed"
    assert [
        row.label
        for row in application.controller.context_control.list_points(refresh=True)
    ] == ["seed"]


def test_new_empty_mode_omits_global_content(application: PointApplication) -> None:
    application.open_entry()
    context = application.controller.context_control
    context.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    application.result(
        "point.new", new_params("blank", mode="empty", description="fresh")
    )
    assert capture_focus(context).whole_document().components == {}
    assert capture_focus(context).whole_document().general.description == "fresh"
    assert [file.revision for file in context.get_file_revisions()][1:] == [None, None]


def test_list_empty_and_refresh_persisted_metadata(
    application: PointApplication,
) -> None:
    assert application.result("point.list", {}) == {"entry": None, "points": []}
    info = application.open_entry()
    opened_resource(info).new_point("base", description="original")
    # A separate resource writer changes disk state after the GUI's cached list.
    with opened_resource(info).parameters("base").edit() as draft:
        draft.set("general.description", "external edit")
    assert application.result("point.list", {}) == {
        "entry": {
            "name": info.name,
            "result_path": str(info.result_path),
            "database_path": str(info.database_path),
        },
        "points": [
            {
                "label": "base",
                "description": "external edit",
                "available": True,
                "error": None,
            }
        ],
    }


def test_new_inherits_global_and_clone_replaces_description(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    context = application.controller.context_control
    context.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    expected = {"entry_name": info.name, "point": "seed"}
    assert (
        application.result(
            "point.new", new_params("seed", description="seed description")
        )
        == expected
    )
    captured = capture_focus(context)
    assert captured.target == DocumentSetRef(entry_name=info.name, point="seed")
    assert captured.lookup("Q1.rate").value == 10.0
    context.set_parameter(require_target(captured), "Q1.rate", 20.0)
    assert application.result(
        "point.new", new_params("clone", mode="clone", clone_from="seed")
    ) == {
        "entry_name": info.name,
        "point": "clone",
    }
    assert capture_focus(context).lookup("Q1.rate").value == 20.0
    assert capture_focus(context).whole_document().general.description == ""
    assert application.result("point.list", {})["points"] == [
        {"label": "clone", "description": "", "available": True, "error": None},
        {
            "label": "seed",
            "description": "seed description",
            "available": True,
            "error": None,
        },
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("label", ""),
        ("label", 24),
        ("description", []),
        ("clone_from", False),
    ],
)
def test_new_rejects_malformed_wire_without_creating(
    application: PointApplication,
    field: str,
    value: object,
) -> None:
    info = application.open_entry()
    params = new_params("invalid")
    params[field] = value
    reply = application.rpc("point.new", params)
    assert reply["ok"] is False
    error = reply["error"]
    assert isinstance(error, dict)
    assert error["code"] == ErrorCode.INVALID_PARAMS
    assert opened_resource(info).list_points() == []


@pytest.mark.parametrize("method", ["point.new", "point.use"])
def test_mutations_without_entry_keep_owner_no_entry(
    application: PointApplication,
    method: str,
) -> None:
    reply = application.rpc(method, {"label": "base"})
    error = reply["error"]
    assert isinstance(error, dict)
    assert error["code"] == ErrorCode.PRECONDITION_FAILED
    assert error["reason"] == "no_entry"


@pytest.mark.parametrize("method", ["point.new", "point.use"])
def test_mutations_use_current_entry_after_switch(
    application: PointApplication,
    method: str,
) -> None:
    previous = application.open_entry()
    opened_resource(previous).new_point("selected")
    application.controller.entry_control.new_entry(EntryRequest("other"))
    current = application.controller.context_control.get_entry_info()
    assert current is not None
    if method == "point.use":
        opened_resource(current).new_point("selected")

    assert application.result(method, {"label": "selected"}) == {
        "entry_name": current.name,
        "point": "selected",
    }
    assert capture_focus(
        application.controller.context_control
    ).target == DocumentSetRef(entry_name=current.name, point="selected")
    assert opened_resource(previous).list_points() == ["selected"]
    assert opened_resource(current).list_points() == ["selected"]


def test_missing_point_io_is_not_reclassified_or_replaced(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    opened_resource(info).new_point("good")
    application.result("point.use", {"label": "good"})
    before = capture_focus(application.controller.context_control).target
    reply = application.rpc("point.use", {"label": "missing"})
    error = reply["error"]
    assert isinstance(error, dict)
    assert error["code"] == ErrorCode.CONTROLLER_ERROR
    assert capture_focus(application.controller.context_control).target == before
    assert opened_resource(info).list_points() == ["good"]


def test_list_isolates_unreadable_point_and_refreshes_its_error(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    opened_resource(info).new_point("base", description="cached")
    context = application.controller.context_control
    opened_resource(info).new_point("good", description="usable")
    context.list_points(refresh=True)
    source = source_path(opened_resource(info).parameters("base"))
    source.write_text("[invalid YAML", encoding="utf-8")
    reply = TypeAdapter(PointListReply).validate_python(
        application.result("point.list", {})
    )
    assert reply["points"][0]["label"] == "base"
    assert reply["points"][0]["available"] is False
    error = reply["points"][0]["error"]
    assert error is not None
    assert str(source) in error
    assert reply["points"][1] == {
        "label": "good",
        "description": "usable",
        "available": True,
        "error": None,
    }
    application.result("point.use", {"label": "good"})
    assert require_target(capture_focus(context)).point == "good"


def test_created_binding_failure_preserves_destination_and_recovers_with_use(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    entry = opened_resource(info)
    entry.new_point("previous")
    fail = False

    def bind_assets(path: Path) -> WaveformAssetInfo:
        if fail:
            raise OSError("synthetic asset binding failure")
        return ArbWaveformDatabase.info_at(path)

    service = ContextService(application.state, BaseEventBus(), bind_assets=bind_assets)
    service.install_entry(entry)
    service.use_point("previous")
    application.remote.context_control = service
    before = capture_focus(service).target
    fail = True
    with pytest.raises(RemoteError) as failure:
        h_point_new(
            application.remote,
            new_params("retained", mode="inherit", description="", clone_from=None),
        )
    error = failure.value
    assert error.code == ErrorCode.CONTROLLER_ERROR
    assert error.reason == "point_binding_failed"
    assert error.data == {
        "entry_name": info.name,
        "point": "retained",
        "created": True,
    }
    assert isinstance(error.__cause__, PointBindingError)
    assert error.__cause__.entry_name == info.name
    assert error.__cause__.point == "retained"
    assert error.__cause__.created is True
    assert isinstance(error.__cause__.__cause__, OSError)
    assert entry.list_points() == ["previous", "retained"]
    assert capture_focus(service).target == before
    fail = False
    assert application.result("point.use", {"label": "retained"}) == {
        "entry_name": info.name,
        "point": "retained",
    }
