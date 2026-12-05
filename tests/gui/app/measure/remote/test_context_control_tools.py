"""Context/value remote dispatch through real point-local library owners."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from zcu_tools.format_version import YamlMap
from zcu_tools.gui.remote.errors import ErrorCode
from zcu_tools.gui.session.aliases import AliasRow
from zcu_tools.gui.session.context_types import EntryInfo
from zcu_tools.gui.session.value_lookup import ValueInfo
from zcu_tools.resources.entry import (
    ResultEntry,
    document_meta,
    document_value,
    snapshot,
)

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target

from ._helpers import dispatch_handler as _dispatch
from ._point_application import PointApplication


def entry_resource(info: EntryInfo) -> ResultEntry:
    return ResultEntry.open(
        info.name,
        result_root=info.result_path.parent,
        database_root=info.database_path.parent,
    )


def rpc_error(
    application: PointApplication, method: str, params: dict[str, object]
) -> dict[str, object]:
    reply = application.rpc(method, params)
    assert reply["ok"] is False, reply
    error = reply["error"]
    assert isinstance(error, dict)
    return error


def test_alias_lists_roundtrip_remote_set_and_projection(
    application: PointApplication,
) -> None:
    application.open_entry()
    application.result("point.new", {"label": "base"})
    rows = [{"alias": "participants", "value": ["Q3", "Q1"]}]
    reply = application.rpc("context.aliases_set", {"rows": rows})
    assert reply["ok"] is True, reply
    assert application.result("context.snapshot", {"path": ["aliases"]})["value"] == [
        {"alias": "participants", "value": ["Q3", "Q1"], "resolved": ["Q3", "Q1"]}
    ]


@pytest.mark.parametrize("selection", ["no_entry", "entry", "point"])
def test_alias_apply_returns_authored_rows_without_requiring_resolution(
    application: PointApplication, selection: str
) -> None:
    info = application.open_entry() if selection != "no_entry" else None
    if selection == "point":
        application.result("point.new", {"label": "base"})
    control = application.controller.context_control
    rows = [
        {"alias": "driver", "value": "missing"},
        {"alias": "control", "value": "$driver.sense"},
        {"alias": "empty", "value": ""},
    ]
    if selection == "no_entry":
        original = control.get_alias_rows(point=control.current_point_label())
        error = rpc_error(application, "context.aliases_set", {"rows": rows})
        assert (error["code"], error["reason"]) == (
            ErrorCode.PRECONDITION_FAILED,
            "no_context",
        )
        assert control.get_alias_rows(point=control.current_point_label()) == original
        return
    assert application.result("context.aliases_set", {"rows": rows}) == {"rows": rows}
    assert control.get_alias_rows(point=control.current_point_label()) == (
        AliasRow("driver", "missing"),
        AliasRow("control", "$driver.sense"),
        AliasRow("empty", ""),
    )
    if info is not None:
        entry = entry_resource(info)
        stored = (
            entry.aliases(point=control.current_point_label()).read().require_valid()
        )
        assert list(stored.aliases.items()) == [
            ("driver", "missing"),
            ("control", "$driver.sense"),
            ("empty", ""),
        ]
        assert entry.ledger.events() == ()
    assert application.result("context.aliases_set", {"rows": []}) == {"rows": []}
    assert control.get_alias_rows(point=control.current_point_label()) == ()
    if info is not None:
        stored = (
            entry_resource(info)
            .aliases(point=control.current_point_label())
            .read()
            .require_valid()
        )
        assert stored.aliases == {}


@pytest.mark.parametrize(
    "rows",
    [
        {},
        [None],
        [{"alias": "driver"}],
        [{"alias": "driver", "value": 1}],
        [{"alias": "driver", "value": "Q1", "resolved": "Q1"}],
        [{"alias": "driver", "value": "Q1"}, {"alias": "driver", "value": "Q2"}],
        [{"alias": "driver", "value": "Q1"}, {"alias": "control", "value": "$later"}],
    ],
)
def test_alias_apply_rejects_entire_payload_and_preserves_persisted_table(
    application: PointApplication, rows: object
) -> None:
    info = application.open_entry()
    control = application.controller.context_control
    original = (AliasRow("driver", "original"),)
    application.result("point.new", {"label": "base"})
    control.apply_alias_rows(original, point=control.current_point_label())
    old_file = (info.result_path / "points" / "base" / "aliases.yaml").read_bytes()
    error = rpc_error(application, "context.aliases_set", {"rows": rows})
    assert error["code"] == ErrorCode.INVALID_PARAMS
    assert control.get_alias_rows(point=control.current_point_label()) == original
    assert (
        info.result_path / "points" / "base" / "aliases.yaml"
    ).read_bytes() == old_file
    assert entry_resource(info).ledger.events() == ()


def test_alias_apply_storage_failure_does_not_install_candidate(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    control = application.controller.context_control
    original = (AliasRow("driver", "original"),)
    application.result("point.new", {"label": "base"})
    control.apply_alias_rows(original, point=control.current_point_label())
    # A directory destination forces the real entry's atomic replacement to fail.
    alias_path = info.result_path / "points" / "base" / "aliases.yaml"
    alias_path.unlink()
    alias_path.mkdir()
    error = rpc_error(application, "context.aliases_set", {"rows": []})
    assert error["code"] == ErrorCode.CONTROLLER_ERROR
    assert control.get_alias_rows(point=control.current_point_label()) == original
    assert (info.result_path / "points" / "base" / "aliases.yaml").is_dir()


def test_open_and_reset_capture_selected_point_aliases(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    control = application.controller.context_control
    control.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    control.add_component("Q2", "fake/drive/a", {"rate": 20.0}, point=None)
    application.result("point.new", {"label": "first"})
    application.result(
        "context.aliases_set", {"rows": [{"alias": "driver", "value": "Q1"}]}
    )
    application.result("point.new", {"label": "second"})
    application.result(
        "context.aliases_set", {"rows": [{"alias": "driver", "value": "Q2"}]}
    )
    application.result("point.use", {"label": "first"})
    tab = application.controller.tab_control.new_tab("pointed")
    query = {"tab_id": tab, "paths": ["$driver.rate"], "module_refs": []}
    assert application.result("tab.parameter_read", query)["values"] == {
        "$driver.rate": 10.0
    }
    application.result("point.use", {"label": "second"})
    assert application.result("tab.parameter_read", query)["values"] == {
        "$driver.rate": 10.0
    }
    application.result("tab.reset_cfg", {"tab_id": tab})
    assert application.result("tab.parameter_read", query)["values"] == {
        "$driver.rate": 20.0
    }
    entry = entry_resource(info)
    assert entry.aliases(point="first").read().require_valid().aliases == {
        "driver": "Q1"
    }
    assert entry.aliases(point="second").read().require_valid().aliases == {
        "driver": "Q2"
    }


def test_parameter_set_commits_current_point_preserving_metadata_and_captures(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    control = application.controller.context_control
    control.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    application.result("point.new", {"label": "first"})
    first = capture_focus(control)
    application.result("point.new", {"label": "selected"})
    selected = capture_focus(control)
    metadata: YamlMap = {"comment": "manual", "stderr": 0.2}
    control.set_parameter(require_target(selected), "Q1.rate", 12.0, metadata=metadata)
    before = capture_focus(control)
    assert application.result(
        "context.set_parameter", {"path": "Q1.rate", "value": 25.0}
    ) == {"path": "Q1.rate", "before": 12.0, "value": 25.0}
    after = capture_focus(control)
    persisted = snapshot(entry_resource(info).parameters("selected"))
    assert after.target == selected.target
    assert document_value(persisted, "Q1.rate") == 25.0
    assert document_meta(persisted, "Q1.rate") == metadata
    assert before.lookup_point("Q1.rate").value == 12.0
    assert (
        control.read_target(require_target(first)).lookup_point("Q1.rate").value == 10.0
    )
    assert (
        document_value(snapshot(entry_resource(info).parameters()), "Q1.rate") == 10.0
    )
    assert entry_resource(info).ledger.events() == ()


def test_parameter_set_absent_before_and_nested_yaml_are_not_post_write_readback(
    application: PointApplication,
) -> None:
    application.open_entry()
    application.result("point.new", {"label": "base"})
    value = {"samples": [1, None, {"enabled": True}], "label": "manual"}
    assert application.result(
        "context.set_parameter", {"path": "general.ext.test", "value": value}
    ) == {"path": "general.ext.test", "before": None, "value": value}
    assert (
        capture_focus(application.controller.context_control)
        .lookup_point("general.ext.test")
        .value
        == value
    )


@pytest.mark.parametrize("opened", [False, True])
def test_parameter_set_requires_entry_but_not_point(
    application: PointApplication, opened: bool
) -> None:
    if opened:
        application.open_entry()
        assert application.result(
            "context.set_parameter",
            {"path": "general.description", "value": "new"},
        ) == {"path": "general.description", "before": None, "value": "new"}
        assert (
            capture_focus(application.controller.context_control).value(
                "general.description"
            )
            == "new"
        )
        return
    error = rpc_error(
        application,
        "context.set_parameter",
        {"path": "general.description", "value": "new"},
    )
    assert error["code"] == ErrorCode.PRECONDITION_FAILED, error
    assert error.get("reason") == "no_context"
    assert application.state.session_env.parameters is None


@pytest.mark.parametrize("path", ["$driver.rate", "Q1.pulses.pi"])
def test_parameter_set_rejects_nonconcrete_parameter_path(
    application: PointApplication, path: str
) -> None:
    info = application.open_entry()
    control = application.controller.context_control
    control.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    application.result("point.new", {"label": "base"})
    control.apply_alias_rows(
        (AliasRow("driver", "Q1"),), point=control.current_point_label()
    )
    before = capture_focus(control)
    error = rpc_error(
        application, "context.set_parameter", {"path": path, "value": 20.0}
    )
    assert error["code"] == ErrorCode.INVALID_PARAMS
    assert capture_focus(control).document() == before.document()
    assert snapshot(entry_resource(info).parameters("base")).model_dump(
        mode="python", serialize_as_any=True
    ) == before.whole_document().model_dump(mode="python", serialize_as_any=True)


@pytest.mark.parametrize(
    "method,params",
    [
        ("context.aliases_set", {"rows": []}),
        ("context.set_parameter", {"path": "general.description", "value": "new"}),
    ],
)
def test_context_mutations_require_holder_without_domain_effects(
    application: PointApplication, method: str, params: dict[str, object]
) -> None:
    application.open_entry()
    application.result("point.new", {"label": "base"})
    control = application.controller.context_control
    before = capture_focus(control)
    rows = control.get_alias_rows(point=control.current_point_label())
    application.result("control.release", {})
    error = rpc_error(application, method, params)
    assert error["code"] == ErrorCode.PRECONDITION_FAILED, error
    assert error.get("reason") == "not_holder"
    assert capture_focus(control).document() == before.document()
    assert control.get_alias_rows(point=control.current_point_label()) == rows


def test_context_ml_and_value_handlers_use_context_control_facet() -> None:
    ctx = MagicMock()
    ctx.list_value_sources.return_value = (
        ValueInfo("predictor.loaded", bool, "predictor", "Whether loaded."),
    )
    ctx.read_value_source.return_value = (
        ValueInfo("predictor.loaded", bool, "predictor", "Whether loaded."),
        True,
    )
    ctrl = SimpleNamespace(context_control=ctx, resources_versions=lambda: {})

    assert _dispatch(ctrl, "value.list", {}) == {
        "values": [
            {
                "key": "predictor.loaded",
                "type": "bool",
                "owner": "predictor",
                "description": "Whether loaded.",
            }
        ]
    }
    assert _dispatch(ctrl, "value.read", {"key": "predictor.loaded"}) == {
        "key": "predictor.loaded",
        "type": "bool",
        "owner": "predictor",
        "description": "Whether loaded.",
        "value": True,
    }


@pytest.mark.parametrize(
    "params",
    [
        {"path": "general.description"},
        {"path": "general.description", "value": None},
        {"path": "", "value": "new"},
        {"path": 12, "value": "new"},
    ],
)
def test_parameter_set_rejects_malformed_payload_before_effects(
    application: PointApplication, params: dict[str, object]
) -> None:
    info = application.open_entry()
    application.result("point.new", {"label": "base"})
    before = capture_focus(application.controller.context_control)
    error = rpc_error(application, "context.set_parameter", params)
    assert error["code"] == ErrorCode.INVALID_PARAMS
    assert snapshot(entry_resource(info).parameters("base")).model_dump(
        mode="python", serialize_as_any=True
    ) == before.whole_document().model_dump(mode="python", serialize_as_any=True)
    assert entry_resource(info).ledger.events() == ()


def test_parameter_set_preserves_schema_failure_and_old_point(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    control = application.controller.context_control
    control.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    application.result("point.new", {"label": "base"})
    before = capture_focus(control)
    error = rpc_error(
        application, "context.set_parameter", {"path": "Q1.rate", "value": "invalid"}
    )
    assert error["code"] == ErrorCode.CONTROLLER_ERROR
    assert "validation error" in str(error["message"])
    assert capture_focus(control).document() == before.document()
    assert snapshot(entry_resource(info).parameters("base")).model_dump(
        mode="python", serialize_as_any=True
    ) == before.whole_document().model_dump(mode="python", serialize_as_any=True)


@pytest.mark.parametrize(
    "method,params",
    [
        ("context.aliases_set", {"rows": [{"alias": "driver", "value": "missing"}]}),
        ("context.set_parameter", {"path": "general.description", "value": "new"}),
    ],
)
def test_context_direct_write_admission_allows_active_run_without_changing_capture(
    application: PointApplication, method: str, params: dict[str, object]
) -> None:
    application.open_entry()
    application.result("point.new", {"label": "base"})
    control = application.controller.context_control
    before = capture_focus(control)
    tab_id = application.controller.tab_control.new_tab("pointed")
    application.state.set_tab_running(tab_id, running=True)
    try:
        reply = application.rpc(method, params)
        assert reply["ok"] is True, reply
        assert before.whole_document().general.description == ""
        assert before.aliases == ()
        assert application.state.is_run_active()
    finally:
        application.state.set_tab_running(tab_id, running=False)
