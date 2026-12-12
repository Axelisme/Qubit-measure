"""Context/value remote dispatch through real point-local library owners."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from zcu_tools.gui.session.context_types import EntryInfo
from zcu_tools.gui.session.value_lookup import ValueInfo
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.entry.alias_table import AliasRow

from ._helpers import dispatch_handler as _dispatch
from ._point_application import PointApplication


def entry_resource(info: EntryInfo) -> ResultEntry:
    return ResultEntry.open(
        info.name,
        result_root=info.result_path.parent,
        database_root=info.database_path.parent,
    )


def test_snapshot_projects_ordered_alias_lists(
    application: PointApplication,
) -> None:
    application.open_entry()
    application.result("point.new", {"label": "base"})
    application.controller.context_control.apply_alias_rows(
        (AliasRow("participants", ["Q3", "Q1"]),), point="base"
    )
    assert application.result("context.snapshot", {"path": ["aliases"]})["value"] == [
        {"alias": "participants", "value": ["Q3", "Q1"], "resolved": ["Q3", "Q1"]}
    ]


def test_open_and_reset_capture_selected_point_aliases(
    application: PointApplication,
) -> None:
    info = application.open_entry()
    control = application.controller.context_control
    control.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    control.add_component("Q2", "fake/drive/a", {"rate": 20.0}, point=None)
    application.result("point.new", {"label": "first"})
    control.apply_alias_rows((AliasRow("driver", "Q1"),), point="first")
    application.result("point.new", {"label": "second"})
    control.apply_alias_rows((AliasRow("driver", "Q2"),), point="second")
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


def test_value_handlers_use_context_control_facet() -> None:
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
