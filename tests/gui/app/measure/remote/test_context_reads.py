"""What a client reads through context.snapshot and value.*, and how reads are refused."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.cfg_model import ArbWaveformCfg
from zcu_tools.format_version import YamlValue
from zcu_tools.gui.app.measure.remote.handlers._wire_values import (
    coerce_wire_value,
    context_wire_value,
)
from zcu_tools.gui.session.context_types import ContextSourceFault
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.gui.session.value_lookup import ProviderError
from zcu_tools.resources.entry.schema import ParameterContent, ParameterDocument

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target

from ._point_application import PointApplication

EXT: dict[str, YamlValue] = {
    "scalar": 7.5,
    "unset": None,
    "list": [1, 2, {"fit.r2": {"0": 0.99}}],
    "matrix": [[1, 2], [3, 4]],
    "empty": [],
    "": 7,
}
TARGET = {"entry_name": "entry", "point": "working"}
ALIASES = [
    {"alias": "drive", "value": "Q1", "resolved": "Q1"},
    {"alias": "sensor", "value": "$drive.sense", "resolved": "S1"},
    {"alias": "pair", "value": ["S1", "Q1"], "resolved": ["S1", "Q1"]},
]


@pytest.fixture
def browsed(application: PointApplication) -> PointApplication:
    """Select point "working" with two components, nested ext values and three aliases."""
    application.open_entry()
    application.result("point.new", {"label": "working"})
    context = application.controller.context_control
    context.add_component(
        "Q1", "fake/drive/a", {"rate": 10.0, "sense": "S1"}, point="working"
    )
    context.add_component("S1", "fake/sensor", {"rate": 20.0}, point="working")
    context.set_parameter(require_target(capture_focus(context)), "general.ext", EXT)
    context.apply_aliases(
        {"drive": "Q1", "sensor": "$drive.sense", "pair": ["S1", "Q1"]},
        point="working",
    )
    return application


def publish(
    app: PointApplication,
    point: ParameterContent | ParameterDocument,
    *faults: ContextSourceFault,
) -> None:
    """Install point as the current parameters, skipping the checks an edit runs."""
    captured = capture_focus(app.controller.context_control)
    parameters = DocumentSetCapture(
        point=point,
        library=captured.library,
        target=captured.target,
        source_faults=faults,
    )
    app.state.set_context(replace(app.state.session_env, parameters=parameters))


def publish_ext(app: PointApplication, ext: Mapping[str, object]) -> None:
    point = capture_focus(app.controller.context_control).whole_document()
    general = point.general.model_copy(update={"ext": ext})
    publish(app, point.model_copy(update={"general": general}))


def summary_ext(app: PointApplication) -> object:
    point = app.result("context.snapshot", {"summaries": True})["point"]
    assert isinstance(point, dict)
    return point["general"]["ext"]


def test_full_snapshot_returns_the_stored_documents(browsed: PointApplication) -> None:
    context = browsed.controller.context_control
    # No such asset exists: the library is returned as stored, not as resolved.
    context.set_waveform(
        require_target(capture_focus(context)),
        "Q1.shape",
        ArbWaveformCfg(data="missing_asset"),
    )
    stored = capture_focus(context)

    reply = browsed.result("context.snapshot", {})

    assert reply == {
        "target": TARGET,
        "point": stored.whole_document().model_dump(serialize_as_any=True),
        "library": stored.library.document().model_dump(serialize_as_any=True),
        "aliases": ALIASES,
    }
    assert "missing_asset" in str(reply["library"])
    browsed.result("point.use", {"label": None})
    assert browsed.result("context.snapshot", {})["target"] == TARGET | {"point": None}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (["point", "general", "ext"], EXT),
        (["point", "general", "ext", "list", 2, "fit.r2", "0"], 0.99),
        (["point", "general", "ext", ""], 7),
        (["point", "components", "Q1", "rate"], 10.0),
        (["library", "components"], {}),
        (["aliases", 1, "resolved"], "S1"),
        (["target", "point"], "working"),
    ],
)
def test_path_returns_that_subtree_complete_even_with_summaries(
    browsed: PointApplication, path: list[str | int], value: object
) -> None:
    assert browsed.result("context.snapshot", {"path": path, "summaries": True}) == {
        "target": TARGET,
        "aliases": ALIASES,
        "path": path,
        "value": value,
    }


@pytest.mark.parametrize(
    ("path", "named"),
    [
        (["point", "components", "missing", "rate"], "segment 'missing'"),
        (["aliases", -1, "resolved"], "segment -1"),
        (["point", "components", "Q1", "rate", "child"], "segment 'child'"),
        ([], "nonempty array"),
        (None, "path must be an array"),
    ],
)
def test_bad_path_names_the_first_unreadable_segment(
    browsed: PointApplication, path: object, named: str
) -> None:
    error = browsed.refusal("context.snapshot", {"path": path})

    assert error["code"] == "invalid_params"
    assert named in str(error["message"])


def test_summaries_keep_scalars_and_describe_sequences(
    browsed: PointApplication,
) -> None:
    summary = browsed.result("context.snapshot", {"summaries": True})
    assert (summary["target"], summary["aliases"]) == (TARGET, ALIASES)
    assert summary_ext(browsed) == {
        "scalar": 7.5,
        "unset": None,
        "list": "3 items",
        "matrix": "2 × 2 matrix",
        "empty": "0 items",
        "": 7,
    }

    # The elements behind a description are neither sent nor checked.
    publish_ext(
        browsed, {"hidden": [float("nan")], "array": np.zeros((2, 3)), "native": 1.5}
    )
    assert summary_ext(browsed) == {
        "hidden": "1 items",
        "array": "2 × 3 array",
        "native": 1.5,
    }
    full = browsed.refusal("context.snapshot", {})
    assert full["reason"] == "unserializable_context"


def test_bad_value_blocks_only_the_reads_that_include_it(
    browsed: PointApplication,
) -> None:
    content = capture_focus(browsed.controller.context_control).point_content()
    root = content.root
    assert isinstance(root, dict)
    components = root["components"]
    assert isinstance(components, dict)
    components["S1"] = {"kind": "fake/sensor", "rate": "bad", "wiring": "bad"}
    publish(browsed, content)

    good = browsed.result(
        "context.snapshot", {"path": ["point", "components", "Q1", "rate"]}
    )
    assert good["value"] == 10.0
    for params in (
        {"path": ["point", "components", "S1", "rate"]},
        {"path": ["point", "components", "S1", "wiring", "ch"]},
        {"path": ["point", "components"]},
        {"summaries": True},
        {},
    ):
        error = browsed.refusal("context.snapshot", params)
        assert error["code"] == "precondition_failed"
        assert error["reason"] == "unserializable_context"


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), complex(1, float("inf"))]
)
def test_nonfinite_number_is_refused_instead_of_sent_as_null(
    browsed: PointApplication, value: complex
) -> None:
    publish_ext(browsed, {"values": [value]})

    error = browsed.refusal("context.snapshot", {"path": ["point", "general", "ext"]})

    assert error["reason"] == "unserializable_context"


def test_complex_number_keeps_both_parts_across_the_wire(
    browsed: PointApplication,
) -> None:
    value = complex(0.012345678901234567, -0.03456789012345678)
    publish_ext(browsed, {"iq": value})

    sent = browsed.result(
        "context.snapshot", {"path": ["point", "general", "ext", "iq"]}
    )["value"]

    assert sent == {"__complex__": [value.real, value.imag]}
    assert coerce_wire_value(sent) == value


@pytest.mark.parametrize("value", ["(1+2j)", [1, 2], {"other": [1, 2]}])
def test_untagged_value_is_not_read_as_complex(value: object) -> None:
    assert coerce_wire_value(context_wire_value(value)) == value


def test_alias_without_a_component_keeps_its_row_and_says_why(
    browsed: PointApplication,
) -> None:
    browsed.controller.context_control.apply_aliases(
        {"drive": "Q1", "unbound": "", "bad_link": "$drive.rate"}, point="working"
    )

    rows = browsed.result("context.snapshot", {})["aliases"]
    assert isinstance(rows, list)
    good, *failed = rows

    assert good == ALIASES[0]
    for row, alias, value in zip(
        failed, ("unbound", "bad_link"), ("", "$drive.rate"), strict=True
    ):
        assert (row["alias"], row["value"], row["resolved"]) == (alias, value, None)
        assert alias in str(row["error"])


def test_unreadable_source_keeps_its_own_reason(
    application: PointApplication, tmp_path: Path
) -> None:
    assert application.refusal("context.snapshot", {})["reason"] == "no_context"
    info = application.open_entry()
    application.result("point.new", {"label": "base"})
    content = capture_focus(application.controller.context_control).point_content()
    publish(
        application,
        content,
        ContextSourceFault("module_cfg", tmp_path / "library.yaml", "OSError", "gone"),
    )
    assert application.refusal("context.snapshot", {})["reason"] == "source_unavailable"

    (info.result_path / "points/base/aliases.yaml").write_bytes(
        b'format: zcu.aliases\nformat_version: "1.0"\naliases:\n'
        b"  sensor: $drive.sense\n  drive: Q1\n"
    )
    application.result("point.use", {"label": "base"})
    # Every reply carries the aliases, so a bad alias file refuses any path.
    for path in (["aliases"], ["point", "general"]):
        error = application.refusal("context.snapshot", {"path": path})
        assert (error["code"], error["reason"]) == ("invalid_params", "alias_invalid")


def test_value_sources_are_listed_and_read_by_key(browsed: PointApplication) -> None:
    source = {
        "key": "context.active_label",
        "type": "str",
        "owner": "context",
        "description": "active context label",
    }
    listed = browsed.result("value.list", {})["values"]
    assert isinstance(listed, list) and source in listed

    for params in ({"key": source["key"]}, {"key": source["key"], "type": "str"}):
        assert browsed.result("value.read", params) == source | {"value": "working"}


def test_unreadable_value_source_reports_which_kind_of_failure(
    browsed: PointApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    unknown = browsed.refusal("value.read", {"key": "ghost"})
    assert (unknown["code"], unknown["reason"]) == (
        "invalid_params",
        "unregistered_source",
    )
    assert unknown["data"] == {"path": "ghost"}
    key = "context.active_label"
    for wrong_type in ("float", "no_such_type"):
        error = browsed.refusal("value.read", {"key": key, "type": wrong_type})
        assert error["code"] == "invalid_params"

    def fail(key: str, type_name: str | None) -> None:
        raise ProviderError(key, "context", RuntimeError("bad"))

    # No built-in source can be made to fail from outside.
    monkeypatch.setattr(browsed.controller.context_control, "read_value_source", fail)
    assert browsed.refusal("value.read", {"key": key})["code"] == "controller_error"
