"""Public draft RPC behavior through the measure owner loop."""

from collections.abc import Iterator
from dataclasses import replace
from typing import Annotated, Any

import pytest
from pydantic import Field, field_validator
from zcu_tools.cfg_model import (
    ConfigBase,
    ConstWaveformCfg,
    Expr,
    FieldMeta,
    PulseSpec,
    Range,
    Slot,
)
from zcu_tools.gui.app.measure.adapter import Adapter
from zcu_tools.gui.form_adapter import Form, FormContext

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._synthetic import SampleAdapter, SampleCfg
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry

from ._form_rpc import FormRpc, ModuleRpcCfg
from ._helpers import Fixture


def _result(rpc: FormRpc, method: str, **params: object) -> dict[str, Any]:
    reply = rpc.call(method, params)
    assert reply["ok"], reply
    return reply["result"]


def test_draft_read_defaults_to_root_and_reports_absolute_subtree_paths(
    form_rpc,
) -> None:
    _, tab, rpc = form_rpc
    target = {"kind": "tab", "tab_id": tab}

    root = _result(rpc, "draft.read", target=target)
    sweep = _result(rpc, "draft.read", target=target, path=["sweep"])

    assert root["path"] == []
    assert sweep["path"] == ["sweep"]
    assert sweep["input"] == root["input"]["sweep"]
    assert {"path": ["sweep", "start"], "value": 5.0} in sweep["values"]
    assert all(row["path"][:1] == ["sweep"] for row in sweep["values"])
    assert sweep["diagnostics"] == root["diagnostics"]


def _module_form(ctx: FormContext) -> Form[ModuleRpcCfg]:
    del ctx
    return Form(
        ModuleRpcCfg,
        {"sweep": Range(1.0, 2.0, expts=3), "pulse": Slot("Q1.pulses.pi")},
    )


@pytest.fixture
def module_draft(
    form_rpc: tuple[Fixture, str, FormRpc],
) -> Iterator[tuple[Fixture, FormRpc, dict[str, str]]]:
    fixture, _, rpc = form_rpc
    original = registry_state()
    tab = None
    try:
        register_fakes()
        context = fixture.ctrl.context_control
        context.add_component(
            "Q1", "fake/drive/a", {}, point=context.current_point_label()
        )
        focus = capture_focus(context).target
        assert focus is not None
        context.set_module(
            focus,
            "Q1.pulses.pi",
            PulseSpec(
                ch=0, nqz=1, freq=100.0, gain=0.2, waveform=ConstWaveformCfg(length=0.1)
            ),
        )
        fixture.registry.register(
            "module-draft",
            Adapter(
                spec=replace(SampleAdapter.spec, cfg_type=ModuleRpcCfg),
                run=SampleAdapter.run,
                make_form=_module_form,
                guide=None,
            ),
        )
        tab = fixture.ctrl.tab_control.new_tab("module-draft")
        yield fixture, rpc, {"kind": "tab", "tab_id": tab}
    finally:
        if tab is not None:
            fixture.ctrl.tab_control.close_tab(tab)
        restore_registry(original)


@pytest.mark.parametrize("method", ["tab.reset_cfg", "tab.refresh_sources"])
def test_source_capture_returns_logical_input_and_readiness(
    method, module_draft
) -> None:
    _, rpc, target = module_draft

    result = _result(rpc, method, tab_id=target["tab_id"])

    assert result["input"]["pulse"] == "Q1.pulses.pi"
    assert {"path": ["sweep", "start"], "value": 1.0} in result["values"]
    assert result["errors"] == []


def test_inline_module_read_and_refresh_only_report_leaves(module_draft) -> None:
    _, rpc, target = module_draft
    ref = _result(rpc, "draft.read", target=target, path=["pulse"])
    assert ref["values"] == [{"path": ["pulse"], "value": "Q1.pulses.pi"}]
    _result(
        rpc,
        "draft.edit",
        target=target,
        ops=[{"path": ["pulse"], "command": "to_inline"}],
    )

    inline = _result(rpc, "draft.read", target=target, path=["pulse"])
    refreshed = _result(rpc, "tab.refresh_sources", tab_id=target["tab_id"])
    assert inline["input"]["freq"] == 100.0
    assert {"path": ["pulse", "freq"], "value": 100.0} in inline["values"]
    for values in (inline["values"], refreshed["values"]):
        assert [row for row in values if row["path"] == ["pulse"]] == []


def test_draft_describe_combines_one_layer_with_captured_source_observation(
    module_draft,
) -> None:
    _, rpc, target = module_draft
    pulse = _result(rpc, "draft.describe", target=target, path=["pulse"])
    gain = _result(rpc, "draft.describe", target=target, path=["pulse", "gain"])

    assert pulse["path"] == ["pulse"]
    assert pulse["target"]["path"] == ["pulse"]
    assert pulse["input_present"] and pulse["input"] == "Q1.pulses.pi"
    assert pulse["selector"]["mode"] == "key"
    assert any(
        option["label"] == "Q1.pulses.pi" for option in pulse["target"]["options"]
    )
    assert gain["children"] == []
    assert gain["target"]["kind"] == "number"
    assert gain["input_present"] is False and gain["input"] is None
    assert gain["readonly"] is True
    assert gain["value_status"] == "available" and gain["value"] == 0.2
    assert gain["source"] == {
        "selector_path": ["pulse"],
        "key": "Q1.pulses.pi",
        "source_kind": "module",
        "spec_path": ["gain"],
    }


def test_draft_edit_orders_mixed_ops_and_keeps_invalid_values_without_partial_commits(
    module_draft,
) -> None:
    _, rpc, target = module_draft
    initial = _result(rpc, "draft.read", target=target)
    assert initial["input"]["pulse"] == "Q1.pulses.pi"
    ops = [
        {"path": ["pulse"], "command": "to_inline"},
        {"path": ["pulse", "waveform"], "select": "Inline: gauss"},
        {"path": ["pulse", "gain"], "value": {"expr": "1 / 0"}},
    ]
    missing = ["pulse", "missing"]
    failure = rpc.call(
        "draft.edit", {"target": target, "ops": [*ops, {"path": missing, "value": 1}]}
    )
    assert failure["error"]["code"] == "invalid_params"
    assert failure["error"]["reason"] == "form_path"
    assert "ops[3]" in failure["error"]["message"]
    assert failure["error"]["data"]["form_path"] == missing
    assert _result(rpc, "draft.read", target=target) == initial

    accepted = _result(rpc, "draft.edit", target=target, ops=ops)
    root = _result(rpc, "draft.read", target=target)
    assert accepted == {"changed": True, "errors": root["errors"]}
    pulse = root["input"]["pulse"]
    assert pulse["type"] == "pulse"
    assert pulse["gain"] == {"expr": "1 / 0"}
    assert pulse["waveform"]["style"] == "gauss"
    gain = _result(rpc, "draft.read", target=target, path=["pulse", "gain"])
    assert gain["errors"]
    assert all(row["path"] == ["pulse", "gain"] for row in gain["errors"])
    assert _result(rpc, "draft.edit", target=target, ops=[]) == {
        "changed": False,
        "errors": root["errors"],
    }


def test_draft_edit_can_replace_a_complete_sweep_with_another_branch(form_rpc) -> None:
    _, tab, rpc = form_rpc
    target = {"kind": "tab", "tab_id": tab}
    sweep = {"kind": "center", "center": 10.0, "span": 2.0, "n": 3}

    assert _result(
        rpc, "draft.edit", target=target, ops=[{"path": ["sweep"], "value": sweep}]
    ) == {
        "changed": True,
        "errors": [],
    }
    observed = _result(rpc, "draft.read", target=target, path=["sweep"])
    assert observed["input"] == sweep
    assert {"path": ["sweep", "center"], "value": 10.0} in observed["values"]


def test_draft_edit_rejects_value_at_branch_before_following_tab(module_draft) -> None:
    fixture, rpc, target = module_draft
    view = fixture.view
    assert view is not None
    view.select_tab_pane.reset_mock()
    path = ["pulse"]
    error = rpc.call(
        "draft.edit", {"target": target, "ops": [{"path": path, "value": None}]}
    )["error"]
    assert error["code"] == "invalid_params" and error["data"]["path"] == path
    assert "ops[0]" in error["message"] and "select or command" in error["message"]
    view.select_tab_pane.assert_not_called()
    _result(rpc, "draft.edit", target=target, ops=[{"path": path, "select": None}])
    view.select_tab_pane.assert_called_once_with(target["tab_id"], "run")


def test_draft_reads_allow_busy_observers_but_editor_keeps_owner_guards(
    form_rpc,
) -> None:
    fixture, tab, rpc = form_rpc
    target = {"kind": "tab", "tab_id": tab}
    baseline = _result(rpc, "draft.read", target=target)
    fixture.state.set_tab_running(tab, running=True)
    try:
        busy = rpc.call("draft.edit", {"target": target, "ops": []})["error"]
        assert busy["reason"] == "mutation_blocked" and "data" not in busy
        fixture.ctrl.control_identity.reclaim_local()
        denied = rpc.call("draft.edit", {"target": target, "ops": []})["error"]
        assert denied["reason"] == "not_holder"
        assert _result(rpc, "draft.read", target=target) == baseline
        assert (
            _result(rpc, "draft.describe", target=target, path=["gain"])["value"] == 0.1
        )
    finally:
        fixture.state.set_tab_running(tab, running=False)


@pytest.mark.parametrize(
    "address",
    [
        {"kind": "unknown"},
        {"kind": "tab"},
        {"kind": "tab", "tab_id": "not-open"},
        {"kind": "tab", "tab_id": "not-open", "form": "plan"},
        {"kind": "workflow", "tab_id": "workflow", "form": "wrong"},
        {"kind": "workflow", "tab_id": "workflow", "form": "plan"},
        {"kind": "writeback", "tab_id": "tab", "pane": "analysis"},
        {"kind": "writeback", "tab_id": "tab", "pane": "post_analysis", "id": "item"},
    ],
)
def test_draft_address_rejects_unknown_unsupported_or_malformed_targets(
    form_rpc, address
) -> None:
    _, _, rpc = form_rpc
    reply = rpc.call("draft.read", {"target": address})
    assert reply["error"]["code"] == "invalid_params"


@pytest.mark.parametrize("path", [["gain", "missing"], ["sweep", True], "sweep"])
def test_draft_path_error_preserves_the_request(form_rpc, path) -> None:
    _, tab, rpc = form_rpc
    error = rpc.call(
        "draft.read", {"target": {"kind": "tab", "tab_id": tab}, "path": path}
    )["error"]
    assert (error["code"], error["reason"], error["data"]["form_path"]) == (
        "invalid_params",
        "form_path",
        path,
    )


class _DraftTone(ConfigBase):
    name: str
    freq: float

    @field_validator("freq")
    @classmethod
    def require_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("frequency must be positive")
        return value


class _DiagnosticCfg(SampleCfg):
    tones: Annotated[list[_DraftTone], FieldMeta(element_label="name")]
    mapping: dict[str, list[int]] = Field(default_factory=dict)


def _diagnostic_form(ctx: FormContext) -> Form[_DiagnosticCfg]:
    del ctx
    return Form(
        _DiagnosticCfg,
        {
            "sweep": Range(1.0, 2.0, expts=3),
            "tones": [
                {"name": "A", "freq": Expr("50 + 50")},
                {"name": "B", "freq": 200.0},
            ],
        },
    )


@pytest.fixture
def diagnostic_draft(
    form_rpc: tuple[Fixture, str, FormRpc],
) -> Iterator[tuple[FormRpc, dict[str, str]]]:
    fixture, _, rpc = form_rpc
    fixture.registry.register(
        "draft-diagnostics",
        Adapter(
            spec=replace(SampleAdapter.spec, cfg_type=_DiagnosticCfg),
            run=SampleAdapter.run,
            make_form=_diagnostic_form,
            guide=None,
        ),
    )
    tab = fixture.ctrl.tab_control.new_tab("draft-diagnostics")
    try:
        yield rpc, {"kind": "tab", "tab_id": tab}
    finally:
        fixture.ctrl.tab_control.close_tab(tab)


def test_draft_read_keeps_all_tone_diagnostics_and_reports_lowered_cfg_errors(
    diagnostic_draft,
) -> None:
    rpc, target = diagnostic_draft
    description = _result(rpc, "draft.describe", target=target, path=["tones"])
    assert description["target"]["elements"] == [
        {"index": 0, "name": "A", "path": ["tones", 0]},
        {"index": 1, "name": "B", "path": ["tones", 1]},
    ]
    path = ["tones", 1, "freq"]
    edited = _result(
        rpc, "draft.edit", target=target, ops=[{"path": path, "value": -1}]
    )
    last = _result(rpc, "draft.read", target=target, path=path)
    assert last["input"] == -1 and last["values"] == [{"path": path, "value": -1.0}]
    assert last["errors"] == edited["errors"] and len(last["errors"]) == 1
    assert last["errors"][0]["path"] == path
    assert "frequency must be positive" in last["errors"][0]["message"]
    first = next(
        row for row in last["diagnostics"] if row["path"] == ["tones", 0, "freq"]
    )
    assert (
        first["index"],
        first["name"],
        first["seed_source"],
        first["seed_status"],
    ) == (0, "A", "50 + 50", "available")


def test_draft_whole_leaf_error_path_indexes_authored_input_but_is_not_an_address(
    diagnostic_draft,
) -> None:
    rpc, target = diagnostic_draft
    leaf = ["mapping"]
    _result(
        rpc,
        "draft.edit",
        target=target,
        ops=[{"path": leaf, "value": {"a.b": [1, "bad"]}}],
    )
    subtree = _result(rpc, "draft.read", target=target, path=leaf)
    assert len(subtree["errors"]) == 1
    error_path = subtree["errors"][0]["path"]
    assert error_path == ["mapping", "a.b", 1]
    assert subtree["input"][error_path[1]][error_path[2]] == "bad"
    for method, params in (
        ("draft.read", {"path": error_path}),
        ("draft.describe", {"path": error_path}),
        ("draft.edit", {"ops": [{"path": error_path, "value": 2}]}),
    ):
        error = rpc.call(method, {"target": target, **params})["error"]
        assert (
            error["reason"] == "form_path" and error["data"]["form_path"] == error_path
        )
