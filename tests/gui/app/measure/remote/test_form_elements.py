"""Indexed module and fixed-element contracts through Form RPC."""

from dataclasses import replace

import pytest
from zcu_tools.cfg_model import (
    MuxReadoutCfg,
    MuxReadoutSpec,
    Range,
    Slot,
)
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
)
from zcu_tools.gui.form_adapter import Form, FormContext

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._synthetic import SampleAdapter, SampleCfg


@pytest.fixture
def nested_list_rpc(form_rpc):
    class NestedListCfg(SampleCfg):
        readout: MuxReadoutCfg

    def make_form(_ctx: FormContext) -> Form[NestedListCfg]:
        return Form(
            NestedListCfg,
            {
                "readout": Slot("R.mux", copy=True),
                "sweep": Range(1, 2, expts=3),
            },
        )

    fixture, _, rpc = form_rpc
    context = fixture.ctrl.context_control
    context.set_module(
        capture_focus(context).target,
        "R.mux",
        MuxReadoutSpec.model_validate(
            {
                "gen_ch": 0,
                "nqz": 1,
                "mixer_freq": 6000.0,
                "length": 1.0,
                "ro_length": 0.5,
                "tones": [{"freq": 6000.0, "gain": 0.1, "ro_ch": 0}],
            }
        ),
    )
    fixture.registry.register(
        "nested-list",
        Adapter(
            spec=replace(SampleAdapter.spec, cfg_type=NestedListCfg),
            make_form=make_form,
            run=SampleAdapter.run,
            guide=None,
        ),
    )
    tab = fixture.ctrl.tab_control.new_tab("nested-list")
    try:
        yield tab, rpc
    finally:
        fixture.ctrl.tab_control.close_tab(tab)


def test_logical_list_description_uses_logical_element_paths(nested_list_rpc):
    tab, rpc = nested_list_rpc
    path = ["readout", "tones"]
    reply = rpc.call(
        "draft.describe", {"target": {"kind": "tab", "tab_id": tab}, "path": path}
    )
    assert reply["ok"], reply
    [item] = reply["result"]["target"]["elements"]
    assert item["path"] == [*path, 0]


@pytest.mark.parametrize("method", ["tab.reset_cfg", "tab.refresh_sources"])
def test_recapture_returns_logical_form_paths(nested_list_rpc, method):
    tab, rpc = nested_list_rpc
    reply = rpc.call(method, {"tab_id": tab})
    assert reply["ok"], reply
    assert {"path": ["readout", "tones", 0, "gain"], "value": 0.1} in reply["result"][
        "values"
    ]


def test_fixed_element_rpc_describes_names_and_edits_typed_positions(form_rpc) -> None:
    from pydantic import create_model

    from tests.gui.form_adapter._fixed_models import named_form, named_input

    model = named_form()
    core = create_model(
        "FixedRpcCfg",
        __base__=SampleCfg,
        tones=(
            model.model_fields["tones"].rebuild_annotation(),
            named_input(model).data["tones"],
        ),
        participants=(model.model_fields["participants"].rebuild_annotation(), [1]),
    )

    def FixedAdapter_make_form(ctx: FormContext):
        del ctx
        return Form(
            core,
            {"sweep": Range(1.0, 2.0, expts=3)},
            fixed_elements=model.fixed_elements,
        )

    FixedAdapter = Adapter(
        spec=replace(SampleAdapter.spec, cfg_type=core),
        make_form=FixedAdapter_make_form,
        run=SampleAdapter.run,
        guide=None,
        analysis=SampleAdapter.analysis,
        post_analysis=SampleAdapter.post_analysis,
    )

    fixture, _, rpc = form_rpc
    fixture.registry.register("fixed-elements", FixedAdapter)
    tab = fixture.ctrl.tab_control.new_tab("fixed-elements")
    try:
        address = {"kind": "tab", "tab_id": tab}
        reply = rpc.call("draft.describe", {"target": address, "path": ["tones"]})
        assert reply["ok"], reply
        local = reply["result"]
        assert local["target"]["elements"] == [
            {"index": 0, "name": "A", "path": ["tones", 0]},
            {"index": 1, "name": "B", "path": ["tones", 1]},
        ]
        assert local["value"] == [{"label": "A", "gain": 1}, {"label": "B", "gain": 2}]
        reply = rpc.call(
            "draft.edit",
            {
                "target": address,
                "ops": [{"path": ["tones", 1, "gain"], "value": {"expr": "3 * 2"}}],
            },
        )
        assert reply["ok"], reply
        local = rpc.call(
            "draft.describe", {"target": address, "path": ["tones", 1, "gain"]}
        )
        assert local["ok"], local
        assert local["result"]["path"] == ["tones", 1, "gain"]
        assert local["result"]["input_present"] is True
        assert local["result"]["input"] == {"expr": "3 * 2"}
        assert local["result"]["value"] == 6
        refused = rpc.call(
            "draft.edit",
            {
                "target": address,
                "ops": [{"path": ["tones", 0, "label"], "value": "C"}],
            },
        )
        assert not refused["ok"], refused
        assert refused["error"]["reason"] == "readonly"
        assert refused["error"]["data"]["path"] == ["tones", 0, "label"]
        unchanged = rpc.call(
            "draft.describe", {"target": address, "path": ["tones", 0, "label"]}
        )
        assert unchanged["ok"], unchanged
        assert unchanged["result"]["input"] == "A"
        for path in [
            ["tones", "1", "gain"],
            ["tones", -1],
            ["tones", 2],
            ["tones", True],
        ]:
            invalid = rpc.call("draft.describe", {"target": address, "path": path})
            assert not invalid["ok"], invalid
            assert invalid["error"]["code"] == "invalid_params"
            assert invalid["error"]["reason"] == "form_path"
            assert invalid["error"]["data"]["form_path"] == path
    finally:
        fixture.ctrl.tab_control.close_tab(tab)
