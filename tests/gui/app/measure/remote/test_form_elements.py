"""Indexed module and fixed-element contracts through Form RPC."""

from dataclasses import replace
from typing import Annotated

import pytest
from zcu_tools.cfg_model import (
    ConfigBase,
    Expr,
    FieldMeta,
    MuxReadoutCfg,
    MuxReadoutSpec,
    Range,
    Slot,
)
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
)
from zcu_tools.gui.form_adapter import FixedElements, Form, FormContext

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._synthetic import SampleAdapter, SampleCfg


class DiagnosticTone(ConfigBase):
    name: str
    frequency: float
    gain: float


class DiagnosticCfg(SampleCfg):
    tones: Annotated[list[DiagnosticTone], FieldMeta(element_label="name")]
    participants: list[int]


def DiagnosticAdapter_make_form(ctx: FormContext) -> Form[DiagnosticCfg]:
    del ctx
    return Form(
        DiagnosticCfg,
        {
            "sweep": Range(1.0, 2.0, expts=3),
            "tones": [
                {"name": f"Q{i + 1}", "frequency": Expr(f"Q{i + 1}.freq"), "gain": 0.1}
                for i in range(6)
            ],
            "participants": [0],
        },
        fixed_elements=(FixedElements(("tones",), "name", ("participants",)),),
    )


DiagnosticAdapter = Adapter(
    spec=replace(SampleAdapter.spec, cfg_type=DiagnosticCfg),
    make_form=DiagnosticAdapter_make_form,
    run=SampleAdapter.run,
    guide=None,
    analysis=SampleAdapter.analysis,
    post_analysis=SampleAdapter.post_analysis,
)


@pytest.mark.parametrize("method", ["draft.read", "tab.describe_cfg"])
def test_cfg_diagnostics_include_every_original_tone_and_seed_without_mutation(
    form_rpc, method: str
) -> None:
    fixture, _, rpc = form_rpc
    fixture.registry.register("diagnostics", DiagnosticAdapter)
    tab = fixture.ctrl.tab_control.new_tab("diagnostics")
    owner = fixture.ctrl.cfg_resources.lookup(tab)
    before = owner.input.to_json()
    try:
        path = ["tones", 0, "frequency"]
        params = (
            {"tab_id": tab, "path": path}
            if method == "tab.describe_cfg"
            else {"target": {"kind": "tab", "tab_id": tab}, "path": path}
        )
        reply = rpc.call(method, params)
        assert reply["ok"], reply
        assert "diagnostics" in reply["result"], (
            "Cfg reads must include all-tone diagnostics"
        )
        diagnostics = {
            tuple(row["path"]): row for row in reply["result"]["diagnostics"]
        }
        for i in range(6):
            row = diagnostics[("tones", i, "frequency")]
            assert row == {
                "path": ["tones", i, "frequency"],
                "message": "Field required",
                "name": f"Q{i + 1}",
                "index": i,
                "seed_source": f"Q{i + 1}.freq",
                "seed_status": "missing",
                "uncalibrated": None,
            }
        assert diagnostics[("tones", 5, "gain")]["seed_status"] == "literal"
        assert diagnostics[("tones", 5, "gain")]["uncalibrated"] is None
        assert owner.input.to_json() == before
        owner.write({("tones", 5, "frequency"): 6000.0})
        updated = rpc.call(method, params)["result"]["diagnostics"]
        last = next(row for row in updated if row["path"] == ["tones", 5, "frequency"])
        assert last["message"] is None
        assert last["seed_source"] == "Q6.freq"
        assert last["seed_status"] == "missing", (
            "Editing does not rewrite seed provenance"
        )
    finally:
        fixture.ctrl.tab_control.close_tab(tab)


def test_seed_metadata_keeps_position_sources_and_only_declared_calibration(
    form_rpc,
) -> None:
    fixture, existing, rpc = form_rpc
    initial = rpc.call("draft.read", {"target": {"kind": "tab", "tab_id": existing}})
    assert "diagnostics" in initial["result"], "Cfg reads must expose seed diagnostics"

    def SeedMetadataAdapter_make_form(ctx: FormContext) -> Form[DiagnosticCfg]:
        del ctx
        return Form(
            DiagnosticCfg,
            {
                "sweep": Range(1.0, 2.0, expts=3),
                "tones": [
                    {"name": "A", "frequency": Expr("6000 + 1"), "gain": 0.1},
                    {"name": "B", "frequency": 6100.0, "gain": 0.2},
                    {"name": "C", "frequency": Expr("missing.freq"), "gain": 0.3},
                ],
                "participants": [1],
            },
            fixed_elements=(FixedElements(("tones",), "name", ("participants",)),),
        ).with_seed_metadata(
            {
                ("tones", 0, "gain"): FieldMeta(
                    description="Synthetic amplitude candidate",
                    calibration="uncalibrated",
                ),
            }
        )

    SeedMetadataAdapter = Adapter(
        spec=replace(SampleAdapter.spec, cfg_type=DiagnosticCfg),
        make_form=SeedMetadataAdapter_make_form,
        run=SampleAdapter.run,
        guide=None,
        analysis=SampleAdapter.analysis,
        post_analysis=SampleAdapter.post_analysis,
    )

    fixture.registry.register("seed-metadata", SeedMetadataAdapter)
    tab = fixture.ctrl.tab_control.new_tab("seed-metadata")
    try:
        observed = rpc.call("draft.read", {"target": {"kind": "tab", "tab_id": tab}})[
            "result"
        ]
        rows = {tuple(row["path"]): row for row in observed["diagnostics"]}
        assert rows[("tones", 0, "frequency")]["seed_source"] == "6000 + 1"
        assert rows[("tones", 0, "frequency")]["seed_status"] == "available"
        assert rows[("tones", 0, "gain")]["uncalibrated"] is True
        assert (
            rows[("tones", 0, "gain")]["seed_source"] == "Synthetic amplitude candidate"
        )
        assert rows[("tones", 1, "gain")]["uncalibrated"] is None
        assert rows[("tones", 2, "frequency")]["seed_status"] == "missing"
        assert rows[("tones", 2, "frequency")]["uncalibrated"] is None
        assert rows[("tones", 2, "gain")]["uncalibrated"] is None
        owner = fixture.ctrl.cfg_resources.lookup(tab)
        owner.refresh_sources()
        refreshed = rpc.call("draft.read", {"target": {"kind": "tab", "tab_id": tab}})[
            "result"
        ]
        assert refreshed == observed
        local = rpc.call("tab.describe_cfg", {"tab_id": tab, "path": ["tones", 1]})
        assert local["result"]["diagnostics"] == observed["diagnostics"]
    finally:
        fixture.ctrl.tab_control.close_tab(tab)


@pytest.fixture
def nested_list_rpc(form_rpc):
    class NestedListCfg(SampleCfg):
        readout: MuxReadoutCfg

    def make_form(_ctx: FormContext) -> Form[NestedListCfg]:
        return Form(
            NestedListCfg,
            {
                "readout": Slot("R.readout.mux", copy=True),
                "sweep": Range(1, 2, expts=3),
            },
        )

    fixture, _, rpc = form_rpc
    context = fixture.ctrl.context_control
    context.set_module(
        capture_focus(context).target,
        "R.readout.mux",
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
        reply = rpc.call("tab.describe_cfg", {"tab_id": tab, "path": ["tones"]})
        assert reply["ok"], reply
        local = reply["result"]
        target = local["description"]["target"]
        assert "elements" in target, (
            "Fixed-list description must expose original positions and names"
        )
        assert target["elements"] == [
            {"index": 0, "name": "A", "path": ["tones", 0]},
            {"index": 1, "name": "B", "path": ["tones", 1]},
        ]
        assert local["value"] == [{"label": "A", "gain": 1}, {"label": "B", "gain": 2}]
        reply = rpc.call(
            "tab.edit_cfg",
            {
                "tab_id": tab,
                "edits": [{"path": ["tones", 1, "gain"], "value": {"expr": "3 * 2"}}],
            },
        )
        assert reply["ok"], reply
        local = rpc.call(
            "tab.describe_cfg", {"tab_id": tab, "path": ["tones", 1, "gain"]}
        )
        assert local["ok"], local
        assert local["result"]["description"]["path"] == ["tones", 1, "gain"]
        assert local["result"]["input_present"] is True
        assert local["result"]["input"] == {"expr": "3 * 2"}
        assert local["result"]["value"] == 6
        refused = rpc.call(
            "tab.edit_cfg",
            {"tab_id": tab, "edits": [{"path": ["tones", 0, "label"], "value": "C"}]},
        )
        assert not refused["ok"], refused
        assert refused["error"]["reason"] == "form_input_rejected"
        assert refused["error"]["data"]["form_path"] == ["tones", 0, "label"]
        unchanged = rpc.call(
            "tab.describe_cfg", {"tab_id": tab, "path": ["tones", 0, "label"]}
        )
        assert unchanged["ok"], unchanged
        assert unchanged["result"]["input"] == "A"
        for path in [
            ["tones", "1", "gain"],
            ["tones", -1],
            ["tones", 2],
            ["tones", True],
        ]:
            invalid = rpc.call("tab.describe_cfg", {"tab_id": tab, "path": path})
            assert not invalid["ok"], invalid
            assert invalid["error"]["code"] == "invalid_params"
            assert invalid["error"]["reason"] == "form_path"
            assert invalid["error"]["data"]["form_path"] == path
    finally:
        fixture.ctrl.tab_control.close_tab(tab)
