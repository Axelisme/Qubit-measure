"""Form RPC observations and atomic writes on an in-process app connection."""

from dataclasses import replace
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel, Field, create_model
from zcu_tools.cfg_model import Range
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
)
from zcu_tools.gui.app.measure.services.form_contracts import (
    CfgPreconditionError,
    CfgPreconditionReason,
)
from zcu_tools.gui.form import FormInput, FormModel
from zcu_tools.gui.form_adapter import Form, FormContext

from tests.device._snapshot_fakes import SnapshotDevice
from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._live_form import LiveBiasAdapter, other_hardware_operation
from tests.gui.app.measure._synthetic import SampleAdapter, SampleCfg

from ._form_rpc import FormRpc, ModuleRpcAdapter
from ._helpers import Fixture


class TupleCfg(SampleCfg):
    samples: tuple[complex, ...] = (1 + 2j, 3 - 4j)


def TupleAdapter_make_form(ctx: FormContext) -> Form[TupleCfg]:
    del ctx
    return Form(TupleCfg, {"sweep": Range(1.0, 2.0, expts=3)})


TupleAdapter = Adapter(
    spec=replace(SampleAdapter.spec, cfg_type=TupleCfg),
    make_form=TupleAdapter_make_form,
    run=SampleAdapter.run,
    guide=None,
    analysis=SampleAdapter.analysis,
    post_analysis=SampleAdapter.post_analysis,
)


class ExtraInputs(BaseModel):
    scale: float = Field(default=1.0, ge=0)


class ExtraInput(SampleCfg):
    extras: ExtraInputs = Field(default_factory=ExtraInputs)


def ExtrasAdapter_make_form(ctx: FormContext) -> Form[ExtraInput]:
    del ctx
    return Form(
        ExtraInput,
        {"sweep": Range(1.0, 2.0, expts=3)},
    )


ExtrasAdapter = Adapter(
    spec=replace(SampleAdapter.spec, cfg_type=SampleCfg),
    make_form=ExtrasAdapter_make_form,
    run=SampleAdapter.run,
    guide=None,
    analysis=SampleAdapter.analysis,
    post_analysis=SampleAdapter.post_analysis,
)


def test_dangling_module_rejects_unrelated_rpc_write_without_publication(
    form_rpc: tuple[Fixture, str, FormRpc],
) -> None:
    fixture, _, rpc = form_rpc
    fixture.registry.register("module-rpc", ModuleRpcAdapter)
    tab = fixture.ctrl.tab_control.new_tab("module-rpc")
    try:
        owner = fixture.ctrl.cfg_resources.lookup(tab)
        owner.restore_input(
            FormInput(
                owner.input.model,
                {
                    **owner.input.data,
                    "pulse": {"kind": "ref", "name": "Q1.gone"},
                },
            )
        )
        before = rpc.call("draft.read", {"target": {"kind": "tab", "tab_id": tab}})
        assert before["ok"], before
        assert any(
            error["path"] == ["pulse"] and "Q1.gone" in error["message"]
            for error in before["result"]["errors"]
        )
        version_key = f"tab:{tab}:cfg"
        version = fixture.state.version.get(version_key)
        notices: list[str] = []
        owner.subscribe(lambda: notices.append("changed"))

        refused = rpc.call(
            "draft.edit",
            {
                "target": {"kind": "tab", "tab_id": tab},
                "ops": [{"path": ["gain"], "value": 0.75}],
            },
        )

        assert not refused["ok"], refused
        error = refused["error"]
        assert error["code"] == "invalid_params"
        assert error["reason"] == "form_source"
        assert "pulse.name" in error["message"]
        assert "Q1.gone" in error["message"]
        assert "not in the captured library" in error["message"]
        assert (
            rpc.call("draft.read", {"target": {"kind": "tab", "tab_id": tab}}) == before
        )
        assert fixture.state.version.get(version_key) == version
        assert notices == []
    finally:
        fixture.ctrl.tab_control.close_tab(tab)


def test_describe_reads_current_local_input_and_errors_as_observer(
    form_rpc,
) -> None:
    fixture, tab, rpc = form_rpc
    owner = fixture.ctrl.cfg_resources.lookup(tab)
    owner.write({("gain",): {"expr": "1 / 0"}})
    before = owner.input.data
    fixture.ctrl.control_identity.reclaim_local()
    fixture.state.set_tab_running(tab, running=True)
    try:
        local = describe(rpc, tab, ["gain"])
        assert local["target"]["expression"]
        assert local["path"] == ["gain"]
        assert local["children"] == []
        assert local["input_present"] is True
        assert local["input"] == {"expr": "1 / 0"}
        assert local["value"] is None
        assert local["errors"][0]["path"] == ["gain"]
        assert owner.input.data == before
    finally:
        fixture.state.set_tab_running(tab, running=False)


class FailingOptionsExtras(FormModel):
    amount: float = 1.0
    broken: ClassVar[bool] = False

    @classmethod
    def options(cls, _env):
        if cls.broken:
            raise ValueError("Synthetic declaration failed")
        return {}


class FailingOptionsInput(SampleCfg):
    extras: FailingOptionsExtras = Field(default_factory=FailingOptionsExtras)


class FailingOptionsObserver(FormModel):
    @classmethod
    def options(cls, env):
        return FailingOptionsExtras.options(env)


def FailingOptionsAdapter_make_form(ctx: FormContext) -> Form[FailingOptionsInput]:
    del ctx
    form = Form(
        FailingOptionsInput,
        {"sweep": Range(1.0, 2.0, expts=3)},
    )
    form.model = create_model(
        "FailingOptionsForm", __base__=(FailingOptionsObserver, form.model)
    )
    return form


FailingOptionsAdapter = Adapter(
    spec=replace(SampleAdapter.spec, cfg_type=SampleCfg),
    make_form=FailingOptionsAdapter_make_form,
    run=SampleAdapter.run,
    guide=None,
    analysis=SampleAdapter.analysis,
    post_analysis=SampleAdapter.post_analysis,
)


def test_describe_does_not_classify_author_valueerror_as_bad_path(form_rpc) -> None:
    fixture, _, rpc = form_rpc
    fixture.registry.register("failing-options", FailingOptionsAdapter)
    tab = fixture.ctrl.tab_control.new_tab("failing-options")
    try:
        FailingOptionsExtras.broken = True
        reply = rpc.call(
            "draft.describe",
            {"target": {"kind": "tab", "tab_id": tab}, "path": ["extras"]},
        )
        assert not reply["ok"]
        assert reply["error"]["code"] == "controller_error", reply
    finally:
        FailingOptionsExtras.broken = False
        fixture.ctrl.tab_control.close_tab(tab)


class MissingValuesCfg(SampleCfg):
    required_value: float
    nullable_value: float | None = None


def MissingValuesAdapter_make_form(ctx: FormContext) -> Form[MissingValuesCfg]:
    del ctx
    return Form(MissingValuesCfg, {"sweep": Range(1.0, 2.0, expts=3)})


MissingValuesAdapter = Adapter(
    spec=replace(SampleAdapter.spec, cfg_type=MissingValuesCfg),
    make_form=MissingValuesAdapter_make_form,
    run=SampleAdapter.run,
    guide=None,
    analysis=SampleAdapter.analysis,
    post_analysis=SampleAdapter.post_analysis,
)


def test_describe_distinguishes_missing_from_null(form_rpc) -> None:
    fixture, _, rpc = form_rpc
    fixture.registry.register("missing-values", MissingValuesAdapter)
    tab = fixture.ctrl.tab_control.new_tab("missing-values")
    try:
        fixture.ctrl.cfg_resources.lookup(tab).write({("nullable_value",): None})
        missing = describe(rpc, tab, ["required_value"])
        null = describe(rpc, tab, ["nullable_value"])
        assert missing["input_present"] is False
        assert null["input_present"] is True
        assert missing["input"] is null["input"] is None
        assert missing["errors"][0]["path"] == ["required_value"]
        assert null["errors"] == []
    finally:
        fixture.ctrl.tab_control.close_tab(tab)


def test_reset_returns_fresh_form_defaults_and_keeps_results(form_rpc) -> None:
    fixture, tab, rpc = form_rpc
    owner = fixture.ctrl.cfg_resources.lookup(tab)
    initial = owner.input.data
    owner.write({("gain",): 0.75})
    reply = rpc.call("tab.reset_cfg", {"tab_id": tab})
    assert reply["ok"], reply
    assert reply["result"]["input"] == initial
    assert reply["result"]["errors"] == []


def test_reset_aliases_fixes_parameter_reads_until_next_reset(form_rpc) -> None:
    from tests.resources.entry.fakes import (
        register_fakes,
        registry_state,
        restore_registry,
    )

    fixture, tab, rpc = form_rpc
    before = registry_state()
    try:
        register_fakes()
        context = fixture.ctrl.context_control
        context.add_component(
            "Q1", "fake/drive/a", {"rate": 10.0}, point=context.current_point_label()
        )
        context.add_component(
            "Q2", "fake/drive/a", {"rate": 20.0}, point=context.current_point_label()
        )
        rows = context.get_aliases(point=context.current_point_label())
        reset = rpc.call("tab.reset_cfg", {"tab_id": tab, "aliases": {"qubit": "Q2"}})
        assert reset["ok"], reset
        context.set_parameter(
            capture_focus(context).target,
            "Q2.rate",
            25.0,
        )
        query = {"tab_id": tab, "paths": ["$qubit.rate"], "module_refs": []}
        frozen = rpc.call("tab.parameter_read", query)
        assert frozen["ok"], frozen
        assert frozen["result"] == {"values": {"$qubit.rate": 20.0}, "modules": {}}
        assert (
            rpc.call("draft.read", {"target": {"kind": "tab", "tab_id": tab}})[
                "result"
            ]["input"]
            == reset["result"]["input"]
        )
        assert context.get_aliases(point=context.current_point_label()) == rows
        reset = rpc.call("tab.reset_cfg", {"tab_id": tab, "aliases": {"qubit": "Q1"}})
        assert reset["ok"], reset
        assert rpc.call("tab.parameter_read", query)["result"]["values"] == {
            "$qubit.rate": 10.0
        }
    finally:
        restore_registry(before)


def test_refresh_rpc_recaptures_aliases_preserving_input_and_obeys_admission(
    form_rpc,
) -> None:
    from tests.resources.entry.fakes import (
        register_fakes,
        registry_state,
        restore_registry,
    )

    fixture, tab, rpc = form_rpc
    before = registry_state()
    try:
        register_fakes()
        context = fixture.ctrl.context_control
        context.add_component(
            "Q1", "fake/drive/a", {"rate": 10.0}, point=context.current_point_label()
        )
        context.add_component(
            "Q2", "fake/drive/a", {"rate": 20.0}, point=context.current_point_label()
        )
        owner = fixture.ctrl.cfg_resources.lookup(tab)
        owner.write({("gain",): {"expr": "$qubit.rate / 100"}})
        authored = owner.input.data
        rows = context.get_aliases(point=context.current_point_label())
        reply = rpc.call(
            "tab.refresh_sources", {"tab_id": tab, "aliases": {"qubit": "Q2"}}
        )
        assert reply["ok"], reply
        assert reply["result"]["input"] == authored
        assert {
            tuple(item["path"]): item["value"] for item in reply["result"]["values"]
        }[("gain",)] == 0.2
        assert context.get_aliases(point=context.current_point_label()) == rows
        context.set_parameter(
            capture_focus(context).target,
            "Q2.rate",
            30.0,
        )
        assert owner.preview().values[("gain",)] == 0.2
        fixture.state.set_tab_running(tab, running=True)
        try:
            busy = rpc.call("tab.refresh_sources", {"tab_id": tab})
            assert busy["error"]["code"] == "precondition_failed", busy
            assert busy["error"]["reason"] == "mutation_blocked", busy
        finally:
            fixture.state.set_tab_running(tab, running=False)
        fixture.ctrl.control_identity.reclaim_local()
        rejected = rpc.call("tab.refresh_sources", {"tab_id": tab})
        assert rejected["error"]["code"] == "precondition_failed", rejected
        assert rejected["error"]["reason"] == "not_holder", rejected
        assert owner.input.data == authored
        assert owner.preview().values[("gain",)] == 0.2
    finally:
        restore_registry(before)


@pytest.fixture
def live_form(form_rpc: tuple[Fixture, str, FormRpc]):
    fixture, _, rpc = form_rpc
    ctrl = fixture.ctrl
    bias, unused = SnapshotDevice(), SnapshotDevice()
    ctrl.session_services.device.register_device("bias", bias)
    ctrl.session_services.device.register_device("unused", unused)
    bias.value = 0.75
    bias.events.clear()
    unused.events.clear()
    fixture.registry.register("live-bias", LiveBiasAdapter)
    tab = ctrl.tab_control.new_tab("live-bias")
    try:
        assert bias.events == unused.events == []
        yield ctrl, tab, rpc, bias, unused
    finally:
        ctrl.tab_control.close_tab(tab)
        ctrl.session_services.device.close_all_devices()


def test_form_rpc_refresh_revalidates_and_reset_seeds_using_live_values(
    live_form,
) -> None:
    ctrl, tab, rpc, bias, unused = live_form
    owner = ctrl.cfg_resources.lookup(tab)
    assert owner.preview().values[("sweep", "start")] == 0.0
    owner.write({("gain",): 0.75})
    assert owner.preview().errors is not None
    authored = owner.input.data

    refreshed = rpc.call("tab.refresh_sources", {"tab_id": tab})
    assert refreshed["ok"], refreshed
    assert refreshed["result"]["input"] == authored
    assert refreshed["result"]["errors"] == []
    assert bias.events == unused.events == ["read"]

    bias.value = 0.5
    reset = rpc.call("tab.reset_cfg", {"tab_id": tab})
    assert reset["ok"], reset
    assert reset["result"]["input"]["sweep"]["start"] == 0.5
    assert reset["result"]["input"]["gain"] == 0.1
    assert bias.events == unused.events == ["read", "read"]


@pytest.mark.parametrize("method", ["tab.refresh_sources", "tab.reset_cfg"])
@pytest.mark.parametrize("blocked_by", ["read_failure", "run", "workflow", "device"])
def test_form_rpc_preserves_input_and_sources_when_device_preflight_fails(
    live_form, method: str, blocked_by: str
) -> None:
    ctrl, tab, rpc, bias, unused = live_form
    target = {"kind": "tab", "tab_id": tab}
    ctrl.cfg_resources.lookup(tab).write({("gain",): 0.75})
    before = rpc.call("draft.read", {"target": target})
    assert before["result"]["errors"]

    if blocked_by == "read_failure":
        unused.read_failure = OSError("synthetic timeout")
        reply = rpc.call(method, {"tab_id": tab})
        reason, message = "device_read_failed", ("unused", "synthetic timeout")
        reads = ["read"]
    else:
        with ctrl.session_services.runner.inline(other_hardware_operation(blocked_by)):
            reply = rpc.call(method, {"tab_id": tab})
        reason, message = "device_busy", (blocked_by, "other")
        reads = []

    assert not reply["ok"], reply
    assert bias.events == unused.events == reads
    assert reply["error"]["code"] == "precondition_failed", reply
    assert reply["error"]["reason"] == reason, reply
    assert all(part in reply["error"]["message"] for part in message), reply
    assert rpc.call("draft.read", {"target": target}) == before


def test_form_tuple_complex_values_have_lossless_json_projection(form_rpc) -> None:
    fixture, _, rpc = form_rpc
    fixture.registry.register("tuple", TupleAdapter)
    tab = fixture.ctrl.tab_control.new_tab("tuple")
    try:
        reply = rpc.call("draft.read", {"target": {"kind": "tab", "tab_id": tab}})
        assert reply["ok"], reply
        observed = reply["result"]
        leaves = {tuple(item["path"]): item["value"] for item in observed["values"]}
        assert leaves[("samples",)] == [
            {"__complex__": [1.0, 2.0]},
            {"__complex__": [3.0, -4.0]},
        ]
        assert observed["input"]["samples"] == leaves[("samples",)]
        assert observed["errors"] == []
    finally:
        fixture.ctrl.tab_control.close_tab(tab)


def test_extras_errors_keep_authored_input_and_other_preview_values(form_rpc) -> None:
    fixture, _, rpc = form_rpc
    fixture.registry.register("extras", ExtrasAdapter)
    tab = fixture.ctrl.tab_control.new_tab("extras")
    try:
        target = {"kind": "tab", "tab_id": tab}
        reply = rpc.call(
            "draft.edit",
            {"target": target, "ops": [{"path": ["extras", "scale"], "value": -1.0}]},
        )
        assert reply["ok"], reply
        observed = rpc.call("draft.read", {"target": target})["result"]
        assert observed["input"]["extras"]["scale"] == -1.0
        assert observed["errors"][0]["path"] == ["extras", "scale"]
        leaves = {tuple(item["path"]): item["value"] for item in observed["values"]}
        assert leaves[("gain",)] == 0.1
    finally:
        fixture.ctrl.tab_control.close_tab(tab)


def test_run_aliases_rejected_before_view_or_operation_effects(form_rpc) -> None:
    fixture, tab, rpc = form_rpc
    selected = []
    fixture.view.select_tab_pane.side_effect = lambda *args: selected.append(args)
    reply = rpc.call("tab.run_start", {"tab_id": tab, "aliases": {"qubit": "Q2"}})
    assert reply["ok"] is False
    assert reply["error"]["reason"] == "run_aliases_not_supported", reply
    assert selected == []
    assert fixture.ctrl.tab_control.get_running_tab_id() is None


def test_headless_sampling_commands_project_actual_values_and_reset(form_rpc):
    fixture, tab, rpc = form_rpc
    owner = fixture.ctrl.cfg_resources.lookup(tab)
    owner.write({("sweep", "start"): 0, ("sweep", "stop"): 1, ("sweep", "n"): 5})
    commands = describe(rpc, tab, ["sweep"])["target"].get("commands", [])
    command = next(item for item in commands if item["name"] == "to_step")
    assert command["inputs"] == [
        ["sweep", "start"],
        ["sweep", "stop"],
        ["sweep", "n"],
    ]
    reply = run_command(rpc, tab, ["sweep"], command["name"])
    assert reply["ok"], reply
    owner.write({("sweep", "step"): 0.3})
    before = owner.input.to_json()
    stop = ["sweep", "stop"]
    observed = rpc.call(
        "draft.read", {"target": {"kind": "tab", "tab_id": tab}, "path": stop}
    )["result"]
    assert observed["input"] == 1
    assert observed["values"] == [{"path": stop, "value": pytest.approx(0.9)}]
    assert owner.input.to_json() == before
    reset = rpc.call("tab.reset_cfg", {"tab_id": tab})
    assert reset["ok"], reset
    assert "n" in reset["result"]["input"]["sweep"]
    assert "step" not in reset["result"]["input"]["sweep"]


def test_headless_coordinate_command_observation_and_active_paths(form_rpc):
    fixture, tab, rpc = form_rpc
    owner = fixture.ctrl.cfg_resources.lookup(tab)
    owner.write({("sweep", "start"): 10, ("sweep", "stop"): 4, ("sweep", "n"): 4})
    commands = describe(rpc, tab, ["sweep"])["target"].get("commands", [])
    assert commands, "Sweep row must expose coordinate commands"
    command = commands[0]
    assert command["inputs"] == [["sweep", "start"], ["sweep", "stop"]]
    assert command["target"] == ["sweep"]
    changed = run_command(rpc, tab, ["sweep"], command["name"])
    assert changed["ok"], changed
    assert owner.input.data["sweep"] == {
        "kind": "center",
        "center": 7.0,
        "span": -6.0,
        "n": 4,
    }
    assert owner.accept().values["sweep"] == {
        "start": 10.0,
        "stop": 4.0,
        "expts": 4,
        "step": -2.0,
    }
    inactive = run_command(rpc, tab, ["sweep", "start"], command["name"])
    assert not inactive["ok"]
    assert inactive["error"]["reason"] == "form_path"
    before = owner.input.to_json()
    unknown = run_command(rpc, tab, ["sweep"], "not-a-command")
    assert not unknown["ok"]
    assert owner.input.to_json() == before
    owner.write({("sweep", "center"): {"expr": "1 / 0"}})
    back = describe(rpc, tab, ["sweep"])["target"]["commands"][0]["name"]
    before = owner.input.to_json()
    rejected = run_command(rpc, tab, ["sweep"], back)
    assert not rejected["ok"]
    assert owner.input.to_json() == before
    with pytest.raises(CfgPreconditionError) as invalid:
        owner.accept()
    assert invalid.value.reason is CfgPreconditionReason.NOT_VALID


def describe(rpc: FormRpc, tab: str, path: list[str | int]) -> dict[str, Any]:
    """Return one field's draft.describe result."""
    reply = rpc.call(
        "draft.describe", {"target": {"kind": "tab", "tab_id": tab}, "path": path}
    )
    assert reply["ok"], reply
    return reply["result"]


def run_command(
    rpc: FormRpc, tab: str, path: list[str | int], name: str
) -> dict[str, Any]:
    """Reply of a draft.edit holding only one field command."""
    return rpc.call(
        "draft.edit",
        {
            "target": {"kind": "tab", "tab_id": tab},
            "ops": [{"path": path, "command": name}],
        },
    )
