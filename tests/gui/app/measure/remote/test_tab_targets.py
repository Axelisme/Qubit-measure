"""Explicit target capture through the shipped remote tab/app/context seam."""

from collections.abc import Generator
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from zcu_tools.cfg_model import ConstWaveformCfg, Expr, PulseSpec, Range
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    SessionEnv,
)
from zcu_tools.gui.app.measure.controller import Controller
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.remote import ControlOptions, RemoteControlAdapter
from zcu_tools.gui.app.measure.remote.handlers.draft import h_draft_read
from zcu_tools.gui.app.measure.remote.handlers.tab import (
    h_tab_new,
    h_tab_parameter_read,
    h_tab_reset_cfg,
)
from zcu_tools.gui.app.measure.state import State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.gui.remote.errors import ErrorCode, RemoteError
from zcu_tools.gui.session.adapters.qt_background import BackgroundRunner
from zcu_tools.gui.session.context_types import EntryRequest
from zcu_tools.resources.entry import ResultEntry, component_registry

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target
from tests.gui.app.measure._synthetic import SampleAdapter, SampleCfg
from tests.resources.entry.fakes import (
    Driver,
    register_fakes,
    registry_state,
    restore_registry,
)


class LibraryDriver(Driver):
    module: dict[str, str]


class TargetCfg(SampleCfg):
    rate: float = 1.0


def TargetAdapter_make_form(ctx: FormContext) -> Form[TargetCfg]:
    del ctx
    return Form(
        TargetCfg,
        {"sweep": Range(1.0, 2.0, expts=3), "rate": Expr("$driver.rate")},
    )


TargetAdapter = Adapter(
    spec=replace(SampleAdapter.spec, cfg_type=TargetCfg),
    make_form=TargetAdapter_make_form,
    run=SampleAdapter.run,
    guide=None,
    analysis=SampleAdapter.analysis,
    post_analysis=SampleAdapter.post_analysis,
)


def RolelessAdapter_make_form(ctx: FormContext) -> Form[TargetCfg]:
    del ctx
    return Form(TargetCfg, {"sweep": Range(1.0, 2.0, expts=3)})


RolelessAdapter = Adapter(
    spec=replace(SampleAdapter.spec, cfg_type=TargetCfg),
    make_form=RolelessAdapter_make_form,
    run=SampleAdapter.run,
    guide=None,
    analysis=SampleAdapter.analysis,
    post_analysis=SampleAdapter.post_analysis,
)


@dataclass
class TargetApplication:
    state: State
    controller: Controller
    remote: RemoteControlAdapter


@pytest.fixture
def application(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[TargetApplication]:
    before = registry_state()
    try:
        register_fakes()
        component_registry.register("fake/drive/library", LibraryDriver)
        installed = registry_state()
        registry = Registry()
        registry.register("targeted", TargetAdapter)
        registry.register("roleless", RolelessAdapter)
        state = State(SessionEnv(parameters=None, soc=None, soccfg=None))
        background = BackgroundRunner()
        monkeypatch.setattr(
            "zcu_tools.gui.app.measure.services.app_services.BackgroundRunner",
            lambda: background,
        )
        controller = Controller(
            state, registry, None, BaseEventBus(), project_root=str(tmp_path)
        )
        entry = ResultEntry.create(
            "entry",
            result_root=tmp_path / "result",
            database_root=tmp_path / "Database",
        )
        point = entry.new_point("working", description="")
        with point.edit() as draft:
            draft.add_component("Q1", kind="fake/drive/a", rate=10.0, sense="R1")
            draft.add_component(
                "Q2",
                kind="fake/drive/a",
                rate=20.0,
                source="Q1",
                energy_a=None,
                sense="R2",
            )
            for name in ("S1", "R1", "R2", "R3"):
                draft.add_component(name, kind="fake/sensor", rate=30.0)
            draft.add_component(
                "QL",
                kind="fake/drive/library",
                rate=40.0,
                module={"pi": "driver.pulses.pi"},
            )
        with entry.library("working").edit() as draft:
            draft.set_module(
                "QL.pulses.pi",
                PulseSpec(
                    ch=0,
                    nqz=1,
                    freq=100.0,
                    gain=0.25,
                    waveform=ConstWaveformCfg(length=0.05),
                ),
            )
        controller.entry_control.open_entry(EntryRequest("entry"))
        controller.entry_control.use_point("working")
        context = controller.context_control
        context.apply_aliases({"driver": "Q1"}, point=context.current_point_label())
        remote = RemoteControlAdapter(
            controller, ControlOptions(port=0), controller.owner_scheduler
        )
        yield TargetApplication(state, controller, remote)
        assert background.quiesce()
        for tab_id in tuple(state.list_tab_ids()):
            controller.tab_control.close_tab(tab_id)
        assert registry_state() == installed
    finally:
        restore_registry(before)


def test_named_aliases_apply_to_parameter_and_library_queries_without_mutating_sources(
    application: TargetApplication,
) -> None:
    context = application.controller.context_control
    context.apply_aliases(
        {"other": "Q1", "driver": "Q1", "sense": "$driver.sense"},
        point=context.current_point_label(),
    )
    tab_id = application.controller.tab_control.new_tab("targeted")
    rows = context.get_aliases(point=context.current_point_label())
    h_tab_reset_cfg(
        application.remote,
        {"tab_id": tab_id, "aliases": {"driver": "QL", "sense": "R2"}},
    )
    versions = application.state.version.snapshot()
    publication = h_draft_read(
        application.remote, {"target": {"kind": "tab", "tab_id": tab_id}, "path": []}
    )
    result = h_tab_parameter_read(
        application.remote,
        {
            "tab_id": tab_id,
            "paths": ["$driver.rate", "$sense.rate", "$other.rate"],
            "module_refs": ["$driver.pulses.pi"],
        },
    )
    assert result == {
        "values": {"$driver.rate": 40.0, "$sense.rate": 30.0, "$other.rate": 10.0},
        "modules": {"$driver.pulses.pi": "QL.pulses.pi"},
    }
    assert context.get_aliases(point=context.current_point_label()) == rows
    assert application.state.version.snapshot() == versions
    assert (
        h_draft_read(
            application.remote,
            {"target": {"kind": "tab", "tab_id": tab_id}, "path": []},
        )
        == publication
    )


def test_parameter_read_uses_current_sources_and_temporary_aliases(
    application: TargetApplication,
) -> None:
    tab_id = h_tab_new(application.remote, {"adapter_name": "targeted"})["tab_id"]
    assert isinstance(tab_id, str)
    context = application.controller.context_control
    context.set_parameter(
        require_target(capture_focus(context)),
        "Q2.rate",
        25.0,
    )
    original_rows = context.get_aliases(point=context.current_point_label())
    h_tab_reset_cfg(application.remote, {"tab_id": tab_id, "aliases": {"driver": "Q2"}})
    sources = h_tab_parameter_read(
        application.remote,
        {
            "tab_id": tab_id,
            "paths": ["$driver.rate", "$driver.energy_a", "$driver.not_supplied"],
            "module_refs": [],
        },
    )
    assert sources == {
        "values": {"$driver.rate": 25.0, "$driver.energy_a": None},
        "modules": {},
    }
    assert context.get_aliases(point=context.current_point_label()) == original_rows


def test_parameter_read_resolves_library_slots_in_current_temporary_source(
    application: TargetApplication,
) -> None:
    tab_id = h_tab_new(application.remote, {"adapter_name": "targeted"})["tab_id"]
    context = application.controller.context_control
    context.set_parameter(
        require_target(capture_focus(context)),
        "QL.module.pi",
        "QL.pulses.missing",
    )
    context.set_module(
        require_target(capture_focus(context)),
        "QL.pulses.later",
        PulseSpec(
            ch=0,
            nqz=1,
            freq=200.0,
            gain=0.25,
            waveform=ConstWaveformCfg(length=0.05),
        ),
    )
    h_tab_reset_cfg(application.remote, {"tab_id": tab_id, "aliases": {"driver": "QL"}})
    sources = h_tab_parameter_read(
        application.remote,
        {
            "tab_id": tab_id,
            "paths": [],
            "module_refs": [
                "$driver.module.pi",
                "$driver.pulses.pi",
                "QL.pulses.pi",
                "$driver.pulses.later",
            ],
        },
    )
    assert sources == {
        "values": {},
        "modules": {
            "$driver.module.pi": None,
            "$driver.pulses.pi": "QL.pulses.pi",
            "QL.pulses.pi": "QL.pulses.pi",
            "$driver.pulses.later": "QL.pulses.later",
        },
    }


def test_parameter_read_rejects_missing_alias(
    application: TargetApplication,
) -> None:
    from zcu_tools.resources.entry.errors import RoleResolutionError

    tab_id = h_tab_new(application.remote, {"adapter_name": "targeted"})["tab_id"]
    with pytest.raises(RoleResolutionError):
        h_tab_parameter_read(
            application.remote,
            {"tab_id": tab_id, "paths": ["$qubit.freq"], "module_refs": []},
        )


def test_parameter_read_roleless_tab_can_read_current_concrete_paths(
    application: TargetApplication,
) -> None:
    tab_id = h_tab_new(application.remote, {"adapter_name": "roleless"})["tab_id"]
    assert h_tab_parameter_read(
        application.remote,
        {"tab_id": tab_id, "paths": ["Q2.rate"], "module_refs": ["QL.pulses.pi"]},
    ) == {"values": {"Q2.rate": 20.0}, "modules": {"QL.pulses.pi": "QL.pulses.pi"}}


def test_target_cfg_uses_fixed_source_until_reset(
    application: TargetApplication,
) -> None:
    tab_id = application.controller.tab_control.new_tab("targeted")
    owner = application.state.get_tab(tab_id).cfg
    owner.write({("rate",): {"expr": "$driver.rate"}})
    before = h_draft_read(
        application.remote, {"target": {"kind": "tab", "tab_id": tab_id}, "path": []}
    )
    context = application.controller.context_control
    context.set_parameter(
        require_target(capture_focus(context)),
        "Q1.rate",
        19.0,
    )
    assert (
        h_draft_read(
            application.remote,
            {"target": {"kind": "tab", "tab_id": tab_id}, "path": []},
        )
        == before
    )
    reset = h_tab_reset_cfg(
        application.remote, {"tab_id": tab_id, "aliases": {"driver": "Q2"}}
    )
    values = reset["values"]
    if not isinstance(values, list):
        raise TypeError("Expected Form values")
    assert {tuple(item["path"]): item["value"] for item in values}[("rate",)] == 20.0


@pytest.mark.parametrize("target", ["", " ", 2, False])
def test_reset_rejects_malformed_alias_target(
    application: TargetApplication, target: object
) -> None:
    tab_id = application.controller.tab_control.new_tab("targeted")
    with pytest.raises(RemoteError) as caught:
        h_tab_reset_cfg(
            application.remote, {"tab_id": tab_id, "aliases": {"driver": target}}
        )
    assert caught.value.reason == "invalid_aliases"


@pytest.mark.parametrize("field", ["paths", "module_refs"])
@pytest.mark.parametrize("invalid", [None, "driver.rate", [""], ["  "], [False], [12]])
def test_parameter_read_rejects_invalid_query_arrays(
    application: TargetApplication, field: str, invalid: object
) -> None:
    tab_id = h_tab_new(application.remote, {"adapter_name": "targeted"})["tab_id"]
    with pytest.raises(RemoteError) as caught:
        h_tab_parameter_read(
            application.remote,
            {"tab_id": tab_id, "paths": [], "module_refs": [], field: invalid},
        )
    assert caught.value.code is ErrorCode.INVALID_PARAMS
