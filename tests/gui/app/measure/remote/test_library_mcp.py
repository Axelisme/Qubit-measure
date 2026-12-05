"""ModuleLibrary tools through the public MCP handler and live GUI socket."""

from __future__ import annotations

import pytest
from zcu_tools.cfg_model import ConstWaveformCfg, PulseResetSpec, PulseSpec
from zcu_tools.gui.session.context_types import LibraryChange
from zcu_tools.mcp.measure.session import GuiRpcError

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target

from ._helpers import Fixture, mcp_client


@pytest.fixture()
def library_client(qapp, tmp_path):
    fx = Fixture(
        active_label="ctx001",
        project_root=str(tmp_path / "project"),
    )
    context = fx.ctrl.context_control
    context.set_waveform(
        require_target(capture_focus(context)),
        "Q1.waveforms.seed",
        ConstWaveformCfg(length=0.1),
    )
    fx.start()
    bridge, invoke = mcp_client(fx.service.port, tmp_path)
    try:
        invoke("connect", {"port": fx.service.port})
        yield invoke, fx
    finally:
        bridge.disconnect()
        fx.stop()


def waveforms(fx):
    library = capture_focus(fx.ctrl.context_control).library
    return {
        key: library.waveform_spec(key).model_dump(mode="python")
        for key in library.waveform_keys()
    }


def modules(fx):
    library = capture_focus(fx.ctrl.context_control).library
    return {
        key: library.module_spec(key).model_dump(mode="python")
        for key in library.module_keys()
    }


@pytest.mark.parametrize("kind", ["module", "waveform"])
def test_ml_rename_then_delete_updates_only_the_selected_collection(
    library_client, kind
):
    _, fx = library_client
    control = fx.ctrl.context_control
    target = require_target(capture_focus(control))
    control.set_module(
        target,
        "Q1.reset.seed",
        PulseResetSpec(
            pulse_cfg=PulseSpec(
                ch=0, nqz=1, freq=100.0, gain=0.2, waveform="Q1.waveforms.seed"
            )
        ),
    )
    selected = modules if kind == "module" else waveforms
    other = waveforms if kind == "module" else modules
    family = "reset" if kind == "module" else "waveforms"
    other_family = "waveforms" if kind == "module" else "reset"
    seed = f"Q1.{family}.seed"
    moved = f"Q1.{family}.moved"
    other_seed = f"Q1.{other_family}.seed"
    before = selected(fx)[seed]
    other_before = other(fx)[other_seed]
    fx.ctrl.context_control.apply_library_change(
        capture_focus(fx.ctrl.context_control),
        LibraryChange(kind, "rename", seed, new_path=moved),
    )
    assert seed not in selected(fx)
    assert selected(fx)[moved] == before
    assert other(fx)[other_seed] == other_before
    fx.ctrl.context_control.apply_library_change(
        capture_focus(fx.ctrl.context_control),
        LibraryChange(kind, "delete", moved),
    )
    assert moved not in selected(fx)
    assert other(fx)[other_seed] == other_before


def test_ml_rename_rejects_collision_without_overwriting(library_client):
    invoke, fx = library_client
    fx.ctrl.context_control.set_waveform(
        require_target(capture_focus(fx.ctrl.context_control)),
        "Q1.waveforms.occupied",
        ConstWaveformCfg(length=0.3),
    )
    invoke("rpc_call", {"method": "context.snapshot"})
    before = waveforms(fx)
    with pytest.raises(ValueError, match="exists|collision|already"):
        fx.ctrl.context_control.apply_library_change(
            capture_focus(fx.ctrl.context_control),
            LibraryChange(
                "waveform",
                "rename",
                "Q1.waveforms.seed",
                new_path="Q1.waveforms.occupied",
            ),
        )
    assert waveforms(fx) == before


def test_ml_get_index_and_named_cfg_are_read_only(library_client):
    invoke, fx = library_client
    listed = invoke("rpc_call", {"method": "context.snapshot", "params": {}})
    seed = listed["library"]["components"]["Q1"]["waveforms"]["seed"]
    assert seed["style"] == "const"
    named = invoke(
        "rpc_call",
        {
            "method": "context.snapshot",
            "params": {"path": ["library", "components", "Q1", "waveforms", "seed"]},
        },
    )
    assert named["value"] == waveforms(fx)["Q1.waveforms.seed"]
    with pytest.raises(GuiRpcError, match="missing"):
        invoke(
            "rpc_call",
            {
                "method": "context.snapshot",
                "params": {
                    "path": ["library", "components", "Q1", "waveforms", "missing"]
                },
            },
        )
    assert sorted(waveforms(fx)) == ["Q1.waveforms.seed"]
