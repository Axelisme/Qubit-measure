"""Standalone native envelope fields use the same ref/inline Form contract as modules."""

from pathlib import Path

import numpy as np
import pytest
from zcu_tools.cfg_model import ArbWaveformCfg as CoreArbWaveformCfg
from zcu_tools.cfg_model import Slot
from zcu_tools.gui.app.measure.services.tab_form import TabFormResource, TabFormSources
from zcu_tools.gui.form import FormEnv, FormErrors, FormState
from zcu_tools.gui.form_adapter import (
    Form,
    LogicalSelection,
    LogicalSource,
    apply_ops,
    read_field,
)
from zcu_tools.program.v2.modules.waveform import (
    ArbWaveformCfg,
    CosineWaveformCfg,
    GaussWaveformCfg,
)
from zcu_tools.resources.context.library import (
    LibrarySnapshot,
    ModuleLibraryDocument,
)
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from ._waveform_models import EnvelopePlan, envelope_env, envelope_form


def test_standalone_envelopes_filter_sources_and_materialize_independently() -> None:
    env = envelope_env()
    unseeded = Form(EnvelopePlan, {})
    labels = [
        option.label for option in unseeded.model.options(env).get(("first",), ())
    ]
    assert labels == [
        "Q.shaped",
        "Inline: cosine",
        "Inline: gauss",
        "Inline: drag",
        "Inline: arb",
    ]
    form = envelope_form()
    state = FormState(form.default_input(env))
    ops = [
        LogicalSelection(("first",), "Q.shaped"),
        LogicalSelection(("second",), "Inline: cosine"),
    ]
    apply_ops(state, ops, env)
    result = state.result(env)
    assert not isinstance(result, FormErrors), result
    cfg = form.to_cfg(result, env)
    assert not isinstance(cfg, FormErrors), cfg
    assert cfg.first == GaussWaveformCfg(length=0.48, sigma=0.08)
    assert cfg.second == CosineWaveformCfg(length=0.48)
    state.run_command(("first",), "to_inline", env)
    sigma = read_field(state.input, ("first", "sigma"), env)
    assert not sigma.readonly and sigma.value == 0.08


def test_fields_below_a_standalone_waveform_reference_read_from_the_library() -> None:
    resource = TabFormResource(
        lambda _ctx: Form(EnvelopePlan, {}),
        capture=lambda: TabFormSources(envelope_env()),
        mutation_allowed=lambda: True,
    )
    resource.apply_draft_ops([LogicalSelection(("first",), "Q.shaped")])
    sigma = resource.read_recipe_field(("first", "sigma"))
    assert sigma.value == 0.08 and sigma.readonly and not sigma.input_present
    assert sigma.source == LogicalSource(("first",), "Q.shaped", "waveform", ("sigma",))
    assert "sigma" in [
        field.name
        for field in resource.read_recipe_field(("first",)).description.children
    ]


@pytest.mark.parametrize("copy", [False, True])
def test_standalone_waveform_slot_uses_captured_family(copy: bool) -> None:
    form = Form(
        EnvelopePlan,
        {
            "first": Slot("Q.shaped", copy=copy),
            "second": Slot("Q.shaped"),
        },
    )
    env = envelope_env()
    state = FormState(form.default_input(env))
    result = state.result(env)
    assert not isinstance(result, FormErrors), result
    cfg = form.to_cfg(result, env)
    assert not isinstance(cfg, FormErrors), cfg
    assert cfg.first == cfg.second == GaussWaveformCfg(length=0.48, sigma=0.08)
    first = state.input.data["first"]
    assert isinstance(first, dict)
    assert first["style"] == ("gauss" if copy else "ref")


def test_standalone_arb_materializes_path_from_fixed_asset_capture(
    tmp_path: Path,
) -> None:
    asset = tmp_path / "asset.npz"
    np.savez(
        asset,
        time=np.array([0.0, 0.1, 0.2]),
        idata=np.array([0.0, 0.5, 0.0]),
        qdata=np.zeros(3),
    )
    env = FormEnv(
        library=LibrarySnapshot(
            ModuleLibraryDocument(
                format="zcu.module-library",
                format_version="3.0",
                components={"Q": {"sample": CoreArbWaveformCfg(data="asset")}},
            ),
            assets=ArbWaveformDatabase.info_at(tmp_path),
        )
    )
    form = Form(
        EnvelopePlan,
        {
            "first": Slot("Q.sample"),
            "second": Slot("Q.sample", copy=True),
        },
    )
    state = FormState(form.default_input(env))
    result = state.result(env)
    assert not isinstance(result, FormErrors), result
    cfg = form.to_cfg(result, env)
    assert not isinstance(cfg, FormErrors), cfg
    assert (
        cfg.first == cfg.second == ArbWaveformCfg(data="asset", path=asset.as_posix())
    )
    assert cfg.first.length == 0.2
