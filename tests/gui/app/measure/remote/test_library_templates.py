"""Listing and rendering library templates over RPC, without writing anything."""

from pathlib import Path

import pytest
from ruamel.yaml import YAML
from zcu_tools.cfg_model import (
    BathResetSpec,
    ConstWaveformCfg,
    Expr,
    PulseReadoutSpec,
    PulseSpec,
    Slot,
    TemplateDef,
)

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target

from ._point_application import PointApplication


@pytest.fixture
def application_templates() -> dict[str, TemplateDef]:
    pulse = {
        "ch": 2,
        "nqz": 1,
        "freq": Expr("{qubit}.rate + 1"),
        "gain": 0.2,
        "waveform.style": "const",
    }
    return {
        "pulse": TemplateDef(
            PulseSpec, "Pi pulse", pulse | {"waveform.length": 0.5}, "{qubit}.pi"
        ),
        "envelope": TemplateDef(ConstWaveformCfg, "Envelope", {"length": 0.5}),
        "partial": TemplateDef(
            PulseSpec, "Partial", pulse | {"waveform.length": Expr("Q1.missing")}
        ),
        "mismatch": TemplateDef(
            BathResetSpec, "Bath reset", {"pi2_cfg": Slot("{qubit}.readout")}
        ),
    }


@pytest.fixture
def bound(application: PointApplication) -> PointApplication:
    """Select point "base", where the alias qubit names Q1 with rate 10."""
    application.open_entry()
    context = application.controller.context_control
    context.add_component("Q1", "fake/drive/a", {"rate": 10.0}, point=None)
    application.result("point.new", {"label": "base"})
    context.apply_aliases({"qubit": "Q1"}, point="base")
    return application


def test_templates_are_listed_in_order_before_any_entry_is_open(
    application: PointApplication,
) -> None:
    assert application.result("context.ml_list_roles", {}) == {
        "roles": [
            {
                "role_id": role_id,
                "label": label,
                "item_kind": kind,
                "default_name": name,
            }
            for role_id, label, kind, name in (
                ("pulse", "Pi pulse", "module", "{qubit}.pi"),
                ("envelope", "Envelope", "waveform", ""),
                ("partial", "Partial", "module", ""),
                ("mismatch", "Bath reset", "module", ""),
            )
        ]
    }


def test_rendered_template_is_library_content_and_writes_nothing(
    bound: PointApplication, tmp_path: Path
) -> None:
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    folders = {path for path in tmp_path.rglob("*") if path.is_dir()}
    bound.result("control.release", {})

    pulse = bound.result("context.ml_render_role", {"role_id": "pulse"})
    envelope = bound.result("context.ml_render_role", {"role_id": "envelope"})

    content = pulse.pop("content")
    assert pulse == {"kind": "module", "default_name": "Q1.pi", "errors": []}
    assert isinstance(content, dict)
    assert (content["type"], content["freq"]) == ("pulse", 11.0)
    assert content["waveform"] == {"style": "const", "length": 0.5}
    assert envelope == {
        "kind": "waveform",
        "default_name": "",
        "content": {"style": "const", "length": 0.5},
        "errors": [],
    }
    assert bound.result("state.readiness", {})["point"] == "base"
    assert {path for path in tmp_path.rglob("*") if path.is_dir()} == folders
    assert {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    } == files


def test_rendered_content_can_be_saved_to_the_library_file_as_it_is(
    bound: PointApplication, tmp_path: Path
) -> None:
    content = bound.result("context.ml_render_role", {"role_id": "pulse"})["content"]
    context = bound.controller.context_control
    [file] = [f for f in context.get_file_revisions() if f.document == "library"]
    yaml = YAML(typ="safe")
    document = yaml.load(file.path)
    document["components"] = {"Q1": {"pi": content}}
    yaml.dump(document, file.path)

    bound.result(
        "context.reload", {"path": str(file.path), "expected_revision": file.revision}
    )

    module = capture_focus(context).library.module_spec("Q1.pi")
    assert isinstance(module, PulseSpec)
    assert (module.ch, module.freq, module.gain) == (2, 11.0, 0.2)


def test_incomplete_template_returns_what_it_has_and_names_the_missing_field(
    bound: PointApplication,
) -> None:
    rendered = bound.result("context.ml_render_role", {"role_id": "partial"})

    content = rendered["content"]
    assert isinstance(content, dict)
    assert (content["freq"], content["waveform"]) == (11.0, {"style": "const"})
    errors = rendered["errors"]
    assert isinstance(errors, list)
    [error] = errors
    assert error["path"] == ["waveform", "length"]
    assert error["message"]


def test_template_that_cannot_be_rendered_says_what_is_missing(
    bound: PointApplication,
) -> None:
    unknown = bound.refusal("context.ml_render_role", {"role_id": "no_such_role"})
    assert unknown["code"] == "invalid_params"
    assert "no_such_role" in str(unknown["message"])

    context = bound.controller.context_control
    context.set_module(
        require_target(capture_focus(context)),
        "Q1.readout",
        PulseReadoutSpec(
            gen_ch=2,
            nqz=1,
            freq=234.0,
            gain=0.2,
            ro_ch=0,
            ro_length=0.5,
            waveform=ConstWaveformCfg(length=0.5),
        ),
    )
    mismatch = bound.refusal("context.ml_render_role", {"role_id": "mismatch"})
    assert mismatch["code"] == "invalid_params"
    assert "Q1.readout" in str(mismatch["message"])

    context.apply_aliases({}, point="base")
    unbound = bound.refusal("context.ml_render_role", {"role_id": "pulse"})
    assert unbound["code"] == "invalid_params"
    assert "$qubit" in str(unbound["message"])
