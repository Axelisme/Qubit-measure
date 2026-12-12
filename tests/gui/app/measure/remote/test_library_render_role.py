"""Render persistent library templates through real GUI RPC dispatch."""

import pytest
from ruamel.yaml import YAML
from zcu_tools.cfg_model import (
    BathResetSpec,
    ConstWaveformCfg,
    Expr,
    MuxReadoutSpec,
    PulseReadoutSpec,
    PulseResetSpec,
    PulseSpec,
    Slot,
    TemplateDef,
)
from zcu_tools.gui.remote.errors import ErrorCode
from zcu_tools.gui.session.ui.new_entry_dialog import NewEntryDialog
from zcu_tools.resources.document_names import ARB_WAVEFORMS_DIRNAME
from zcu_tools.resources.entry.alias_table import AliasRow

from tests.gui._context_reads import capture_focus
from tests.gui._dialog_fakes import RecordingDialogPresenter
from tests.gui._user_input import ComponentDriver
from tests.gui.app.measure._record_support import require_target

from ._point_application import PointApplication


@pytest.fixture
def application_templates() -> dict[str, TemplateDef]:
    return {
        "synthetic.pi_pulse": TemplateDef(
            PulseSpec,
            "Pi pulse",
            {
                "ch": 2,
                "nqz": 1,
                "freq": Expr("{qubit}.rate + 1"),
                "gain": 0.2,
                "waveform.style": "const",
                "waveform.length": 0.5,
            },
            "pi_amp",
        ),
        "synthetic.reset": TemplateDef(
            PulseResetSpec, "Reset", {"pulse_cfg": Slot("Q1.pulses.seed")}, "seed"
        ),
        "synthetic.bath_reset": TemplateDef(
            BathResetSpec, "Bath reset", {"pi2_cfg": Slot("{qubit}.readout.seed")}
        ),
        "synthetic.const": TemplateDef(ConstWaveformCfg, "Envelope", {"length": 0.5}),
        "synthetic.mux:blank": TemplateDef(
            MuxReadoutSpec,
            "Blank mux",
            {"nqz": 1, "trig_offset": None},
        ),
        "synthetic.pulse:partial": TemplateDef(
            PulseSpec,
            "Incomplete pulse",
            {
                "ch": 2,
                "nqz": 1,
                "freq": Expr("Q1.rate + 1"),
                "gain": 0.2,
                "waveform.style": "const",
                "waveform.length": Expr("Q1.missing"),
            },
        ),
    }


@pytest.fixture
def working_point(application: PointApplication) -> PointApplication:
    application.open_entry()
    control = application.controller.context_control
    control.add_component("Q1", "fake/drive/a", {"rate": 234.0}, point=None)
    application.result("point.new", {"label": "base"})
    return application


def test_observer_renders_complete_role_and_file_reload_matches_gui_new(
    working_point: PointApplication,
    application_templates: dict[str, TemplateDef],
) -> None:
    app = working_point
    control = app.controller.context_control
    control.apply_alias_rows((AliasRow("qubit", "Q1"),), point="base")
    control.set_parameter(require_target(capture_focus(control)), "Q1.rate", 123.0)
    tab = app.controller.tab_control.new_tab("pointed")
    query = {"tab_id": tab, "paths": ["$qubit.rate"], "module_refs": []}
    assert app.result("tab.parameter_read", query)["values"] == {"$qubit.rate": 123.0}
    control.set_parameter(require_target(capture_focus(control)), "Q1.rate", 234.0)
    file = next(
        item for item in control.get_file_revisions() if item.document == "library"
    )
    before = file.path.read_bytes()
    app.result("control.release", {})

    rendered = app.result("context.ml_render_role", {"role_id": "synthetic.pi_pulse"})

    assert rendered["kind"] == "module"
    assert rendered["partition"] == "pulses"
    assert rendered["default_name"] == "pi_amp"
    assert rendered["errors"] == []
    content = rendered["content"]
    assert isinstance(content, dict)
    assert content["type"] == "pulse"
    assert content["freq"] == 235.0
    assert content["waveform"] == {"style": "const", "length": 0.5}
    assert file.path.read_bytes() == before
    assert app.result("context.active", {}) == {"label": "base"}
    assert app.result("tab.parameter_read", query)["values"] == {"$qubit.rate": 123.0}
    assert capture_focus(control).library.module_keys() == ()

    app.result("control.acquire", {})
    yaml = YAML(typ="safe")
    document = yaml.load(before)
    document.setdefault("components", {})["Q1"] = {
        "pulses": {rendered["default_name"]: content}
    }
    yaml.dump(document, file.path)
    app.result(
        "context.reload", {"path": str(file.path), "expected_revision": file.revision}
    )
    library = capture_focus(control).library
    loaded = library.module_spec("Q1.pulses.pi_amp")

    presenter = RecordingDialogPresenter()
    dialog = NewEntryDialog(
        control,
        application_templates,
        arb_waveforms=app.controller.arb_waveforms,
        dialog_presenter=presenter,
        point="base",
    )
    try:
        dialog.open()
        driver = ComponentDriver(dialog)
        driver.enter_text(
            value="Q1.pulses.gui_pi", object_name="inspect.new_entry.name", commit=False
        )
        driver.click(text="Create")
        assert dialog.created == ("module", "Q1.pulses.gui_pi")
    finally:
        dialog.close()
        dialog.deleteLater()
    presenter.assert_no_unexpected_messages()
    assert capture_focus(control).library.module_spec("Q1.pulses.gui_pi") == loaded


def test_observer_render_does_not_create_a_missing_arb_asset_directory(
    working_point: PointApplication,
) -> None:
    info = working_point.controller.context_control.get_entry_info()
    assert info is not None
    asset_dir = info.database_path / ARB_WAVEFORMS_DIRNAME
    assert not asset_dir.exists()
    working_point.result("control.release", {})

    rendered = working_point.result(
        "context.ml_render_role", {"role_id": "synthetic.const"}
    )

    assert rendered["errors"] == []
    assert not asset_dir.exists()


def test_blank_role_omits_missing_fields_even_when_spec_has_a_default(
    working_point: PointApplication,
) -> None:
    rendered = working_point.result(
        "context.ml_render_role", {"role_id": "synthetic.mux:blank"}
    )

    assert rendered["partition"] == "readout"
    assert rendered["default_name"] == ""
    content = rendered["content"]
    assert isinstance(content, dict)
    assert content["type"] == "readout/mux"
    assert content["nqz"] == 1
    errors = rendered["errors"]
    assert isinstance(errors, list)
    assert {tuple(item["path"]) for item in errors} == {
        ("gen_ch",),
        ("mixer_freq",),
        ("tones",),
        ("length",),
        ("ro_length",),
        ("trig_offset",),
    }
    for item in errors:
        assert item["message"]
        assert item["path"][0] not in content


def test_incomplete_inline_role_keeps_available_values_in_yaml_shape(
    working_point: PointApplication,
) -> None:
    rendered = working_point.result(
        "context.ml_render_role", {"role_id": "synthetic.pulse:partial"}
    )

    content = rendered["content"]
    assert isinstance(content, dict)
    assert content["type"] == "pulse"
    assert content["freq"] == 235.0
    assert content["waveform"] == {"style": "const"}
    errors = rendered["errors"]
    assert isinstance(errors, list)
    assert [item["path"] for item in errors] == [["waveform", "length"]]
    assert errors[0]["message"]


def test_render_preserves_slot_as_a_library_key(
    working_point: PointApplication,
) -> None:
    control = working_point.controller.context_control
    control.set_module(
        require_target(capture_focus(control)),
        "Q1.pulses.seed",
        PulseSpec(
            ch=2, nqz=1, freq=234.0, gain=0.2, waveform=ConstWaveformCfg(length=0.5)
        ),
    )
    rendered = working_point.result(
        "context.ml_render_role", {"role_id": "synthetic.reset"}
    )

    assert rendered["kind"] == "module"
    assert rendered["partition"] == "reset"
    content = rendered["content"]
    assert isinstance(content, dict)
    assert content["type"] == "reset/pulse"
    assert content["pulse_cfg"] == "Q1.pulses.seed"
    assert rendered["errors"] == []


def test_render_reports_incompatible_slot_family_as_invalid_params(
    working_point: PointApplication,
) -> None:
    control = working_point.controller.context_control
    control.apply_alias_rows((AliasRow("qubit", "Q1"),), point="base")
    control.set_module(
        require_target(capture_focus(control)),
        "Q1.readout.seed",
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

    reply = working_point.rpc(
        "context.ml_render_role", {"role_id": "synthetic.bath_reset"}
    )

    assert reply["ok"] is False, reply
    error = reply["error"]
    assert isinstance(error, dict)
    assert error["code"] == ErrorCode.INVALID_PARAMS
    # Diagnostics name the slot after the placeholder resolves against the capture.
    assert "Q1.readout.seed" in error["message"]


def test_render_reports_waveform_partition(working_point: PointApplication) -> None:
    assert working_point.result(
        "context.ml_render_role", {"role_id": "synthetic.const"}
    ) == {
        "kind": "waveform",
        "partition": "waveforms",
        "default_name": "",
        "content": {"style": "const", "length": 0.5},
        "errors": [],
    }


@pytest.mark.parametrize(
    ("role_id", "message_fragment"),
    [("synthetic.pi_pulse", "$qubit"), ("synthetic.unknown", "synthetic.unknown")],
)
def test_render_rejects_unknown_role_and_names_missing_alias(
    working_point: PointApplication, role_id: str, message_fragment: str
) -> None:
    reply = working_point.rpc("context.ml_render_role", {"role_id": role_id})

    assert reply["ok"] is False, reply
    error = reply["error"]
    assert isinstance(error, dict)
    assert error["code"] == ErrorCode.INVALID_PARAMS
    assert message_fragment in error["message"]
