"""Library entries edit through a generated Form at one fixed capture."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from zcu_tools.cfg_model import (
    ArbWaveformCfg,
    ConstWaveformCfg,
    CZGateSpec,
    ModuleMetadata,
    MuxReadoutSpec,
    PulseResetSpec,
    PulseSpec,
    Slot,
    Template,
    TemplateDef,
)
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.form import FormErrors
from zcu_tools.gui.session.context_control import ContextControlPort
from zcu_tools.gui.session.events import MlChangedPayload
from zcu_tools.gui.session.library_entry import (
    LibraryEntryInvalid,
    ModuleEntryForm,
    library_entry_kind,
    new_library_entry,
    open_library_entry,
)
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import DocumentSetCapture, SessionEnv
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target

PULSE = "Q1.pi"
WAVEFORM = "Q1.base"


@dataclass
class LibrarySession:
    entry: ResultEntry
    context: ContextService
    control: ContextControlPort
    state: SessionState
    bus: BaseEventBus


@pytest.fixture
def session(tmp_path: Path) -> LibrarySession:
    entry = ResultEntry.create(
        "entry", result_root=tmp_path / "Result", database_root=tmp_path / "Database"
    )
    state = SessionState(SessionEnv(parameters=None, soc=None, soccfg=None))
    bus = BaseEventBus()
    context = ContextService(state, bus, bind_assets=ArbWaveformDatabase.info_at)
    context.install_entry(entry)
    return LibrarySession(entry, context, context, state, bus)


def _select(session: LibrarySession, label: str) -> None:
    session.entry.new_point(label)
    session.control.use_point(label)


def _seed(
    session: LibrarySession, pulse: PulseSpec | None = None
) -> DocumentSetCapture:
    """Select point a with flux 2.0, a const waveform and a pulse using its key."""
    _select(session, "a")
    capture = capture_focus(session.control)
    session.control.set_parameter(
        require_target(capture), "general.ext.flux_value", 2.0
    )
    session.control.set_waveform(
        require_target(capture), WAVEFORM, ConstWaveformCfg(length=1.0)
    )
    session.control.set_module(
        require_target(capture),
        PULSE,
        pulse or PulseSpec(ch=0, nqz=1, freq=100.0, gain=0.2, waveform=WAVEFORM),
    )
    return capture_focus(session.control)


def test_numeric_edit_keeps_the_child_waveform_key(session: LibrarySession) -> None:
    capture = _seed(session)
    entry = open_library_entry(capture, "module", PULSE, arb_names=())
    assert entry.state.input.data["waveform"] == {"style": "ref", "name": WAVEFORM}
    entry.state.write({("gain",): 0.5}, entry.env)
    session.control.apply_library_change(entry.parameters, entry.replace(PULSE, PULSE))
    written = capture_focus(session.control).library.module_spec(PULSE)
    assert isinstance(written, PulseSpec)
    assert written.waveform == WAVEFORM
    assert written.gain == 0.5


@pytest.mark.parametrize(
    "kind,name,path,value",
    [
        ("module", PULSE, ("gain",), 0.5),
        ("waveform", WAVEFORM, ("length",), 3.0),
    ],
)
def test_detached_copy_edits_do_not_change_original_input(
    session: LibrarySession, kind, name, path, value
) -> None:
    entry = open_library_entry(_seed(session), kind, name, arb_names=())
    original = entry.state.input
    copy = entry.detached_copy()
    assert copy.parameters is entry.parameters
    assert copy.env is entry.env
    assert copy.state.input.data == original.data
    assert copy.state.input.model is original.model
    assert copy.state.base.data == original.data
    copy.state.write({path: value}, copy.env)
    assert copy.state.input.data != original.data
    assert entry.state.input.data == original.data
    entry.state.install_input(copy.state.input)
    assert entry.state.input.data == copy.state.input.data


def test_expression_stores_the_number_from_the_open_capture(
    session: LibrarySession,
) -> None:
    capture = _seed(session)
    entry = open_library_entry(capture, "module", PULSE, arb_names=())
    entry.state.write({("gain",): {"expr": "general.ext.flux_value / 10"}}, entry.env)
    session.control.set_parameter(
        require_target(capture), "general.ext.flux_value", 8.0
    )
    session.control.apply_library_change(entry.parameters, entry.replace(PULSE, PULSE))
    session.control.set_parameter(
        require_target(capture), "general.ext.flux_value", 9.0
    )
    written = capture_focus(session.control).library.module_spec(PULSE)
    assert isinstance(written, PulseSpec)
    assert written.gain == pytest.approx(0.2)


def test_root_tag_is_fixed_to_the_entry_family(session: LibrarySession) -> None:
    capture = _seed(session)
    entry = open_library_entry(capture, "module", PULSE, arb_names=())
    tag = entry.state.describe(("type",), entry.env).target
    assert tag is not None and tag.fixed_value == "pulse"
    entry.state.write({("type",): "readout/pulse"}, entry.env)
    with pytest.raises(LibraryEntryInvalid) as error:
        entry.replace(PULSE, PULSE)
    assert ("type",) in error.value.errors.messages
    assert (
        capture_focus(session.control).library.document() == capture.library.document()
    )


def test_root_tag_is_hidden_from_the_entry_form(session: LibrarySession) -> None:
    capture = _seed(session)
    entry = open_library_entry(capture, "module", PULSE, arb_names=("data",))
    tag = entry.state.describe(("type",), entry.env).target
    assert tag is not None and tag.hidden
    assert entry.state.input.data["type"] == "pulse"


def test_invalid_form_rejects_submission_with_field_paths(
    session: LibrarySession,
) -> None:
    capture = _seed(session)
    entry = open_library_entry(capture, "module", PULSE, arb_names=())
    entry.state.write({("gain",): "bad"}, entry.env)
    with pytest.raises(LibraryEntryInvalid, match="gain") as error:
        entry.replace(PULSE, "Q1.renamed")
    assert isinstance(error.value, InvalidInputError)
    assert set(error.value.errors.messages) == {("gain",)}
    assert (
        capture_focus(session.control).library.document() == capture.library.document()
    )
    assert (
        session.entry.library("a").snapshot().document() == capture.library.document()
    )


def test_replace_renames_and_writes_in_one_library_change(
    session: LibrarySession,
) -> None:
    capture = _seed(session)
    entry = open_library_entry(capture, "module", PULSE, arb_names=())
    entry.state.write({("gain",): 0.3}, entry.env)
    version = session.state.version.get("context")
    events: list[MlChangedPayload] = []
    session.bus.subscribe(MlChangedPayload, events.append)
    session.control.apply_library_change(
        entry.parameters, entry.replace(PULSE, "Q1.renamed")
    )
    library = capture_focus(session.control).library
    assert library.module_keys() == ("Q1.renamed",)
    written = library.module_spec("Q1.renamed")
    assert isinstance(written, PulseSpec)
    assert (written.gain, written.waveform) == (0.3, WAVEFORM)
    assert session.state.version.get("context") == version + 1
    assert len(events) == 1


def test_replace_onto_an_existing_name_is_rejected(session: LibrarySession) -> None:
    capture = _seed(session)
    session.control.set_module(
        require_target(capture),
        "Q1.occupied",
        PulseSpec(ch=1, nqz=1, freq=50.0, gain=0.1, waveform=WAVEFORM),
    )
    before = capture_focus(session.control).library.document()
    entry = open_library_entry(capture, "module", PULSE, arb_names=())
    entry.state.write({("gain",): 0.3}, entry.env)
    with pytest.raises(ValueError, match="already exists"):
        session.control.apply_library_change(
            entry.parameters, entry.replace(PULSE, "Q1.occupied")
        )
    assert capture_focus(session.control).library.document() == before


def test_arb_data_options_are_the_names_captured_at_open(
    session: LibrarySession,
) -> None:
    _select(session, "a")
    capture = capture_focus(session.control)
    session.control.set_waveform(
        require_target(capture), "Q1.arb", ArbWaveformCfg(data="first")
    )
    capture = capture_focus(session.control)
    entry = open_library_entry(
        capture, "waveform", "Q1.arb", arb_names=("first", "second")
    )
    data = entry.state.describe(("data",), entry.env).target
    assert data is not None and data.choices == ("first", "second")
    entry.state.write({("data",): "third"}, entry.env)
    with pytest.raises(LibraryEntryInvalid) as error:
        entry.replace("Q1.arb", "Q1.arb")
    assert set(error.value.errors.messages) == {("data",)}
    entry.state.write({("data",): "second"}, entry.env)
    session.control.apply_library_change(
        entry.parameters, entry.replace("Q1.arb", "Q1.arb")
    )
    written = capture_focus(session.control).library.waveform_spec("Q1.arb")
    assert isinstance(written, ArbWaveformCfg) and written.data == "second"


def test_opened_module_saves_edited_gain_with_its_loaded_arb_key(
    session: LibrarySession,
) -> None:
    capture = _seed(
        session,
        PulseSpec(
            ch=0, nqz=1, freq=100.0, gain=0.2, waveform=ArbWaveformCfg(data="opt_v2")
        ),
    )
    entry = open_library_entry(capture, "module", PULSE, arb_names=())
    entry.state.write({("gain",): 0.6}, entry.env)
    session.control.apply_library_change(entry.parameters, entry.replace(PULSE, PULSE))

    saved = capture_focus(session.control).library.entry_value(PULSE, kind="module")
    assert saved["gain"] == 0.6
    assert saved["waveform"] == {"style": "arb", "data": "opt_v2"}


def test_template_arb_data_choices_include_the_loaded_key_and_captured_names(
    session: LibrarySession,
) -> None:
    capture = _seed(session)
    catalog = {"arb": TemplateDef(ArbWaveformCfg, "Arb", {"data": "opt_v2"})}
    entry = new_library_entry(capture, Template("arb"), catalog, arb_names=("first",))

    data = entry.state.describe(("data",), entry.env).target
    assert data is not None and data.choices == ("first", "opt_v2")
    assert entry.spec().model_dump()["data"] == "opt_v2"


def test_inline_arb_data_in_a_pulse_uses_the_captured_names(
    session: LibrarySession,
) -> None:
    capture = _seed(
        session,
        PulseSpec(
            ch=0, nqz=1, freq=100.0, gain=0.2, waveform=ArbWaveformCfg(data="first")
        ),
    )
    entry = open_library_entry(capture, "module", PULSE, arb_names=("first",))
    entry.state.write({("waveform", "data"): "missing"}, entry.env)
    with pytest.raises(LibraryEntryInvalid) as error:
        entry.replace(PULSE, PULSE)
    assert set(error.value.errors.messages) == {("waveform", "data")}


def test_inline_cz_pulse_arb_choices_use_the_captured_names(
    session: LibrarySession,
) -> None:
    capture = _seed(session)
    inline_arb = PulseSpec(
        ch=0, nqz=1, freq=100.0, gain=0.2, waveform=ArbWaveformCfg(data="first")
    )
    gate = CZGateSpec(
        qubit1="Q1",
        qubit2="Q2",
        pulse_qubit1=inline_arb,
        pulse_qubit2=inline_arb.model_copy(update={"ch": 1}),
    )
    name = "Q1.cz"
    session.control.set_module(require_target(capture), name, gate)
    entry = open_library_entry(
        capture_focus(session.control), "module", name, arb_names=("first", "second")
    )
    path = ("pulse_qubit2", "waveform", "data")
    data = entry.state.describe(path, entry.env).target
    assert data is not None and data.choices == ("first", "second")

    entry.state.write({path: "unknown"}, entry.env)
    with pytest.raises(LibraryEntryInvalid) as error:
        entry.replace(name, name)
    assert set(error.value.errors.messages) == {path}


def test_module_edit_keeps_opened_metadata_on_inline_children(
    session: LibrarySession,
) -> None:
    capture = _seed(session)
    path = "Q1.active"
    session.control.set_module(
        require_target(capture),
        path,
        PulseResetSpec(
            metadata={"label": "active"},
            pulse_cfg=PulseSpec(
                ch=0,
                nqz=1,
                freq=100,
                gain=0.2,
                waveform=WAVEFORM,
                metadata={"fidelity": 0.995},
            ),
        ),
    )
    entry = open_library_entry(
        capture_focus(session.control), "module", path, arb_names=()
    )
    entry.state.write({("pulse_cfg", "gain"): 0.5}, entry.env)
    session.control.apply_library_change(entry.parameters, entry.replace(path, path))
    written = session.entry.library("a").snapshot().module_spec(path)
    assert isinstance(written, PulseResetSpec) and isinstance(
        written.pulse_cfg, PulseSpec
    )
    assert written.pulse_cfg.gain == 0.5
    assert written.metadata == {"label": "active"}
    assert written.pulse_cfg.metadata == {"fidelity": 0.995}


def test_metadata_draft_uses_the_same_replace_as_other_module_edits(
    session: LibrarySession,
) -> None:
    capture = _seed(
        session,
        PulseSpec(
            ch=0,
            nqz=1,
            freq=100,
            gain=0.2,
            waveform=WAVEFORM,
            metadata={"fidelity": 0.96, "old": "remove me"},
        ),
    )
    entry = open_library_entry(capture, "module", PULSE, arb_names=())
    assert isinstance(entry, ModuleEntryForm)
    assert entry.metadata() == {"fidelity": 0.96, "old": "remove me"}
    entry.metadata().clear()
    draft = entry.detached_copy()
    draft.replace_metadata({"fidelity": 0.98, "trials": [1000]})
    draft.set_metadata_key("fidelity", 0.99)
    with pytest.raises(ValueError, match="metadata.*invalid"):
        draft.set_metadata_key("invalid", float("inf"))
    assert entry.metadata() == {"fidelity": 0.96, "old": "remove me"}
    assert (
        session.entry.library("a").snapshot().module_spec(PULSE).metadata
        == entry.metadata()
    )
    draft.state.write({("gain",): 0.5}, draft.env)
    session.control.apply_library_change(draft.parameters, draft.replace(PULSE, PULSE))
    written = session.entry.library("a").snapshot().module_spec(PULSE)
    assert isinstance(written, PulseSpec) and written.gain == 0.5
    assert written.metadata == {"fidelity": 0.99, "trials": [1000]}


def test_template_module_metadata_notifies_only_its_own_subscribers(
    session: LibrarySession,
) -> None:
    capture = _seed(session)
    catalog = {"reset": TemplateDef(PulseResetSpec, "Reset", {"pulse_cfg": PULSE})}
    entry = ModuleEntryForm.from_template(
        PulseResetSpec, Template("reset"), catalog, capture, arb_names=()
    )
    other = ModuleEntryForm.from_template(
        PulseResetSpec, Template("reset"), catalog, capture, arb_names=()
    )
    observed: list[ModuleMetadata] = []
    entry.subscribe_metadata(lambda: observed.append(entry.metadata()))

    assert entry.spec().metadata == {}
    entry.replace_metadata({"desc": "Active reset"})
    entry.set_metadata_key("fidelity", 0.99)
    assert other.spec().metadata == {}
    other.set_metadata_key("desc", "Other reset")

    assert observed == [
        {"desc": "Active reset"},
        {"desc": "Active reset", "fidelity": 0.99},
    ]
    assert entry.spec().metadata == {"desc": "Active reset", "fidelity": 0.99}


def test_submission_after_a_point_switch_writes_the_open_target(
    session: LibrarySession,
) -> None:
    first = _seed(session)
    entry = open_library_entry(first, "waveform", WAVEFORM, arb_names=())
    entry.state.write({("length",): 3.0}, entry.env)
    _select(session, "b")
    session.control.apply_library_change(entry.parameters, entry.create("Q1.copy"))
    original = session.control.read_target(require_target(first)).library
    assert original.waveform_spec("Q1.copy").length == 3.0
    assert capture_focus(session.control).library.waveform_keys() == ()


def test_submission_to_a_different_open_entry_writes_nothing(
    session: LibrarySession, tmp_path: Path
) -> None:
    first = _seed(session)
    entry = open_library_entry(first, "waveform", WAVEFORM, arb_names=())
    other = ResultEntry.create(
        "other", result_root=tmp_path / "Result", database_root=tmp_path / "Database"
    )
    session.context.install_entry(other)
    with pytest.raises(FailedPreconditionError) as error:
        session.control.apply_library_change(entry.parameters, entry.create("Q1.copy"))
    assert error.value.reason_code == "entry_not_open"
    assert session.entry.library("a").snapshot().document() == first.library.document()


def test_opening_an_unknown_entry_is_rejected(session: LibrarySession) -> None:
    capture = _seed(session)
    with pytest.raises(InvalidInputError, match="Q1.missing"):
        open_library_entry(capture, "module", "Q1.missing", arb_names=())


def test_library_family_accepts_subclasses_of_persistent_specs() -> None:
    class CustomPulse(PulseSpec):
        pass

    class CustomWaveform(ConstWaveformCfg):
        pass

    assert library_entry_kind(CustomPulse) == "module"
    assert library_entry_kind(CustomWaveform) == "waveform"


def test_new_mux_kind_requires_tones_and_saves_labels(session: LibrarySession) -> None:
    try:
        kind = library_entry_kind(MuxReadoutSpec)
    except TypeError as exc:
        pytest.fail(f"MuxReadoutSpec must be a creatable module library kind: {exc}")
    assert kind == "module"
    _select(session, "mux")
    capture = capture_focus(session.control)
    catalog = {
        "synthetic_mux": TemplateDef(
            MuxReadoutSpec,
            "Synthetic mux",
            {
                "gen_ch": 9,
                "nqz": 2,
                "mixer_freq": 6000.0,
                "length": 2.0,
                "ro_length": 1.5,
            },
        )
    }
    entry = new_library_entry(capture, Template("synthetic_mux"), catalog, arb_names=())
    assert isinstance(entry, ModuleEntryForm)
    assert entry.metadata() == {}
    assert isinstance(entry.result(), FormErrors)
    with pytest.raises(LibraryEntryInvalid):
        entry.create("MG.rf")
    entry.state.write(
        {
            ("tones",): [
                {"freq": 6020.0, "gain": 0.1, "ro_ch": 7, "label": "R upper"},
                {"freq": 5980.0, "gain": 0.2, "ro_ch": 4},
            ]
        },
        entry.env,
    )
    session.control.apply_library_change(entry.parameters, entry.create("MG.rf"))
    reopened = open_library_entry(
        capture_focus(session.control),
        "module",
        "MG.rf",
        arb_names=(),
    )
    spec = reopened.spec()
    assert isinstance(spec, MuxReadoutSpec)
    assert [(tone.freq, tone.label) for tone in spec.tones] == [
        (6020.0, "R upper"),
        (5980.0, ""),
    ]


def test_render_names_each_missing_field_instead_of_using_the_spec_default(
    session: LibrarySession,
) -> None:
    capture = _seed(session)
    # trig_offset defaults to 0.0 in the spec; the template leaves it unset on purpose.
    values = {"nqz": 1, "trig_offset": None}
    catalog = {"mux": TemplateDef(MuxReadoutSpec, "Mux", values)}

    entry = new_library_entry(capture, Template("mux"), catalog, arb_names=())
    rendered = entry.render()

    assert (rendered.content["type"], rendered.content["nqz"]) == ("readout/mux", 1)
    missing = {str(path[0]) for path, _ in rendered.errors.items()}
    assert {"tones", "length", "trig_offset"} <= missing
    assert missing.isdisjoint(rendered.content)


def test_render_keeps_a_slot_as_its_library_key(session: LibrarySession) -> None:
    capture = _seed(session)
    catalog = {
        "reset": TemplateDef(PulseResetSpec, "Reset", {"pulse_cfg": Slot(PULSE)})
    }

    entry = new_library_entry(capture, Template("reset"), catalog, arb_names=())
    rendered = entry.render()

    assert rendered.content["pulse_cfg"] == PULSE
    assert not rendered.errors
