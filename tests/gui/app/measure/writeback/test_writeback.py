"""Persistent writeback drafts edit module proposals as Forms at a fixed capture."""

from __future__ import annotations

from pathlib import Path

import pytest
from zcu_tools.cfg_model import (
    ArbWaveformCfg,
    Centroid3Classifier,
    CircleClassifier,
    ConstWaveformCfg,
    CZGateSpec,
    PulseReadoutSpec,
    PulseSpec,
)
from zcu_tools.gui.app.measure import writeback
from zcu_tools.gui.app.measure.writeback import (
    ModuleWriteback,
    ParameterWriteback,
    RecordWriteback,
    WritebackEdit,
    WritebackSelection,
    WritebackService,
    WritebackWritten,
)
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.aliases import AliasRow
from zcu_tools.gui.session.library_entry import LibraryEntryInvalid, ModuleEntryForm
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.program.v2.modules import ModuleCfgFactory
from zcu_tools.resources.entry import ResultEntry, document_meta
from zcu_tools.resources.entry.ledger_models import JsonObject
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry

PULSE = "Q1.pulses.tuned"
WAVEFORM = "Q1.waveforms.flat"


def pulse_proposal(gain: float = 0.2) -> PulseSpec:
    """Return a pulse proposal whose waveform is the library key WAVEFORM."""
    return PulseSpec(ch=0, nqz=1, freq=5000.0, gain=gain, waveform=WAVEFORM)


@pytest.fixture
def session(tmp_path: Path):
    before = registry_state()
    try:
        register_fakes()
        installed = registry_state()
        entry = ResultEntry.create(
            "entry",
            result_root=tmp_path / "Result",
            database_root=tmp_path / "Database",
        )
        point = entry.new_point("a")
        with point.edit() as draft:
            draft.add_component("Q1", kind="fake/drive/a")
            draft.set("general.ext.flux_value", 2.0)
        with entry.library("a").edit() as draft:
            draft.set_waveform(WAVEFORM, ConstWaveformCfg(length=0.1))
        bus = BaseEventBus()
        context = ContextService(
            SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
            bus,
            bind_assets=ArbWaveformDatabase.info_at,
        )
        context.install_entry(entry)
        control = context
        control.use_point("a")
        service = WritebackService(control, arb_names=lambda: ())
        yield entry, control, service
        assert registry_state() == installed
    finally:
        restore_registry(before)


@pytest.fixture
def readout_source(session):
    _entry, control, _service = session
    captured = capture_focus(control)
    target = require_target(captured)
    control.set_module(
        target,
        "Q1.readout.main",
        PulseReadoutSpec(
            gen_ch=0,
            nqz=1,
            freq=100.0,
            gain=0.1,
            ro_ch=0,
            ro_length=1.0,
            waveform=WAVEFORM,
        ),
    )
    captured = capture_focus(control)
    tested = ModuleCfgFactory.from_core(
        captured.library.get_module("Q1.readout.main"), context=None
    )
    return captured, tested


@pytest.mark.parametrize("three_state", [False, True])
def test_calibration_proposal_preserves_library_children_and_ignores_replaced_field(
    session, readout_source, three_state
):
    _entry, control, service = session
    captured, tested = readout_source
    calibration = (
        Centroid3Classifier(
            g_center=0j,
            e_center=1 + 0j,
            f_center=1j,
            confusion_matrix=[[1.0, 0.0, 0.0], [0.0, 0.9, 0.1], [0.1, 0.0, 0.9]],
        )
        if three_state
        else CircleClassifier(g_center=0j, e_center=1 + 0j)
    )
    item = writeback.calibrated_module_writeback(
        captured,
        tested,
        target="Q1.readout.main",
        description="Centers",
        field_updates={"classifier": calibration},
    )
    draft = service.create_draft(
        [item], parameters=captured, experiment_name="synthetic"
    )
    draft.apply()
    actual = capture_focus(control).library.module_spec("Q1.readout.main")
    assert isinstance(actual, PulseReadoutSpec)
    assert actual.waveform == WAVEFORM
    assert actual.classifier == calibration
    assert tested.classifier is None
    assert (
        captured.library.module_spec("Q1.readout.main").to_dict().get("classifier")
        is None
    )


def test_calibration_proposal_accepts_inline_readout_without_captured_metadata(
    session, readout_source
):
    _entry, control, _service = session
    captured, tested = readout_source
    target = "Q1.readout.main"
    recorded = captured.library.module_spec(target).with_updates(
        metadata={"note": "measured before retuning"}
    )
    control.set_module(require_target(captured), target, recorded)
    item = writeback.calibrated_module_writeback(
        capture_focus(control),
        tested,
        target=target,
        description="Centers from an inline readout",
        field_updates={"classifier": CircleClassifier(g_center=0j, e_center=1 + 0j)},
    )
    assert item.proposal.metadata == {"note": "measured before retuning"}


@pytest.mark.parametrize("had_metadata", [False, True])
def test_calibration_proposal_sets_metadata_keys_without_replacing_other_keys(
    session, readout_source, had_metadata
):
    _entry, control, _service = session
    captured, tested = readout_source
    target = "Q1.readout.main"
    original_metadata = {"fidelity": 0.7, "note": "untouched"} if had_metadata else {}
    if had_metadata:
        recorded = captured.library.module_spec(target).with_updates(
            metadata=original_metadata
        )
        control.set_module(require_target(captured), target, recorded)
        captured = capture_focus(control)
    item = writeback.calibrated_module_writeback(
        captured,
        tested,
        target=target,
        description="Assignment fidelity",
        field_updates={
            "metadata.fidelity": 0.96,
            "metadata.fit.ci95": [0.94, 0.98],
        },
    )
    expected = {"fidelity": 0.96, "fit.ci95": [0.94, 0.98]}
    assert item.proposal.metadata == (
        expected | {"note": "untouched"} if had_metadata else expected
    )
    assert captured.library.module_spec(target).metadata == original_metadata


def test_calibration_proposal_rejects_non_json_metadata_at_the_updated_key(
    readout_source,
):
    captured, tested = readout_source
    with pytest.raises(ValueError, match=r"metadata\['bad_fit'\].*JSON value"):
        writeback.calibrated_module_writeback(
            captured,
            tested,
            target="Q1.readout.main",
            description="Invalid metadata",
            field_updates={
                "metadata.bad_fit": CircleClassifier(g_center=0j, e_center=1 + 0j)
            },
        )


def test_calibration_proposal_rejects_changed_tested_fields(readout_source):
    captured, tested = readout_source
    tested.gain = 0.2
    tested.waveform.length = 2.0
    with pytest.raises(ValueError, match=r"gain.*waveform.length"):
        writeback.calibrated_module_writeback(
            captured,
            tested,
            target="Q1.readout.main",
            description="Centers",
            field_updates={
                "classifier": CircleClassifier(g_center=0j, e_center=1 + 0j)
            },
        )


@pytest.mark.parametrize("mode", ["batch", "primary-post", "post-primary"])
def test_complete_classifier_replacements_follow_apply_order(
    session, readout_source, mode
):
    _entry, control, service = session
    captured, tested = readout_source
    primary = CircleClassifier(g_center=0j, e_center=1 + 0j)
    post = primary.with_updates(
        radius=0.5,
        confusion_matrix=[
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.1, 0.1, 0.8],
        ],
    )
    drafts = [
        service.create_draft(
            [
                writeback.calibrated_module_writeback(
                    captured,
                    tested,
                    target="Q1.readout.main",
                    description="Calibration",
                    field_updates={"classifier": calibration},
                ),
            ],
            parameters=captured,
            experiment_name="synthetic",
        )
        for calibration in (primary, post)
    ]
    if mode == "batch":
        service.accept_drafts(
            tuple(WritebackSelection(draft, ("ml-1",)) for draft in drafts)
        )
    else:
        for index in (0, 1) if mode == "primary-post" else (1, 0):
            drafts[index].apply()
    actual = capture_focus(control).library.module_spec("Q1.readout.main")
    assert isinstance(actual, PulseReadoutSpec)
    assert actual.classifier == (primary if mode == "post-primary" else post)
    assert actual.waveform == WAVEFORM


def test_indexed_proposal_changes_only_selected_element_and_checks_its_siblings(
    session,
):
    from zcu_tools.cfg_model import MuxReadoutSpec

    from tests.program.v2._mux_support import native_mux

    _entry, control, _service = session
    tested = native_mux((4, 1))
    original = CircleClassifier(g_center=2 + 0j, e_center=3 + 0j, radius=0.5)
    tested.tones[1].classifier = original
    capture = capture_focus(control)
    control.set_module(
        require_target(capture),
        "Q1.readout.mux",
        MuxReadoutSpec.model_validate(tested.to_dict()),
    )
    capture = capture_focus(control)
    updated = CircleClassifier(g_center=0j, e_center=1 + 0j, radius=0.5)
    item = writeback.calibrated_module_writeback(
        capture,
        tested,
        target="Q1.readout.mux",
        description="Tone calibration",
        field_updates={"tones.0.classifier": updated},
    )
    assert isinstance(item.proposal, MuxReadoutSpec)
    assert [tone.classifier for tone in item.proposal.tones] == [updated, original]
    tested.tones[0].freq += 1.0
    with pytest.raises(ValueError, match=r"tones.0.freq"):
        writeback.calibrated_module_writeback(
            capture,
            tested,
            target="Q1.readout.mux",
            description="Tone calibration",
            field_updates={"tones.0.classifier": updated},
        )


@pytest.mark.parametrize("kind", ["parameter", "module", "record"])
def test_proposal_initial_selection_and_note_survive_manual_review(session, kind):
    _entry, control, service = session
    control.apply_alias_rows(
        (AliasRow("flux_dev", "bias"),), point=control.current_point_label()
    )
    proposals = {
        "parameter": ParameterWriteback("general.ext.value", "fit", 5.0),
        "module": ModuleWriteback(PULSE, "fit", pulse_proposal()),
        "record": RecordWriteback(
            "Q1",
            "fit",
            {"freq": 5.0},
        ),
    }
    original = proposals[kind]
    original.selected = False
    original.note = "Fit needs manual review"
    draft = service.create_draft(
        [original],
        parameters=capture_focus(control),
        experiment_name="test/review",
        run_id="review-run",
        device_snapshot={"bias": {"value": 0.1, "value_unit": "V"}},
    )
    (item,) = draft.preview()
    assert not item.selected
    assert item.note == "Fit needs manual review"
    assert draft.apply()["applied_ids"] == []
    draft.edit(item.session_id, selected=True)
    assert item.selected
    assert not original.selected
    assert draft.apply()["applied_ids"] == [item.session_id]
    assert item.note == "Fit needs manual review"
    assert draft.get_all_applied() == {item.session_id: True}
    draft.edit(item.session_id, selected=False)
    assert not item.selected and item.note == "Fit needs manual review"
    assert not original.selected and original.note == "Fit needs manual review"


def test_drafts_keep_ordered_entries_forms_and_applied_state_independent(session):
    _entry, control, service = session
    record_proposal = RecordWriteback("Q1", "record", {"fit": [3, 4]})
    proposals = [
        ModuleWriteback(PULSE, "pulse", pulse_proposal()),
        ParameterWriteback("general.ext.value", "fit", [1, 2]),
        record_proposal,
    ]
    captured = capture_focus(control)
    evidence: dict[str, JsonObject] = {"bias": {"value": 0.1}}
    first, second = (
        service.create_draft(
            proposals,
            parameters=captured,
            experiment_name="synthetic/independent",
            run_id="fixed-run",
            device_snapshot=evidence,
        )
        for _ in range(2)
    )
    assert [item.session_id for item in first.preview()] == [
        "ml-1",
        "param-1",
        "record-1",
    ]
    first.edit("ml-1", edits={("gain",): 0.5})
    first.edit("param-1", proposed_value=[9], selected=False)
    record_proposal.record["fit"] = [99]
    evidence["bias"] = {"value": 0.9}
    assert second.preview_values()["ml-1"].proposed["gain"] == 0.2
    assert second.preview_values()["param-1"].proposed == [1, 2]
    assert second.preview_values()["record-1"].proposed == {"fit": [3, 4]}
    assert second.preview()[1].selected
    assert first.parameters is captured and second.parameters is captured
    assert first.device_snapshot == second.device_snapshot == {"bias": {"value": 0.1}}
    assert first.run_id == second.run_id == "fixed-run"
    assert first.experiment_name == second.experiment_name == "synthetic/independent"
    assert second.get_summaries("param-1")[1] == "list[2]"
    assert first.apply(item_ids=("ml-1",))["applied_ids"] == ["ml-1"]
    first_written = capture_focus(control).library.module_spec(PULSE)
    assert isinstance(first_written, PulseSpec)
    assert first_written.gain == 0.5
    assert first.get_all_applied()["ml-1"]
    assert second.get_all_applied() == {
        "ml-1": False,
        "param-1": False,
        "record-1": False,
    }
    first.teardown()
    assert second.apply(item_ids=("ml-1",))["applied_ids"] == ["ml-1"]
    second_written = capture_focus(control).library.module_spec(PULSE)
    assert isinstance(second_written, PulseSpec)
    assert second_written.gain == 0.2


@pytest.mark.parametrize("bad_ids", [("missing",), ("param-1", "param-1")])
def test_repeated_draft_precedes_bad_ids_without_any_write(session, bad_ids):
    entry, control, service = session
    draft = service.create_draft(
        [ParameterWriteback("general.ext.value", "fit", 5.0)],
        parameters=capture_focus(control),
        experiment_name="synthetic",
    )
    before = entry.ledger.events()
    with pytest.raises(InvalidInputError, match="Repeated captured writeback draft"):
        service.accept_drafts(
            (
                WritebackSelection(draft, ("param-1",)),
                WritebackSelection(draft, bad_ids),
            )
        )
    assert entry.ledger.events() == before
    assert not capture_focus(control).lookup("general.ext.value").present
    assert draft.get_all_applied() == {"param-1": False}


@pytest.mark.parametrize("foreign", [False, True])
def test_acceptance_rejects_closed_or_foreign_draft_before_writing(session, foreign):
    entry, control, service = session
    factory = WritebackService(control, arb_names=lambda: ()) if foreign else service
    draft = factory.create_draft(
        [ParameterWriteback("general.ext.value", "fit", 5.0)],
        parameters=capture_focus(control),
        experiment_name="synthetic",
    )
    draft.teardown()
    before = entry.ledger.events()
    expected = InvalidInputError if foreign else FailedPreconditionError
    message = "unknown writeback draft" if foreign else "torn down"
    with pytest.raises(expected, match=message):
        service.accept_drafts((WritebackSelection(draft, ("param-1",)),))
    assert entry.ledger.events() == before
    assert not capture_focus(control).lookup("general.ext.value").present


def test_record_append_preserves_adapter_json_without_coordinate_policy(session):
    entry, control, service = session
    record: JsonObject = {
        "devices": {"rf": {"freq_Hz": 5e9}},
        "fit": [1, {"text": "raw"}],
    }
    original = RecordWriteback("Q1", "Record", record)
    draft = service.create_draft(
        [original],
        parameters=capture_focus(control),
        experiment_name="synthetic/record",
        run_id="record-run",
    )
    (item,) = draft.preview()
    assert isinstance(item, RecordWriteback)
    assert item.record == record
    draft.apply()
    rows = entry.records("Q1").read().to_dict(orient="records")
    assert len(rows) == 1
    assert rows[0] == record | {
        "component": "Q1",
        "run_id": "record-run",
        "point": "a",
        "at": rows[0]["at"],
        "source": entry.ledger.events()[-1].id,
    }
    assert original.record == record


def test_default_proposal_selection_and_optional_note(session):
    _entry, control, service = session
    original = ParameterWriteback("general.ext.value", "legacy", 5.0)
    draft = service.create_draft(
        [original],
        parameters=capture_focus(control),
        experiment_name="test/review",
    )
    (item,) = draft.preview()
    assert item.selected
    assert getattr(item, "note", "missing") is None
    explicit = ParameterWriteback(
        "general.ext.other", "review", 6.0, selected=False, note="Check fit"
    )
    review = service.create_draft(
        [explicit],
        parameters=capture_focus(control),
        experiment_name="test/review",
    )
    (row,) = review.preview()
    assert not row.selected and row.note == "Check fit"
    review.edit(
        row.session_id,
        proposed_value=7.0,
        target_name="general.ext.edited",
        selected=True,
    )
    assert row.note == "Check fit"
    assert review.apply()["applied_ids"] == ["param-1"]
    assert capture_focus(control).value("general.ext.edited") == 7.0
    assert row.note == "Check fit"
    fresh = service.create_draft(
        [explicit],
        parameters=capture_focus(control),
        experiment_name="test/review",
    )
    assert not fresh.preview()[0].selected


def cz_proposal() -> CZGateSpec:
    first = pulse_proposal()
    second = pulse_proposal(0.3)
    second.ch = 1
    return CZGateSpec(
        qubit1="Q1",
        qubit2="Q2",
        pulse_qubit1=first,
        pulse_qubit2=second,
        correction_qubit1_deg=-4.0,
    )


@pytest.mark.parametrize("destination", ["$coupler.gates.cz", "Q1.gates.cz"])
def test_cz_module_writeback_accepts_and_persists_a_gate(
    session, destination: str
) -> None:
    _entry, control, service = session
    captured = capture_focus(control).bind_aliases((AliasRow("coupler", "Q1"),), {})
    gate = cz_proposal()
    draft = service.create_draft(
        [ModuleWriteback(destination, "CZ gate", gate)],
        parameters=captured,
        experiment_name="synthetic",
    )
    assert draft.apply()["applied_ids"] == ["ml-1"]
    assert capture_focus(control).library.module_spec("Q1.gates.cz") == gate


def test_cz_module_writeback_rejects_a_gate_with_a_pulse_key(session) -> None:
    _entry, control, service = session
    control.set_module(require_target(capture_focus(control)), PULSE, pulse_proposal())
    capture = capture_focus(control)
    gate = cz_proposal().model_copy(update={"pulse_qubit2": PULSE})
    destination = "Q1.gates.cz"

    with (
        pytest.warns(
            UserWarning,
            match=r"Pydantic serializer warnings:[\s\S]*field_name='pulse_qubit2'",
        ),
        pytest.raises(ValueError, match="pulse_qubit2"),
    ):
        service.create_draft(
            [ModuleWriteback(destination, "CZ gate", gate)],
            parameters=capture,
            experiment_name="synthetic",
        )

    assert destination not in capture_focus(control).library.module_keys()


def test_module_preview_proposes_the_spec_in_the_current_shape(session):
    _entry, control, service = session
    control.set_module(
        require_target(capture_focus(control)),
        PULSE,
        pulse_proposal(),
    )
    capture = capture_focus(control)
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal(gain=0.4))],
        parameters=capture,
        experiment_name="test/writeback",
    )
    values = draft.preview_values()["ml-1"]
    assert values.actual_path == PULSE
    assert values.current == capture.library.entry_value(PULSE, kind="module")
    assert values.proposed == pulse_proposal(gain=0.4).model_dump(mode="python")
    assert isinstance(values.current, dict) and isinstance(values.proposed, dict)
    assert values.proposed.keys() == values.current.keys()
    assert [
        key for key in values.proposed if values.proposed[key] != values.current[key]
    ] == ["gain"]


def test_module_form_edits_apply_the_edited_spec_and_keep_child_keys(session):
    _entry, control, service = session
    capture = capture_focus(control)
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal())],
        parameters=capture,
        experiment_name="test/writeback",
    )
    draft.edit(
        "ml-1",
        edits={
            ("gain",): {"expr": "general.ext.flux_value / 10"},
            ("freq",): 5100.0,
        },
    )
    control.set_parameter(require_target(capture), "general.ext.flux_value", 8.0)
    assert draft.apply()["applied_ids"] == ["ml-1"]
    written = capture_focus(control).library.module_spec(PULSE)
    assert isinstance(written, PulseSpec)
    assert written.waveform == WAVEFORM
    assert written.freq == 5100.0
    assert written.gain == pytest.approx(0.2)
    assert draft.get_all_applied() == {"ml-1": True}


def test_invalid_module_edit_rejects_apply_with_field_paths(session):
    entry, control, service = session
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal())],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    draft.edit("ml-1", edits={("gain",): "bad"})
    count = len(entry.ledger.events())
    with pytest.raises(LibraryEntryInvalid, match="gain") as error:
        draft.apply()
    assert set(error.value.errors.messages) == {("gain",)}
    with pytest.raises(LibraryEntryInvalid):
        draft.preview_values()
    assert len(entry.ledger.events()) == count
    assert PULSE not in capture_focus(control).library.module_keys()
    assert draft.get_all_applied() == {"ml-1": False}


def test_structural_module_edit_is_rejected_without_changing_the_form(session):
    _entry, control, service = session
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal())],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    before = draft.preview_values()
    with pytest.raises(InvalidInputError, match="ml-1"):
        draft.edit("ml-1", edits={("gain",): 0.5, ("unknown",): 1.0})
    assert draft.preview_values() == before


def test_edits_require_a_module_item(session):
    _entry, control, service = session
    draft = service.create_draft(
        [ParameterWriteback("general.ext.value", "value", proposed_value=1)],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    with pytest.raises(InvalidInputError, match="not a module item"):
        draft.edit("param-1", edits={("gain",): 0.5})
    assert draft.get_all_applied() == {"param-1": False}


def test_context_free_module_draft_is_listed_but_not_editable(session):
    _entry, _control, service = session
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal())],
        parameters=None,
        experiment_name="test/writeback",
    )
    assert [item.session_id for item in draft.preview()] == ["ml-1"]
    with pytest.raises(FailedPreconditionError, match="captured context"):
        draft.edit("ml-1", edits={("gain",): 0.5})
    with pytest.raises(FailedPreconditionError, match="captured context"):
        draft.get_item_form("ml-1")


def test_item_form_is_the_shared_draft_and_its_changes_mark_unapplied(session):
    _entry, control, service = session
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal())],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    draft.apply()
    assert draft.get_all_applied() == {"ml-1": True}
    form = draft.get_item_form("ml-1")
    assert isinstance(form, ModuleEntryForm)
    form.state.write({("gain",): 0.4}, form.env)
    assert draft.get_all_applied() == {"ml-1": False}
    proposed = draft.preview_values()["ml-1"].proposed
    assert isinstance(proposed, dict) and proposed["gain"] == 0.4
    draft.edit("ml-1", edits={("gain",): 0.6})
    assert form.state.input.data["gain"] == 0.6


def test_arb_names_are_captured_when_the_draft_is_created(session):
    _entry, control, _service = session
    names = ["first"]
    service = WritebackService(control, arb_names=lambda: tuple(names))
    proposal = PulseSpec(
        ch=0, nqz=1, freq=5000.0, gain=0.2, waveform=ArbWaveformCfg(data="first")
    )
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", proposal)],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    names.clear()
    proposed = draft.preview_values()["ml-1"].proposed
    assert isinstance(proposed, dict) and proposed["waveform"]["data"] == "first"
    draft.edit("ml-1", edits={("waveform", "module", "data"): "second"})
    with pytest.raises(LibraryEntryInvalid) as error:
        draft.preview_values()
    assert set(error.value.errors.messages) == {("waveform", "module", "data")}


def test_ordered_write_rejects_invalid_module_before_context_apply(session):
    entry, control, service = session
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal())],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    count = len(entry.ledger.events())
    with pytest.raises(LibraryEntryInvalid, match="gain"):
        draft.writeback_write((WritebackEdit("ml-1", edits={("gain",): "invalid"}),))
    assert len(entry.ledger.events()) == count
    assert PULSE not in capture_focus(control).library.module_keys()


def test_ordered_module_write_returns_spec_values(session):
    _entry, control, service = session
    control.set_module(
        require_target(capture_focus(control)),
        PULSE,
        pulse_proposal(),
    )
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal())],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    result = draft.writeback_write((WritebackEdit("ml-1", edits={("gain",): 0.7}),))
    assert result == [
        WritebackWritten(
            "ml-1",
            "module",
            PULSE,
            pulse_proposal().model_dump(mode="python"),
            pulse_proposal(gain=0.7).model_dump(mode="python"),
        )
    ]


def test_apply_shared_flow_keeps_gui_selection_edits_and_failure_prefix(session):
    from zcu_tools.resources.entry import writeback

    entry, control, service = session
    draft = service.create_draft(
        [
            ModuleWriteback(PULSE, "module", pulse_proposal()),
            ParameterWriteback(
                "general.ext.before", "parameter", proposed_value=1.0, stderr=0.3
            ),
            ParameterWriteback("general.description", "invalid", proposed_value=42),
            ParameterWriteback("general.ext.after", "later", proposed_value=2.0),
        ],
        parameters=capture_focus(control),
        experiment_name="test/gui-fit",
        run_id="run-fixed",
    )
    draft.edit("param-1", target_name="general.ext.tuned", proposed_value=3.0)
    draft.edit("param-3", selected=False)
    draft.edit("ml-1", edits={("gain",): 0.25})
    with pytest.raises(ValueError, match="description"):
        draft.apply()
    event = entry.ledger.events()[-1]
    assert draft.get_all_applied() == {
        "ml-1": False,
        "param-1": False,
        "param-2": False,
        "param-3": False,
    }
    current = capture_focus(control)
    assert not current.lookup("general.ext.tuned").present
    assert not current.lookup("general.ext.after").present
    assert PULSE not in current.library.module_keys()
    assert document_meta(current.document(), "general.ext.tuned") is None
    assert isinstance(event.payload, writeback.AcceptedPayload)
    assert [write.path for write in event.payload.writes] == [
        PULSE,
        "general.ext.tuned",
        "general.description",
    ]


def test_draft_teardown_is_idempotent(session):
    _entry, control, service = session
    draft = service.create_draft(
        [ModuleWriteback(PULSE, "pulse", pulse_proposal())],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    draft.teardown()
    draft.teardown()
    assert draft.is_active is False
    with pytest.raises(FailedPreconditionError):
        draft.preview_values()


def test_non_scalar_current_and_proposed_summaries_use_the_same_bounded_shape(session):
    _entry, control, service = session
    matrix = [[0.95, 0.03, 0.02], [0.03, 0.95, 0.02], [0.0, 0.0, 1.0]]
    control.set_parameter(
        require_target(capture_focus(control)),
        "general.ext.confusion_matrix",
        matrix,
    )
    draft = service.create_draft(
        [
            ParameterWriteback(
                "general.ext.confusion_matrix", "d", proposed_value=matrix
            )
        ],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    assert draft.get_summaries("param-1") == ("3 × 3 matrix", "3 × 3 matrix")


@pytest.mark.parametrize(
    ("value", "summary"),
    [
        ([], "list[0]"),
        (((1, 2), (3, 4)), "2 × 2 matrix"),
        ([[1], [2, 3]], "list[2]"),
        ([[], []], "list[2]"),
        ([[{"value": 1}]], "list[1]"),
        ([1, 2, 3], "list[3]"),
    ],
)
def test_sequence_proposals_have_bounded_shape_summaries(session, value, summary):
    _entry, control, service = session
    draft = service.create_draft(
        [ParameterWriteback("general.ext.sequence", "sequence", proposed_value=value)],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    assert draft.get_summaries("param-1")[1] == summary
    draft.teardown()


def test_applied_state_follows_successful_writes_and_content_edits(session):
    _entry, control, service = session
    draft = service.create_draft(
        [
            ParameterWriteback("general.ext.r_f", "d", proposed_value=1.0),
            ParameterWriteback("general.ext.skip", "d", proposed_value=2.0),
        ],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    assert draft.get_all_applied() == {"param-1": False, "param-2": False}
    draft.edit("param-2", selected=False)
    draft.apply()
    assert draft.get_all_applied() == {"param-1": True, "param-2": False}
    draft.edit("param-1", selected=False)
    assert draft.get_all_applied()["param-1"] is True
    draft.edit("param-1", target_name="general.ext.r_f", proposed_value=1.0)
    assert draft.get_all_applied()["param-1"] is True
    draft.edit("param-1", proposed_value=3.0)
    assert draft.get_all_applied()["param-1"] is False


def test_duplicate_selected_destination_is_rejected_before_write(session):
    entry, control, service = session
    draft = service.create_draft(
        [
            ParameterWriteback("general.ext.same", "first", proposed_value=1.0),
            ParameterWriteback("general.ext.same", "second", proposed_value=2.0),
        ],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    count = len(entry.ledger.events())
    with pytest.raises(InvalidInputError, match="duplicate writeback destination"):
        draft.apply()
    assert len(entry.ledger.events()) == count
    assert not capture_focus(control).lookup("general.ext.same").present
    assert draft.get_all_applied() == {"param-1": False, "param-2": False}


def test_failed_and_empty_apply_do_not_mark_items_applied(session):
    _entry, control, service = session
    draft = service.create_draft(
        [ParameterWriteback("general.description", "d", proposed_value=42)],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    with pytest.raises(ValueError, match="description"):
        draft.apply()
    assert draft.get_all_applied() == {"param-1": False}
    draft.edit("param-1", selected=False)
    assert draft.apply()["applied_ids"] == []
    assert draft.get_all_applied() == {"param-1": False}


def test_explicit_apply_ignores_selection_without_changing_checkboxes(session):
    _entry, control, service = session
    draft = service.create_draft(
        [
            ParameterWriteback("general.ext.a", "d", proposed_value=1.0),
            ParameterWriteback("general.ext.b", "d", proposed_value=2.0),
        ],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    draft.edit("param-1", selected=False)
    selection = [item.selected for item in draft.items]
    assert draft.apply(item_ids=("param-1",))["applied_ids"] == ["param-1"]
    current = capture_focus(control)
    assert current.value("general.ext.a") == 1.0
    assert not current.lookup("general.ext.b").present
    assert [item.selected for item in draft.items] == selection
    assert draft.get_all_applied() == {"param-1": True, "param-2": False}


@pytest.mark.parametrize("item_ids", [("param-1", "missing"), ("param-1", "param-1")])
def test_explicit_apply_rejects_invalid_ids_before_any_write(session, item_ids):
    entry, control, service = session
    draft = service.create_draft(
        [ParameterWriteback("general.ext.a", "d", proposed_value=1.0)],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    count = len(entry.ledger.events())
    with pytest.raises(InvalidInputError):
        draft.apply(item_ids=item_ids)
    assert len(entry.ledger.events()) == count
    assert not capture_focus(control).lookup("general.ext.a").present
    assert draft.get_all_applied() == {"param-1": False}


def test_explicit_empty_apply_does_not_fall_back_to_selected_items(session):
    entry, control, service = session
    draft = service.create_draft(
        [ParameterWriteback("general.ext.a", "d", proposed_value=1.0)],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    count = len(entry.ledger.events())
    assert draft.apply(item_ids=())["applied_ids"] == []
    assert len(entry.ledger.events()) == count
    assert not capture_focus(control).lookup("general.ext.a").present
    assert draft.get_all_applied() == {"param-1": False}


def test_ordered_write_returns_actual_values_and_leaves_selection_alone(session):
    _entry, control, service = session
    control.set_parameter(
        require_target(capture_focus(control)),
        "general.ext.dest",
        [1],
    )
    draft = service.create_draft(
        [
            ParameterWriteback("general.ext.a", "d", proposed_value=2),
            ParameterWriteback("general.ext.b", "d", proposed_value=3),
        ],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    draft.edit("param-1", selected=False)
    result = draft.writeback_write(
        (
            WritebackEdit(
                "param-1", target_name="general.ext.dest", proposed_value=None
            ),
        ),
    )
    assert result == [
        WritebackWritten("param-1", "parameter", "general.ext.dest", [1], None)
    ]
    current = capture_focus(control)
    assert current.value("general.ext.dest") is None
    assert not current.lookup("general.ext.b").present
    assert [item.selected for item in draft.items] == [False, True]
    assert draft.get_all_applied() == {"param-1": True, "param-2": False}


def test_ordered_write_stops_on_unknown_item_and_preserves_draft_prefix(session):
    entry, control, service = session
    draft = service.create_draft(
        [
            ParameterWriteback("general.ext.a", "d", proposed_value=1),
            ParameterWriteback("general.ext.b", "d", proposed_value=2),
        ],
        parameters=capture_focus(control),
        experiment_name="test/writeback",
    )
    count = len(entry.ledger.events())
    with pytest.raises(InvalidInputError):
        draft.writeback_write(
            (
                WritebackEdit("param-1", proposed_value=11),
                WritebackEdit("missing"),
                WritebackEdit("param-2", proposed_value=22),
            ),
        )
    values = []
    for item in draft.items:
        assert isinstance(item, ParameterWriteback)
        values.append(item.proposed_value)
    assert values == [11, 2]
    assert len(entry.ledger.events()) == count
    assert not capture_focus(control).lookup("general.ext.a").present
    assert draft.get_all_applied() == {"param-1": False, "param-2": False}
