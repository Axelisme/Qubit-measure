"""Calibration proposals update a fixed capture without losing sibling values."""

import pytest
from zcu_tools.cfg_model import Centroid3Classifier, CircleClassifier, PulseReadoutSpec
from zcu_tools.gui.app.measure import writeback
from zcu_tools.gui.app.measure.writeback import PaneWrite
from zcu_tools.program.v2.modules import ModuleCfgFactory

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._record_support import require_target

from ._submit import apply_items

WAVEFORM = "Q1.flat"


@pytest.fixture
def readout_source(session):
    _entry, control, _service = session
    captured = capture_focus(control)
    target = require_target(captured)
    control.set_module(
        target,
        "Q1.main",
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
        captured.library.get_module("Q1.main"), context=None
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
        target="Q1.main",
        description="Centers",
        field_updates={"classifier": calibration},
    )
    draft = service.create_draft(
        [item], parameters=captured, experiment_name="synthetic"
    )
    apply_items(service, draft)
    actual = capture_focus(control).library.module_spec("Q1.main")
    assert isinstance(actual, PulseReadoutSpec)
    assert actual.waveform == WAVEFORM
    assert actual.classifier == calibration
    assert tested.classifier is None
    assert captured.library.module_spec("Q1.main").to_dict().get("classifier") is None


def test_calibration_proposal_accepts_inline_readout_without_captured_metadata(
    session, readout_source
):
    _entry, control, _service = session
    captured, tested = readout_source
    target = "Q1.main"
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
    target = "Q1.main"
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
            target="Q1.main",
            description="Invalid metadata",
            field_updates={
                "metadata.bad_fit": CircleClassifier(g_center=0j, e_center=1 + 0j)
            },
        )


def test_calibration_proposal_rejects_changed_tested_fields(readout_source):
    captured, tested = readout_source
    tested.gain = 0.2
    tested.waveform.length = 2.0
    with pytest.raises(
        writeback.WritebackUnavailableError, match=r"gain.*waveform.length"
    ):
        writeback.calibrated_module_writeback(
            captured,
            tested,
            target="Q1.main",
            description="Centers",
            field_updates={
                "classifier": CircleClassifier(g_center=0j, e_center=1 + 0j)
            },
        )


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        pytest.param("Q1.module.readout", "Unset module slot", id="unset-slot"),
        pytest.param("$unknown.module.readout", r"\$unknown", id="unknown-alias"),
    ],
)
def test_calibration_proposal_names_a_target_the_run_did_not_bind(
    readout_source, target, reason
):
    captured, tested = readout_source
    with pytest.raises(writeback.WritebackUnavailableError, match=reason):
        writeback.calibrated_module_writeback(
            captured,
            tested,
            target=target,
            description="Centers",
            field_updates={
                "classifier": CircleClassifier(g_center=0j, e_center=1 + 0j)
            },
        )


def test_draft_without_a_matching_module_explains_instead_of_failing(
    session, readout_source
):
    _entry, _control, service = session
    captured, tested = readout_source
    tested.gain = 0.2

    def proposals():
        yield writeback.calibrated_module_writeback(
            captured,
            tested,
            target="Q1.main",
            description="Centers",
            field_updates={
                "classifier": CircleClassifier(g_center=0j, e_center=1 + 0j)
            },
        )

    draft = service.create_draft(
        proposals(), parameters=captured, experiment_name="synthetic"
    )
    assert draft.preview_values() == {}
    (reason,) = draft.unavailable_reasons
    assert "Q1.main" in reason and "gain" in reason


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
                    target="Q1.main",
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
        result = service.submit(
            [
                (drafts[0], PaneWrite("analysis")),
                (drafts[1], PaneWrite("post_analysis")),
            ]
        )
        assert result.error is None
    else:
        for index in (0, 1) if mode == "primary-post" else (1, 0):
            apply_items(service, drafts[index])
    actual = capture_focus(control).library.module_spec("Q1.main")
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
        "Q1.mux",
        MuxReadoutSpec.model_validate(tested.to_dict()),
    )
    capture = capture_focus(control)
    updated = CircleClassifier(g_center=0j, e_center=1 + 0j, radius=0.5)
    item = writeback.calibrated_module_writeback(
        capture,
        tested,
        target="Q1.mux",
        description="Tone calibration",
        field_updates={"tones.0.classifier": updated},
    )
    assert isinstance(item.proposal, MuxReadoutSpec)
    assert [tone.classifier for tone in item.proposal.tones] == [updated, original]
    tested.tones[0].freq += 1.0
    with pytest.raises(writeback.WritebackUnavailableError, match=r"tones.0.freq"):
        writeback.calibrated_module_writeback(
            capture,
            tested,
            target="Q1.mux",
            description="Tone calibration",
            field_updates={"tones.0.classifier": updated},
        )
