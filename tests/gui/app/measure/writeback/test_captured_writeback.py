"""Accepted evidence and fixed destinations at the real writeback/owner seam."""

from collections.abc import Generator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec
from zcu_tools.core.element import ElementIdentity
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    PostAnalysis,
    PostAnalyzeRequest,
    PostWritebackRequest,
    WritebackRequest,
)
from zcu_tools.gui.app.measure.services.analyze import AnalyzeService
from zcu_tools.gui.app.measure.services.pane_commit import commit_analysis, commit_run
from zcu_tools.gui.app.measure.services.post_analyze import PostAnalyzeService
from zcu_tools.gui.app.measure.state import AnalysisPaneState, RunPaneState
from zcu_tools.gui.app.measure.writeback import (
    ModuleWriteback,
    ParameterWriteback,
    RecordWriteback,
    WritebackDraft,
    WritebackEdit,
    WritebackItem,
    WritebackSelection,
    WritebackService,
    WritebackWritten,
)
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.interactive import PluginDefinition
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler
from zcu_tools.gui.session.context_control import ContextControlPort
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    DocumentSetRef,
)
from zcu_tools.gui.session.expression import evaluate_scalar_expr
from zcu_tools.gui.session.operation_runner import OperationRunner
from zcu_tools.gui.session.parameter_capture import (
    capture_parameters,
    restore_parameters,
)
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import DocumentSetCapture, SessionEnv
from zcu_tools.plotting.plots import NonPresentingHost, Plots
from zcu_tools.resources.entry import (
    JsonObject,
    ResultEntry,
    document_meta,
    document_value,
    snapshot,
)
from zcu_tools.resources.entry.alias_table import AliasRow
from zcu_tools.resources.entry.ledger import RecordsLedger
from zcu_tools.resources.entry.ledger_models import AcceptedPayload, LedgerEvent
from zcu_tools.resources.entry.registry import RoleSpec
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.experiment._saving_support import SavingCfg, SavingResult
from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._native_save_support import (
    AnalysisSavingAdapter,
    NativeSaveSession,
    PaneSummary,
    native_save_session,
)
from tests.gui.app.measure._record_support import require_metadata, require_record
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry


def saved_target(parameters: DocumentSetCapture) -> DocumentSetRef:
    """Require a document-set fixture capture for global writes."""
    target = parameters.target
    if not isinstance(target, DocumentSetRef):
        raise AssertionError("Fixture capture has no document-set target")
    return target


@dataclass
class WritebackSession:
    entry: ResultEntry
    control: ContextControlPort
    service: WritebackService


@pytest.fixture
def session(tmp_path: Path) -> Generator[WritebackSession]:
    before = registry_state()
    try:
        register_fakes()
        installed = registry_state()
        entry = ResultEntry.create(
            "entry",
            result_root=tmp_path / "results",
            database_root=tmp_path / "Database",
        )
        bus = BaseEventBus()
        context = ContextService(
            SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
            bus,
            bind_assets=ArbWaveformDatabase.info_at,
        )
        entry.new_point("working")
        context.install_entry(entry)
        context.use_point("working")
        control = context
        control.add_component(
            "Q1", "fake/drive/a", {}, point=control.current_point_label()
        )
        service = WritebackService(control, arb_names=lambda: ())
        yield WritebackSession(entry, control, service)
        assert registry_state() == installed
    finally:
        restore_registry(before)


@pytest.fixture
def saved_session(session: WritebackSession) -> WritebackSession:
    session.entry.new_point("saved")
    session.control.use_point("saved")
    session.control.add_component(
        "Q1", "fake/drive/a", {}, point=session.control.current_point_label()
    )
    return session


@pytest.mark.parametrize("fails", [False, True])
def test_acceptance_retains_actual_values_and_fixed_destination_for_confirmed_prefix(
    session: WritebackSession, fails: bool
) -> None:
    captured = capture_focus(session.control)
    proposals = [ParameterWriteback("Q1.ext.gain", "Gain", proposed_value=0.4)]
    if fails:
        proposals.extend(
            [
                ParameterWriteback("general.description", "Invalid", proposed_value=42),
                ParameterWriteback("Q1.ext.later", "Later", proposed_value=0.8),
            ]
        )
    draft = session.service.create_draft(
        proposals, parameters=captured, experiment_name="synthetic"
    )
    ids = tuple(item.session_id for item in draft.items)
    draft.edit("param-1", target_name="Q1.ext.accepted", proposed_value=0.6)
    result = session.service.accept_drafts((WritebackSelection(draft, ids),))
    expected = (
        (
            {
                "id": "param-1",
                "kind": "parameter",
                "target": "Q1.ext.accepted",
                "value": 0.6,
                "destination": {
                    "entry_name": "entry",
                    "point": "working",
                },
            },
        ),
    )
    if fails:
        expected = ((),)
    assert asdict(result).get("written") == expected
    assert result.applied_ids == (((),) if fails else (("param-1",),))
    assert (result.error is not None) == fails
    draft.edit("param-1", proposed_value=0.9)
    session.control.set_parameter(saved_target(captured), "Q1.ext.accepted", 0.7)
    assert asdict(result)["written"] == expected
    assert not capture_focus(session.control).lookup("Q1.ext.later").present


@pytest.mark.parametrize("fails", [False, True])
def test_mixed_submission_receipts_and_applied_flags_follow_committed_indices(
    session: WritebackSession, fails: bool
) -> None:
    session.control.apply_alias_rows(
        (AliasRow("coordinate", "device"),), point=session.control.current_point_label()
    )
    captured = capture_focus(session.control)
    draft = session.service.create_draft(
        [
            ModuleWriteback(
                "Q1.pulses.pi",
                "Pulse",
                PulseSpec(
                    ch=0, nqz=1, freq=100.0, gain=0.3, waveform="Q1.waveforms.base"
                ),
            ),
            RecordWriteback(
                "invalid/component" if fails else "Q1",
                "Sample",
                {"freq": 12.0},
            ),
            ParameterWriteback("Q1.ext.gain", "Gain", proposed_value=0.4),
            ParameterWriteback("Q1.ext.rate", "Rate", proposed_value=5000.0),
        ],
        parameters=captured,
        experiment_name="synthetic",
        run_id="run-1",
        device_snapshot={"device": {"value": 0.1, "value_unit": "V"}},
    )
    ids = tuple(item.session_id for item in draft.items)
    result = draft.accept(ids)
    expected_ids = ("param-1", "param-2", "ml-1") + (() if fails else ("record-1",))
    assert tuple(item.id for item in result.values) == expected_ids
    assert result.applied_ids == (
        expected_ids if fails else ("ml-1", "record-1", "param-1", "param-2")
    )
    assert result.written == {
        "parameter": ["Q1.ext.gain", "Q1.ext.rate"],
        "ml_modules": ["Q1.pulses.pi"],
        "records": ["invalid/component" if fails else "Q1"],
    }
    assert draft.get_all_applied() == {
        "ml-1": True,
        "record-1": not fails,
        "param-1": True,
        "param-2": True,
    }
    assert [item.value for item in result.values[:2]] == [0.4, 5000.0]
    assert result.values[2].kind == "module"
    assert capture_focus(session.control).value("Q1.ext.gain") == 0.4
    assert capture_focus(session.control).value("Q1.ext.rate") == 5000.0
    assert session.entry.ledger.events()[-1].kind == "accepted"
    assert (result.error is not None) == fails


def test_single_pane_destination_error_retains_all_draft_edits(
    session: WritebackSession,
) -> None:
    draft = session.service.create_draft(
        [
            ParameterWriteback("Q1.ext.first", "First", proposed_value=20.0),
            ParameterWriteback("Q1.ext.second", "Second", proposed_value=30.0),
        ],
        parameters=capture_focus(session.control),
        experiment_name="synthetic",
    )
    events = session.entry.ledger.events()
    with pytest.raises(ValueError, match="nonempty dotted path"):
        draft.writeback_write(
            (
                WritebackEdit(
                    "param-1", target_name="general..invalid", proposed_value=1
                ),
                WritebackEdit("param-2", proposed_value=99.0),
            )
        )
    assert [
        (item.target_name, item.proposed_value)
        for item in draft.items
        if isinstance(item, ParameterWriteback)
    ] == [("general..invalid", 1), ("Q1.ext.second", 99.0)]
    assert not capture_focus(session.control).lookup("Q1.ext.second").present
    assert session.entry.ledger.events() == events


def test_write_draft_associates_before_and_after_values_after_group_reordering(
    session: WritebackSession,
) -> None:
    session.control.apply_alias_rows(
        (AliasRow("coordinate", "device"),), point=session.control.current_point_label()
    )
    draft = session.service.create_draft(
        [
            RecordWriteback(
                "Q1",
                "Sample",
                {"freq": 12.0},
            ),
            ParameterWriteback("Q1.ext.gain", "Gain", proposed_value=0.4),
        ],
        parameters=capture_focus(session.control),
        experiment_name="synthetic",
        run_id="run-1",
        device_snapshot={"device": {"value": 0.1, "value_unit": "V"}},
    )
    receipts = draft.writeback_write(
        tuple(WritebackEdit(item.session_id) for item in draft.items)
    )
    assert [item.id for item in receipts] == ["param-1", "record-1"]
    by_id = {item.id: item for item in receipts}
    assert by_id["param-1"].after == 0.4
    assert isinstance(by_id["record-1"].after, dict)
    assert by_id["record-1"].after["freq"] == 12.0


@pytest.mark.parametrize("readback_fails", [False, True])
def test_acceptance_keeps_per_item_values_without_postcommit_readback(
    session: WritebackSession, readback_fails: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = capture_focus(session.control)
    draft = session.service.create_draft(
        [
            ParameterWriteback("Q1.ext.fit", "Fit", proposed_value={"gain": 0.1}),
            ParameterWriteback("Q1.ext.fit.gain", "Gain", proposed_value=0.2),
        ],
        parameters=captured,
        experiment_name="synthetic",
    )
    if readback_fails:

        def unavailable(*args, **kwargs):
            raise OSError("fixed-target read unavailable after commit")

        monkeypatch.setattr(session.control, "read_target", unavailable)
    ids = tuple(item.session_id for item in draft.items)
    result = session.service.accept_drafts((WritebackSelection(draft, ids),))
    assert result.applied_ids == (ids,)
    assert result.error is None
    assert [[item.value for item in group] for group in result.written] == [
        [{"gain": 0.1}, 0.2]
    ]
    assert len(session.entry.ledger.events()) == 1


@pytest.mark.parametrize("destination", ["global", "point"])
def test_apply_uses_current_document_set_and_records_nullable_point(
    session: WritebackSession, destination: str
) -> None:
    session.control.apply_alias_rows(
        (AliasRow("qubit", "Q1"),), point=session.control.current_point_label()
    )
    point_source = capture_focus(session.control)
    session.control.use_point(None)
    session.control.add_component(
        "Q1", "fake/drive/a", {}, point=session.control.current_point_label()
    )
    session.control.apply_alias_rows(
        (AliasRow("qubit", "Q1"),), point=session.control.current_point_label()
    )
    global_source = capture_focus(session.control)
    session.entry.parameters().refresh()
    untouched_before = document_value(
        snapshot(
            session.entry.parameters("working")
            if destination == "global"
            else session.entry.parameters()
        ),
        "Q1",
    )
    source = point_source if destination == "global" else global_source
    if destination == "global":
        session.control.use_point("working")
    draft = session.service.create_draft(
        [
            ParameterWriteback("$qubit.ext.gain", "Gain", proposed_value=0.8),
            RecordWriteback("Q1", "Sample", {"freq": 12.0}),
        ],
        parameters=source,
        experiment_name="synthetic",
        run_id="global-run",
        device_snapshot={"device": {"value": 0.1, "value_unit": "V"}},
    )
    if destination == "point":
        session.control.use_point("working")
    else:
        session.control.use_point(None)
    # A different live alias must not redirect the captured proposal.
    session.control.apply_alias_rows(
        (AliasRow("qubit", "Q2"),), point=session.control.current_point_label()
    )
    result = session.service.accept_drafts(
        (WritebackSelection(draft, ("param-1", "record-1")),)
    )
    assert result.error is None
    point = None if destination == "global" else "working"
    assert [item.destination for item in result.written[0]] == [
        {"entry_name": "entry", "point": point},
        {"entry_name": "entry", "point": point},
    ]
    session.entry.parameters().refresh()
    global_doc = snapshot(session.entry.parameters())
    point_doc = snapshot(session.entry.parameters("working"))
    written_doc, untouched_doc = (
        (global_doc, point_doc) if destination == "global" else (point_doc, global_doc)
    )
    assert document_value(written_doc, "Q1.ext.gain") == 0.8
    assert document_value(untouched_doc, "Q1") == untouched_before
    events = session.entry.ledger.events()
    assert len(events) == 1
    assert events[0].kind == "accepted"
    row = session.entry.records("Q1").latest("global-run")
    assert row is not None
    assert row["point"] == point
    assert row["source"] == events[0].id
    assert row["freq"] == 12.0


@pytest.mark.parametrize("source", ["live", "snapshot", "empty", "absent"])
def test_preview_and_apply_use_current_gui_point_not_analysis_origin(
    session: WritebackSession,
    source: str,
) -> None:
    original = capture_focus(session.control)
    session.control.set_parameter(saved_target(original), "Q1.ext.gain", 0.1)
    parameters = original
    if source == "snapshot":
        parameters = restore_parameters(capture_parameters(original))
    elif source == "empty":
        parameters = DocumentSetCapture.empty()
    elif source == "absent":
        parameters = None
    draft = session.service.create_draft(
        [ParameterWriteback("Q1.ext.gain", "Gain", proposed_value=0.8)],
        parameters=parameters,
        experiment_name="synthetic",
    )
    session.entry.new_point("other")
    session.control.use_point("other")
    session.control.add_component(
        "Q1", "fake/drive/a", {}, point=session.control.current_point_label()
    )
    selected = capture_focus(session.control)
    session.control.set_parameter(saved_target(selected), "Q1.ext.gain", 0.2)
    values = draft.preview_values()
    assert values["param-1"].current == 0.2
    result = session.service.accept_drafts((WritebackSelection(draft, ("param-1",)),))
    assert result.error is None
    assert result.written[0][0].destination == {
        "entry_name": "entry",
        "point": "other",
    }
    assert (
        document_value(snapshot(session.entry.parameters("other")), "Q1.ext.gain")
        == 0.8
    )
    assert (
        document_value(snapshot(session.entry.parameters("working")), "Q1.ext.gain")
        == 0.1
    )


def test_draft_detaches_author_element_identity(session: WritebackSession) -> None:
    identity = ElementIdentity(index=2, name="Q3")
    proposal = ParameterWriteback(
        "Q1.ext.gain", "Gain", proposed_value=0.4, element=identity
    )
    draft = session.service.create_draft(
        [proposal],
        parameters=capture_focus(session.control),
        experiment_name="synthetic",
    )
    try:
        identity["name"] = "later"
        identity["index"] = 0
        assert draft.preview()[0].element == {
            "index": 2,
            "name": "Q3",
        }
    finally:
        draft.teardown()


@pytest.mark.parametrize("save_before_accept", [False, True])
def test_accepted_retains_run_identity_with_or_without_save(
    tmp_path: Path, qapp: QApplication, save_before_accept: bool
) -> None:
    with native_save_session(tmp_path, qapp) as native:
        control = native.context
        service = WritebackService(control, arb_names=lambda: ())
        tab = native.state.get_tab("tab")
        captured = capture_focus(control)
        source_run_id = require_metadata(tab.run).run_id
        draft = service.create_draft(
            [ParameterWriteback("general.ext.flux_value", "Flux", proposed_value=2.0)],
            parameters=captured,
            run_id=source_run_id,
            experiment_name="test/writeback",
        )
        if save_before_accept:
            native.save()
        assert (
            any(event.kind == "saved" for event in native.entry.ledger.events())
            is save_before_accept
        )
        tab.run.result = replace(
            require_record(tab.run),
            metadata=native.metadata.model_copy(
                update={"run_id": "later-run"}
            ).model_dump(mode="json"),
        )
        draft.apply()
        event = native.entry.ledger.events()[-1]
        assert event.kind == "accepted"
        assert isinstance(event.payload, AcceptedPayload)
        assert event.payload.run_id == source_run_id
        current = control.read_target(saved_target(captured))
        assert document_meta(current.document(), "general.ext.flux_value") == {}
        assert draft.run_id == source_run_id
        draft.teardown()


def _install_analysis_source(native: NativeSaveSession, source: str) -> None:
    """Install complete, absent or partial historical documents through State."""
    tab = native.state.get_tab("tab")
    if source == "load":
        commit_run(
            native.state,
            "tab",
            RunPaneState(
                result=replace(
                    require_record(tab.run),
                    metadata=native.metadata.model_dump(mode="json"),
                ),
                source_path="historical.h5",
                parameters=tab.run.parameters,
                storage=tab.run.storage,
            ),
        )
    elif source in ("without_metadata", "context_free"):
        tab.run.result = replace(require_record(tab.run), metadata={})
        if source == "context_free":
            tab.run.parameters = None
    elif source in ("identity_only", "experiment_only", "device_only"):
        partial: dict[str, JsonObject] = {
            "identity_only": {
                "run_id": native.metadata.run_id,
                "completion": "unused-invalid",
            },
            "experiment_only": {"experiment": "test/custom", "device_snapshot": {}},
            "device_only": {"device_snapshot": {"bias": {"value": 0.25}}},
        }
        tab.run.result = replace(require_record(tab.run), metadata=partial[source])


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize(
    "source",
    [
        "run",
        "load",
        "without_metadata",
        "context_free",
        "identity_only",
        "experiment_only",
        "device_only",
    ],
)
def test_analysis_draft_uses_start_run_identity(
    tmp_path: Path,
    qapp: QApplication,
    interactive: bool,
    source: str,
    monkeypatch,
) -> None:
    with native_save_session(tmp_path, qapp) as native:
        tab = native.state.get_tab("tab")
        _install_analysis_source(native, source)
        captured = tab.run.parameters
        expected = (
            native.metadata.run_id
            if source in ("run", "load", "identity_only")
            else None
        )
        expected_experiment = (
            native.metadata.experiment
            if source in ("run", "load")
            else "test/custom"
            if source == "experiment_only"
            else tab.adapter_name
        )
        expected_devices = (
            {"bias": {"value": 0.25}}
            if source == "device_only"
            else {}
            if source == "experiment_only"
            else None
        )
        seen_analyze: list[
            AnalyzeRequest[RunRecord[SavingCfg, SavingResult], object]
        ] = []
        seen_proposals: list[
            WritebackRequest[RunRecord[SavingCfg, SavingResult], PaneSummary]
        ] = []

        def analyze(
            request: AnalyzeRequest[RunRecord[SavingCfg, SavingResult], object],
            *,
            plots: Plots,
        ) -> PaneSummary:
            del plots
            seen_analyze.append(request)
            return PaneSummary()

        def proposals(
            request: WritebackRequest[RunRecord[SavingCfg, SavingResult], PaneSummary],
        ) -> list[WritebackItem]:
            seen_proposals.append(request)
            return []

        tab.adapter = Adapter(
            spec=AnalysisSavingAdapter.spec,
            make_form=AnalysisSavingAdapter.make_form,
            run=AnalysisSavingAdapter.run,
            guide=None,
            analysis=Analysis(fn=analyze, writeback=proposals),
            post_analysis=AnalysisSavingAdapter.post_analysis,
        )
        control = native.context
        writeback = WritebackService(control, arb_names=lambda: ())
        runner = OperationRunner(
            None, native.handles, None, native.background, native.bus
        )
        service = AnalyzeService(
            native.state, runner, native.bus, writeback, native.handles
        )
        plots = Plots(NonPresentingHost())
        current = capture_focus(control) if captured is None else None
        native.state.set_context(replace(native.state.session_env, parameters=current))
        if interactive:
            plugin = PluginDefinition(
                "pick", 2, (), lambda _state: None, lambda _state: PaneSummary()
            )
            service.start_plugin(
                "tab",
                plugin,
                ManualOwnerScheduler(),
                analyze_params_instance="submitted",
                plots=plots,
            )
        else:
            service.start_analyze("tab", object(), plots=plots)
        tab.run.result = replace(
            require_record(tab.run),
            metadata=native.metadata.model_copy(
                update={"run_id": "later-run"}
            ).model_dump(mode="json"),
        )
        if interactive:
            assert service.finish_plugin("tab")
        else:
            assert native.background.quiesce()
            assert not tab.is_analyzing
        assert isinstance(tab.analysis.result, PaneSummary)
        draft = tab.analysis.writeback_draft
        assert isinstance(draft, WritebackDraft)
        assert draft.run_id == expected
        assert draft.experiment_name == expected_experiment
        assert draft.device_snapshot == expected_devices
        assert draft.parameters is captured
        assert len(seen_proposals) == 1
        assert seen_proposals[0].ctx.parameters is captured
        if not interactive:
            assert len(seen_analyze) == 1
            assert seen_analyze[0].parameters is captured
        draft.teardown()


@pytest.mark.parametrize("save_before_accept", [False, True], ids=["unsaved", "saved"])
@pytest.mark.parametrize(
    "source",
    ["run", "load", "without_metadata", "context_free", "without_primary_draft"],
)
def test_post_analysis_draft_retains_primary_identity(
    tmp_path: Path,
    qapp: QApplication,
    source: str,
    save_before_accept: bool,
    monkeypatch,
) -> None:
    with native_save_session(tmp_path, qapp) as native:
        tab = native.state.get_tab("tab")
        original_capture = tab.run.parameters
        if source == "load":
            commit_run(
                native.state,
                "tab",
                RunPaneState(
                    result=replace(
                        require_record(tab.run),
                        metadata=native.metadata.model_dump(mode="json"),
                    ),
                    source_path="historical.h5",
                    parameters=original_capture,
                    storage=tab.run.storage,
                ),
            )
        elif source in ("without_metadata", "context_free"):
            tab.run.result = replace(require_record(tab.run), metadata={})
            if source == "context_free":
                tab.run.parameters = None
        captured = tab.run.parameters
        expected = native.metadata.run_id if source in ("run", "load") else None
        control = native.context
        writeback = WritebackService(control, arb_names=lambda: ())
        primary_draft = (
            None
            if source == "without_primary_draft"
            else writeback.create_draft(
                [],
                parameters=captured,
                run_id=expected,
                experiment_name="test/writeback",
            )
        )
        primary_result = PaneSummary()
        commit_analysis(
            native.state,
            "tab",
            AnalysisPaneState(
                result=primary_result,
                plots=None,
                params=native.state.get_tab("tab").analysis.params,
                writeback_draft=primary_draft,
            ),
        )
        if save_before_accept:
            # Save is independent of whether Primary has a native identity.
            tab.run.result = replace(
                require_record(tab.run),
                metadata=native.metadata.model_dump(mode="json"),
            )
            native.save()
        seen_requests: list[
            PostAnalyzeRequest[RunRecord[SavingCfg, SavingResult], PaneSummary, object]
        ] = []
        seen_proposals: list[
            PostWritebackRequest[
                RunRecord[SavingCfg, SavingResult], PaneSummary, PaneSummary
            ]
        ] = []

        def post_analyze(
            request: PostAnalyzeRequest[
                RunRecord[SavingCfg, SavingResult], PaneSummary, object
            ],
            *,
            plots: Plots,
        ) -> PaneSummary:
            del plots
            seen_requests.append(request)
            return PaneSummary()

        def proposals(
            request: PostWritebackRequest[
                RunRecord[SavingCfg, SavingResult], PaneSummary, PaneSummary
            ],
        ) -> list[WritebackItem]:
            seen_proposals.append(request)
            return (
                []
                if captured is None
                else [
                    ParameterWriteback(
                        "general.ext.flux_value", "Flux", proposed_value=3.0
                    )
                ]
            )

        tab.adapter = Adapter(
            spec=AnalysisSavingAdapter.spec,
            make_form=AnalysisSavingAdapter.make_form,
            run=AnalysisSavingAdapter.run,
            guide=None,
            analysis=AnalysisSavingAdapter.analysis,
            post_analysis=PostAnalysis(fn=post_analyze, writeback=proposals),
        )
        runner = OperationRunner(
            None, native.handles, None, native.background, native.bus
        )
        service = PostAnalyzeService(
            native.state, runner, native.bus, native.handles, writeback
        )
        # A later live Run id must not replace the Primary draft's identity.
        tab.run.result = replace(
            require_record(tab.run),
            metadata=native.metadata.model_copy(
                update={"run_id": "not-primary-source"}
            ).model_dump(mode="json"),
        )
        native.entry.new_point("later-point")
        control.use_point("later-point")
        current = capture_focus(control)
        assert current is not captured
        service.start_post_analyze("tab", object(), plots=Plots(NonPresentingHost()))
        # Terminal delivery must use the operation-start identity and context.
        tab.analysis.writeback_draft = None
        tab.run.result = replace(
            require_record(tab.run),
            metadata=native.metadata.model_copy(
                update={"run_id": "terminal-live-run"}
            ).model_dump(mode="json"),
        )
        tab.run.parameters = current
        assert native.background.quiesce()
        draft = tab.post_analysis.writeback_draft
        assert isinstance(draft, WritebackDraft)
        assert draft.run_id == expected
        assert draft.parameters is captured
        assert [request.parameters is captured for request in seen_requests] == [True]
        assert [proposal.ctx.parameters is captured for proposal in seen_proposals] == [
            True
        ]
        draft.teardown()
        if primary_draft is not None:
            primary_draft.teardown()


@pytest.mark.parametrize("destination", ["point", "global"])
def test_writeback_evaluates_module_expression_from_creation_capture(
    saved_session: WritebackSession, destination: str
) -> None:
    session = saved_session
    initial = capture_focus(session.control)
    session.control.set_parameter(saved_target(initial), "general.ext.flux_value", 0.5)
    captured = capture_focus(session.control)
    draft = session.service.create_draft(
        [
            ModuleWriteback(
                "Q1.pulses.pi",
                "Captured pulse",
                PulseSpec(
                    ch=0,
                    nqz=1,
                    freq=100.0,
                    gain=0.2,
                    waveform=ConstWaveformCfg(length=0.1),
                ),
            )
        ],
        parameters=captured,
        experiment_name="test/writeback",
    )
    draft.edit("ml-1", edits={("gain",): {"expr": "general.ext.flux_value"}})
    session.control.set_parameter(saved_target(captured), "general.ext.flux_value", 0.9)
    if destination == "global":
        session.control.use_point(None)
        session.control.add_component(
            "Q1", "fake/drive/a", {}, point=session.control.current_point_label()
        )
        session.control.set_parameter(
            saved_target(session.control.read_context()), "general.ext.flux_value", 0.9
        )
    draft.apply()
    current = capture_focus(session.control)
    written = current.library.module_spec("Q1.pulses.pi")
    assert isinstance(written, PulseSpec) and written.gain == 0.5
    event = session.entry.ledger.events()[-1]
    assert event.kind == "accepted"
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.writes[0].path == "Q1.pulses.pi"


def test_append_failure_leaves_parameter_untouched(
    saved_session: WritebackSession, monkeypatch
) -> None:
    session = saved_session
    captured = capture_focus(session.control)
    draft = session.service.create_draft(
        [ParameterWriteback("general.ext.flux_value", "Value", proposed_value=2.0)],
        parameters=captured,
        experiment_name="test/writeback",
    )

    def fail_append(self: RecordsLedger, event: LedgerEvent, **_kwargs: object) -> None:
        raise OSError("ledger unavailable")

    monkeypatch.setattr(RecordsLedger, "append", fail_append)
    with pytest.raises(OSError, match="ledger unavailable"):
        draft.apply()
    assert not capture_focus(session.control).lookup("general.ext.flux_value").present
    assert session.entry.ledger.events() == ()


def test_complex_writeback_keeps_captured_role_path_but_writes_selected_point(
    session: WritebackSession,
) -> None:
    session.entry.new_point("a")
    first = session.control.use_point("a")
    session.control.add_component(
        "Q1",
        "fake/drive/a",
        {"ext": {"response": {"origin": {"__complex__": [0.2, -0.1]}}}},
        point=session.control.current_point_label(),
    )
    captured = capture_focus(session.control).bind_roles(
        {"driver": RoleSpec("fake/drive/*")}, focus="Q1", explicit={}
    )
    centers = (complex(3.125, -1.625), complex(-0.4, 0.1))
    tags = [{"__complex__": [value.real, value.imag]} for value in centers]
    draft = session.service.create_draft(
        [
            ParameterWriteback(
                "$driver.ext.response.origin",
                "Response origin",
                proposed_value=centers[0],
                stderr=0.01,
            ),
            ParameterWriteback(
                "$driver.ext.response.endpoint",
                "Response endpoint",
                proposed_value=centers[1],
                stderr=0.02,
            ),
        ],
        parameters=captured,
        experiment_name="test/writeback",
    )
    session.control.set_parameter(
        first, "Q1.ext.response.origin", {"__complex__": [0.6, 0.1]}
    )
    session.entry.new_point("b")
    second = session.control.use_point("b")
    session.control.add_component(
        "Q2", "fake/drive/a", {}, point=session.control.current_point_label()
    )
    session.control.add_component(
        "Q1",
        "fake/drive/a",
        {
            "ext": {"response": {"origin": {"__complex__": [0.7, 0.2]}}},
        },
        point=session.control.current_point_label(),
    )
    preview = draft.preview_values()
    assert preview["param-1"].current == {"__complex__": [0.7, 0.2]}
    assert preview["param-2"].current is None
    assert [preview[item].actual_path for item in ("param-1", "param-2")] == [
        "Q1.ext.response.origin",
        "Q1.ext.response.endpoint",
    ]
    assert [preview[item].proposed for item in ("param-1", "param-2")] == tags
    assert session.entry.ledger.events() == ()
    draft.apply(origin=CommandOrigin("mcp"))
    current = session.control.read_target(second, roles=captured.roles)
    assert session.control.read_target(first).value("Q1.ext.response.origin") == {
        "__complex__": [0.6, 0.1],
    }
    paths = ("Q1.ext.response.origin", "Q1.ext.response.endpoint")
    assert [current.value(path) for path in paths] == tags
    assert evaluate_scalar_expr("$driver.ext.response.origin", current) == centers[0]
    assert captured.value("$driver.ext.response.origin") == {"__complex__": [0.2, -0.1]}
    assert capture_focus(session.control).target == second
    event = session.entry.ledger.events()[-1]
    assert event.origin == "mcp"
    assert isinstance(event.payload, AcceptedPayload)
    assert [write.path for write in event.payload.writes] == list(paths)
    assert [write.value for write in event.payload.writes] == tags
    assert [document_meta(current.document(), path) for path in paths] == [
        {"stderr": 0.01},
        {"stderr": 0.02},
    ]
    reopened = ResultEntry.open(
        "entry",
        result_root=session.entry.result_path.parent,
        database_root=session.entry.database_path.parent,
    )
    document = snapshot(reopened.parameters("b"))
    assert [document_value(document, path) for path in paths] == tags


def test_receipt_reads_actual_role_target_after_point_change(
    session: WritebackSession,
) -> None:
    session.entry.new_point("a")
    first = session.control.use_point("a")
    session.control.add_component(
        "Q1", "fake/drive/a", {"rate": 0.1}, point=session.control.current_point_label()
    )
    captured = capture_focus(session.control).bind_roles(
        {"driver": RoleSpec("fake/drive/*")}, focus="Q1", explicit={}
    )
    draft = session.service.create_draft(
        [ParameterWriteback("$driver.rate", "Rate", proposed_value=0.2, stderr=0.05)],
        parameters=captured,
        run_id="original-run",
        experiment_name="test/writeback",
    )
    session.control.set_parameter(first, "Q1.rate", 0.6)
    session.entry.new_point("b")
    second = session.control.use_point("b")
    session.control.add_component(
        "Q2", "fake/drive/a", {"rate": 0.9}, point=session.control.current_point_label()
    )
    session.control.add_component(
        "Q1", "fake/drive/a", {"rate": 0.8}, point=session.control.current_point_label()
    )
    assert draft.preview_values()["param-1"].current == 0.8
    draft.edit("param-1", selected=False)
    written = draft.writeback_write(
        (WritebackEdit("param-1"),), origin=CommandOrigin("mcp")
    )
    assert written == [WritebackWritten("param-1", "parameter", "Q1.rate", 0.8, 0.2)]
    assert captured.value("$driver.rate") == 0.1
    assert capture_focus(session.control).target == second
    assert capture_focus(session.control).value("Q1.rate") == 0.2
    assert session.control.read_target(first).value("Q1.rate") == 0.6
    assert not draft.items[0].selected
    assert draft.get_all_applied() == {"param-1": True}
    event = session.entry.ledger.events()[-1]
    assert event.origin == "mcp"
    target = session.control.read_target(second)
    assert document_meta(target.document(), "Q1.rate") == {"stderr": 0.05}
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.run_id == draft.run_id == "original-run"


def test_library_receipt_reads_actual_raw_entry_and_uses_capture_for_proposal(
    saved_session: WritebackSession,
) -> None:
    session = saved_session
    initial = capture_focus(session.control)
    session.control.set_parameter(saved_target(initial), "general.ext.flux_value", 0.2)
    captured = capture_focus(session.control)
    cfg = PulseSpec(
        ch=0, nqz=1, freq=100.0, gain=0.2, waveform=ConstWaveformCfg(length=0.1)
    )
    item = ModuleWriteback("Q1.pulses.pi", "Pulse", cfg, stderr=0.02)
    session.control.set_module(
        saved_target(captured), item.target_name, cfg.model_copy(update={"gain": 0.6})
    )
    item_id, field = "ml-1", "gain"
    draft = session.service.create_draft(
        [item],
        parameters=captured,
        run_id="original-run",
        experiment_name="test/writeback",
    )
    draft.edit(item_id, edits={(field,): {"expr": "general.ext.flux_value"}})
    session.control.set_parameter(saved_target(captured), "general.ext.flux_value", 9.0)
    preview = draft.preview_values()[item_id]
    assert isinstance(preview.current, dict) and preview.current[field] == 0.6
    assert isinstance(preview.proposed, dict) and preview.proposed[field] == 0.2
    receipt = draft.writeback_write((WritebackEdit(item_id),))[0]
    assert receipt.target == item.target_name
    assert isinstance(receipt.before, dict) and receipt.before[field] == 0.6
    assert isinstance(receipt.after, dict) and receipt.after[field] == 0.2
    event = session.entry.ledger.events()[-1]
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.run_id == draft.run_id == "original-run"


def test_each_parameter_write_replaces_metadata_with_its_own_stderr(
    saved_session: WritebackSession,
) -> None:
    session = saved_session
    target = saved_target(capture_focus(session.control))
    for path in ("Q1.rate", "Q1.coherence"):
        session.control.set_parameter(
            target, path, 1.0, metadata={"stderr": 9.0, "comment": "old"}
        )
    captured = capture_focus(session.control)
    draft = session.service.create_draft(
        [
            ParameterWriteback("Q1.rate", "Rate", proposed_value=0.2, stderr=0.01),
            ParameterWriteback(
                "Q1.duration", "Duration", proposed_value=3.0, stderr=0.4
            ),
            ParameterWriteback("Q1.coherence", "Unknown error", proposed_value=5.0),
        ],
        parameters=captured,
        experiment_name="test/writeback",
    )
    draft.apply()
    document = capture_focus(session.control).document()
    assert [
        document_meta(document, path)
        for path in ("Q1.rate", "Q1.duration", "Q1.coherence")
    ] == [{"stderr": 0.01}, {"stderr": 0.4}, {}]
    event = session.entry.ledger.events()[-1]
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.run_id is None
    assert draft.run_id is None


def test_duplicate_concrete_role_destinations_fail_before_accepted(
    session: WritebackSession,
) -> None:
    before = capture_focus(session.control).lookup("Q1.rate")
    captured = capture_focus(session.control).bind_roles(
        {"driver": RoleSpec("fake/drive/*")}, focus="Q1", explicit={}
    )
    draft = session.service.create_draft(
        [
            ParameterWriteback("$driver.rate", "Role", proposed_value=0.2),
            ParameterWriteback("Q1.rate", "Direct", proposed_value=0.3),
        ],
        parameters=captured,
        experiment_name="test/writeback",
    )
    with pytest.raises(InvalidInputError, match="duplicate writeback destination"):
        draft.apply()
    assert session.entry.ledger.events() == ()
    assert capture_focus(session.control).lookup("Q1.rate") == before


def test_empty_draft_reads_and_writes_without_context(
    session: WritebackSession,
) -> None:
    draft = session.service.create_draft(
        [], parameters=None, experiment_name="test/writeback"
    )
    assert draft.preview_values() == {}
    assert draft.writeback_write(()) == []
    assert draft.apply()["applied_ids"] == []
    assert session.entry.ledger.events() == ()


def test_preview_proposed_data_is_isolated_at_validation_boundary(
    session: WritebackSession,
) -> None:
    draft = session.service.create_draft(
        [ParameterWriteback("Q1.ext.samples", "Samples", proposed_value=[1, 2])],
        parameters=capture_focus(session.control),
        experiment_name="test/writeback",
    )
    preview = draft.preview_values()["param-1"]
    assert preview.current is None and preview.proposed == [1, 2]
    assert isinstance(preview.proposed, list)
    preview.proposed.append(3)
    assert draft.preview_values()["param-1"].proposed == [1, 2]
