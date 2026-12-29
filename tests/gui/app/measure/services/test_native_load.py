"""Native Load retains history and rejects unsafe saves through public services."""

from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication
from zcu_tools import datafile
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec
from zcu_tools.experiment.metadata import RunMetadataContent
from zcu_tools.experiment.native_persistence import metadata_from_container
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    ModuleWriteback,
    ParameterWriteback,
    PostAnalysis,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.app.measure.catalog import ExperimentAccess
from zcu_tools.gui.app.measure.services.analyze import AnalyzeService
from zcu_tools.gui.app.measure.services.guard import GuardService
from zcu_tools.gui.app.measure.services.load import LoadDataError, LoadService
from zcu_tools.gui.app.measure.services.pane_commit import (
    commit_analysis,
    commit_post_analysis,
    commit_run,
)
from zcu_tools.gui.app.measure.services.post_analyze import PostAnalyzeService
from zcu_tools.gui.app.measure.services.run import RunService
from zcu_tools.gui.app.measure.services.run_analyze_control import (
    RunAnalyzeControlFacet,
)
from zcu_tools.gui.app.measure.services.tab import TabService
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RunPaneState,
)
from zcu_tools.gui.app.measure.writeback import (
    WritebackControlFacet,
    WritebackDraft,
    WritebackEdit,
    WritebackService,
    WritebackWritten,
)
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.context_control import ContextControlPort
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
)
from zcu_tools.gui.session.operation_runner import OperationRunner
from zcu_tools.gui.session.parameter_capture import capture_parameters
from zcu_tools.plotting.plots import NonPresentingHost, Plots
from zcu_tools.resources.document_names import PARAMETERS_FILENAME
from zcu_tools.resources.entry import (
    AcceptedPayload,
    ResultEntry,
    SavedPayload,
)

from tests.experiment._saving_support import SavingCfg, SavingResult
from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._form_fakes import form_resources, form_sources
from tests.gui.app.measure._native_save_support import (
    AnalysisSavingAdapter,
    NativeSaveSession,
    PaneParams,
    PaneSummary,
    PostSummary,
    declare_panes,
    native_save_session,
)
from tests.gui.app.measure._record_support import (
    require_metadata,
    require_record,
    require_target,
)


def _native_controls(
    session: NativeSaveSession,
    writeback: WritebackService,
    control: ContextControlPort,
) -> tuple[RunAnalyzeControlFacet, WritebackControlFacet]:
    """Compose real admission/load/analysis/WB owners; no Run is executed."""

    guard = GuardService(session.state, access=ExperimentAccess())
    runner = OperationRunner(
        None, session.handles, None, session.background, session.bus
    )
    tab = TabService(
        session.state,
        MagicMock(),
        form_resources(session.state),
        lambda aliases: form_sources(session.state, aliases),
        writeback=writeback,
    )
    load = LoadService(session.state, plan_layout=session.save_service.plan_layout)
    run = RunService(
        session.state,
        runner,
        session.bus,
        session.handles,
        gate=MagicMock(),
        devices=lambda: {},
        refresh_devices=lambda: None,
        plan_layout=session.save_service.plan_layout,
    )
    analyze = AnalyzeService(
        session.state,
        runner,
        session.bus,
        writeback,
        session.handles,
        plan_layout=session.save_service.plan_layout,
    )
    post = PostAnalyzeService(
        session.state,
        runner,
        session.bus,
        session.handles,
        writeback,
        plan_layout=session.save_service.plan_layout,
    )
    commands = RunAnalyzeControlFacet(
        state=session.state,
        bus=session.bus,
        guard=guard,
        tab=tab,
        load=load,
        run=run,
        analyze=analyze,
        post_analyze=post,
        render_host=lambda: None,
        owner_scheduler=QtOwnerScheduler(),
    )
    wb = WritebackControlFacet(
        state=session.state,
        guard=guard,
        writeback=writeback,
        resource_versions=session.state.version.snapshot,
        bus=session.bus,
    )
    return commands, wb


@pytest.mark.parametrize("defect", ["provenance", "snapshot", "completion"])
def test_native_load_uses_recorded_parameters_without_prevalidating_unused_metadata(
    role_load_session: NativeSaveSession, defect: str
) -> None:

    session = role_load_session
    path = session.native_data_path
    stored = datafile.load(path)
    metadata = stored.docs["metadata"]
    metadata["parameter_snapshot"] = capture_parameters(
        capture_focus(session.context)
    ).model_dump(mode="json")
    metadata[defect] = "malformed-unused"
    datafile.save(path, stored, replace=True)
    before = path.read_bytes()
    session.context.clear_context()

    LoadService(
        session.state, plan_layout=session.save_service.plan_layout
    ).load_result("tab", str(path))

    tab = session.state.get_tab("tab")
    assert tab.run.parameters is not None
    assert tab.run.parameters.value("$source_qubit.rate") == 7.0
    record = require_record(tab.run)
    with pytest.raises(ValueError, match=f"metadata.*{defect}"):
        getattr(RunMetadataContent(record.metadata), defect)
    with pytest.raises(ValueError, match="metadata"):
        metadata_from_container(datafile.load(path))
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("target", "proposed"),
    [
        pytest.param("$source_qubit.rate", True, id="parameter"),
        pytest.param("$source_qubit.pi", False, id="library"),
        pytest.param("$source_qubit.module.x180", False, id="slot"),
    ],
)
def test_native_load_with_a_grouped_library_keeps_analysis_and_explains_writeback(
    role_load_session: NativeSaveSession, target: str, proposed: bool
) -> None:

    session = role_load_session
    path = session.native_data_path
    stored = datafile.load(path)
    recorded = capture_parameters(capture_focus(session.context)).model_dump(
        mode="json"
    )
    recorded["library"] = {
        "format": "zcu.module-library",
        "format_version": "2.1",
        "components": {
            "Q1": {"waveforms": {"flat": {"style": "const", "length": 0.1}}}
        },
    }
    recorded["point"]["components"]["Q1"]["module"] = {"x180": "Q1.pulses.pi"}
    stored.docs["metadata"]["parameter_snapshot"] = recorded
    datafile.save(path, stored, replace=True)

    def proposals(request: object) -> list[WritebackItem]:
        del request
        if target.endswith(".rate"):
            return [ParameterWriteback(target, "Rate", proposed_value=12.0)]
        pulse = PulseSpec(
            ch=0, nqz=1, freq=1.0, gain=0.1, waveform=ConstWaveformCfg(length=0.1)
        )
        return [ModuleWriteback(target, "Pulse", proposal=pulse)]

    tab = session.state.get_tab("tab")
    tab.adapter = Adapter(
        spec=AnalysisSavingAdapter.spec,
        make_form=AnalysisSavingAdapter.make_form,
        run=AnalysisSavingAdapter.run,
        guide=None,
        analysis=Analysis(
            fn=lambda request, *, plots: PaneSummary(), writeback=proposals
        ),
        post_analysis=PostAnalysis(
            fn=lambda request, *, plots: PostSummary(), writeback=proposals
        ),
    )
    commands, _ = _native_controls(
        session,
        WritebackService(session.context, arb_names=lambda: ()),
        session.context,
    )
    commands.load_tab_result("tab", str(path))
    commands.analyze("tab", PaneParams())
    assert session.background.quiesce()
    commands.start_post_analyze("tab", None)
    assert session.background.quiesce()

    snapshot = commands.get_tab_snapshot("tab")
    for pane, result in (
        (snapshot.analysis, PaneSummary),
        (snapshot.post_analysis, PostSummary),
    ):
        assert pane is not None and isinstance(pane.result, result)
        assert len(pane.writeback_items) == proposed
        assert bool(pane.unavailable_reasons) is not proposed
        assert all("format '2.1'" in reason for reason in pane.unavailable_reasons)


def test_native_load_rejects_malformed_recorded_snapshot_without_empty_fallback(
    role_load_session: NativeSaveSession,
) -> None:

    session = role_load_session
    tab = session.state.get_tab("tab")
    previous = tab.run
    stored = datafile.load(session.native_data_path)
    stored.docs["metadata"]["parameter_snapshot"] = "not-a-snapshot"
    datafile.save(session.native_data_path, stored, replace=True)
    before = session.native_data_path.read_bytes()

    with pytest.raises(LoadDataError, match="parameter_snapshot") as caught:
        LoadService(
            session.state, plan_layout=session.save_service.plan_layout
        ).load_result("tab", str(session.native_data_path))

    assert str(session.native_data_path) in str(caught.value)
    assert tab.run is previous
    assert session.native_data_path.read_bytes() == before


def test_native_load_analysis_and_writeback_keep_historical_point_aliases_and_id(
    role_load_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = role_load_session
    control = session.context
    tab = session.state.get_tab("tab")
    target = require_target(capture_focus(control))
    path = session.native_data_path
    session.entry.new_point("other")
    other = control.use_point("other")
    control.add_component(
        "Q1", "run-source/qubit", {"rate": 40.0}, point=control.current_point_label()
    )
    control.add_component(
        "Q2", "run-source/qubit", {"rate": 50.0}, point=control.current_point_label()
    )
    session.context.apply_aliases(
        {"source_qubit": "Q2", "custom": "Q1"},
        point=session.context.current_point_label(),
    )
    rows = session.context.get_aliases(point=session.context.current_point_label())
    service = LoadService(session.state, plan_layout=session.save_service.plan_layout)

    service.load_result("tab", str(path))

    loaded = tab.run.parameters
    assert loaded is not None
    assert loaded.target is None
    assert loaded.alias_names() == {
        "source_qubit": "Q1",
        "custom": "Q2",
    }
    assert tab.run.storage is None
    assert capture_focus(control).target == other
    control.set_parameter(target, "Q1.rate", 10.0)
    seen: list[AnalyzeRequest[RunRecord[SavingCfg, SavingResult], object]] = []

    def analyze(
        request: AnalyzeRequest[RunRecord[SavingCfg, SavingResult], object],
        *,
        plots: Plots,
    ) -> PaneSummary:
        del plots
        seen.append(request)
        return PaneSummary()

    def proposals(
        request: WritebackRequest[RunRecord[SavingCfg, SavingResult], PaneSummary],
    ) -> list[WritebackItem]:
        assert request.ctx.parameters is loaded
        return [ParameterWriteback("$source_qubit.rate", "Rate", proposed_value=12.0)]

    tab.adapter = Adapter(
        spec=AnalysisSavingAdapter.spec,
        make_form=AnalysisSavingAdapter.make_form,
        run=AnalysisSavingAdapter.run,
        guide=None,
        analysis=Analysis(fn=analyze, writeback=proposals),
        post_analysis=AnalysisSavingAdapter.post_analysis,
    )
    writeback = WritebackService(control, arb_names=lambda: ())
    runner = OperationRunner(
        None, session.handles, None, session.background, session.bus
    )
    analysis = AnalyzeService(
        session.state, runner, session.bus, writeback, session.handles
    )
    analysis.start_analyze("tab", PaneParams(), plots=Plots(NonPresentingHost()))
    assert session.background.quiesce()
    assert len(seen) == 1 and seen[0].parameters is loaded
    assert loaded.value("$source_qubit.rate") == 1.0
    draft = tab.analysis.writeback_draft
    assert isinstance(draft, WritebackDraft)
    assert draft.parameters is loaded
    assert draft.run_id == session.metadata.run_id
    assert draft.preview_values()["param-1"].current == 40.0
    assert draft.writeback_write(
        (WritebackEdit("param-1"),),
        origin=CommandOrigin("mcp"),
    ) == [WritebackWritten("param-1", "parameter", "Q1.rate", 40.0, 12.0)]
    event = session.entry.ledger.events()[-1]
    assert (
        isinstance(event.payload, AcceptedPayload)
        and event.payload.run_id == session.metadata.run_id
    )
    assert capture_focus(control).target == other
    assert capture_focus(control).value("Q1.rate") == 12.0
    assert capture_focus(control).value("Q2.rate") == 50.0
    assert control.read_target(target).value("Q1.rate") == 10.0
    assert (
        session.context.get_aliases(point=session.context.current_point_label()) == rows
    )
    draft.teardown()


@pytest.mark.parametrize("fault", ["missing", "corrupt"])
def test_native_load_ignores_missing_or_corrupted_external_source(
    role_load_session: NativeSaveSession,
    fault: str,
) -> None:
    session = role_load_session
    tab = session.state.get_tab("tab")
    history = session.metadata.snapshot
    broken = replace(history, point="missing" if fault == "missing" else history.point)
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=replace(
                require_record(tab.run),
                metadata=session.metadata.model_copy(
                    update={"snapshot": broken}
                ).model_dump(mode="json"),
            ),
            storage=None if tab.run.parameters is None else tab.run.parameters.storage,
            parameters=tab.run.parameters,
        ),
    )
    session.save()
    events = session.entry.ledger.events()
    service = LoadService(session.state, plan_layout=session.save_service.plan_layout)
    if fault == "corrupt":
        source = (
            session.entry.result_path
            / "points"
            / str(history.point)
            / PARAMETERS_FILENAME
        )
        source.write_text("format: invalid\\n", encoding="utf-8")
    outcome = service.load_result("tab", str(session.native_data_path))
    assert outcome.analysis_source_issue is None
    assert tab.run.parameters is not None and tab.run.parameters.target is None
    assert tab.run.parameters.value("$source_qubit.rate") == 1.0
    assert require_metadata(tab.run).snapshot == broken
    assert session.entry.ledger.events() == events


def test_native_load_uses_parameter_snapshot_names_not_history_summary(
    role_load_session: NativeSaveSession,
) -> None:
    session = role_load_session
    tab = session.state.get_tab("tab")
    previous = tab.run
    history = replace(session.metadata.snapshot, roles={"source_qubit": "missing"})
    metadata = session.metadata.model_copy(update={"snapshot": history})
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=replace(
                require_record(previous), metadata=metadata.model_dump(mode="json")
            ),
            storage=None
            if previous.parameters is None
            else previous.parameters.storage,
            parameters=previous.parameters,
        ),
    )
    session.save()
    saved_metadata = require_metadata(tab.run)
    events = session.entry.ledger.events()
    rows = session.context.get_aliases(point=session.context.current_point_label())
    service = LoadService(session.state, plan_layout=session.save_service.plan_layout)

    service.load_result(
        "tab",
        str(session.native_data_path),
    )

    loaded = tab.run.parameters
    assert loaded is not None and loaded is not previous.parameters
    assert require_metadata(tab.run).model_dump(
        mode="json"
    ) == saved_metadata.model_dump(mode="json")
    assert loaded.value("$source_qubit") == "Q1"
    assert loaded.value("$source_qubit.rate") == 1.0
    assert previous.parameters is not None
    assert previous.parameters.value("$source_qubit.rate") == 1.0
    assert loaded.value("Q1.rate") == 1.0
    assert (
        session.context.get_aliases(point=session.context.current_point_label()) == rows
    )
    assert session.entry.ledger.events() == events


def assert_empty_writeback_admission(
    wb: WritebackControlFacet, *, selected: bool
) -> None:
    """An empty proposal still needs selection at the application boundary."""
    if selected:
        assert wb.apply_writeback_for_pane("tab", "analysis")["applied_ids"] == []
    else:
        with pytest.raises(FailedPreconditionError) as caught:
            wb.apply_writeback_for_pane("tab", "analysis")
        assert caught.value.reason_code == "no_context"


@pytest.fixture
def context_free_load_session(
    role_load_session: NativeSaveSession,
    tmp_path: Path,
    source: str,
) -> NativeSaveSession:
    """Own a legacy file without a parameter snapshot and independent live selection."""
    session = role_load_session
    tab = session.state.get_tab("tab")
    session.metadata = session.metadata.model_copy(update={"parameter_snapshot": None})
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=replace(
                require_record(tab.run),
                metadata=session.metadata.model_dump(mode="json"),
            ),
            storage=tab.run.storage,
            parameters=tab.run.parameters,
        ),
    )
    session.save()
    if source == "foreign":
        other = ResultEntry.create(
            "foreign",
            result_root=tmp_path / "Foreign",
            database_root=tmp_path / "ForeignDB",
        )
        point = other.new_point("foreign-point")
        point.add_component("Q1", kind="run-source/qubit", rate=5.0)
        session.context.install_entry(other)
        session.context.use_point("foreign-point")
    elif source == "empty":
        session.context.clear_context()
    else:
        commit_run(
            session.state,
            "tab",
            RunPaneState(
                result=replace(
                    require_record(tab.run),
                    metadata=session.metadata.model_copy(
                        update={
                            "snapshot": replace(session.metadata.snapshot, point=None)
                        }
                    ).model_dump(mode="json"),
                ),
                storage=None
                if tab.run.parameters is None
                else tab.run.parameters.storage,
                parameters=tab.run.parameters,
            ),
        )
        session.save()
    return session


@pytest.mark.parametrize("source", ["foreign", "empty", "pointless"])
def test_native_load_without_readable_source_allows_context_free_analysis(
    context_free_load_session: NativeSaveSession,
    source: str,
) -> None:
    session = context_free_load_session
    tab = session.state.get_tab("tab")
    path = session.native_data_path
    control = session.context
    writeback = WritebackService(control, arb_names=lambda: ())
    commands, wb = _native_controls(session, writeback, control)
    loaded = commands.load_tab_result("tab", str(path))
    assert loaded.has_analyze_params
    assert loaded.analysis_source_issue is None
    assert tab.run.analysis_source_issue == loaded.analysis_source_issue
    assert require_metadata(tab.run).run_id == session.metadata.run_id
    assert tab.run.parameters is not None and tab.run.parameters.target is None
    assert tab.run.storage is None
    commands.analyze("tab", PaneParams())
    assert session.background.quiesce()
    assert isinstance(tab.analysis.result, PaneSummary)
    draft = tab.analysis.writeback_draft
    assert isinstance(draft, WritebackDraft)
    assert (
        draft.parameters is tab.run.parameters
        and draft.run_id == session.metadata.run_id
    )
    assert draft.items == ()
    events = session.entry.ledger.events()
    assert_empty_writeback_admission(wb, selected=source != "empty")
    assert session.entry.ledger.events() == events
    draft.teardown()
    rejected = writeback.create_draft(
        [ParameterWriteback("Q1.rate", "rate", 99.0)],
        parameters=None,
        run_id=session.metadata.run_id,
        experiment_name="test/writeback",
    )
    tab.analysis.writeback_draft = rejected
    selection = control.get_source_binding()
    try:
        if source == "empty":
            with pytest.raises(FailedPreconditionError, match="working point"):
                wb.apply_writeback_for_pane("tab", "analysis")
            assert session.entry.ledger.events() == events
            assert not any(
                wb.get_writeback_applied_for_pane("tab", "analysis").values()
            )
        else:
            wb.apply_writeback_for_pane("tab", "analysis")
            assert capture_focus(control).value("Q1.rate") == 99.0
        assert control.get_source_binding() == selection
        assert rejected.is_active
    finally:
        rejected.teardown()


def test_public_writeback_targets_current_entry_not_historical_source(
    role_load_session: NativeSaveSession, tmp_path: Path
) -> None:
    session = role_load_session
    control = session.context
    tab = session.state.get_tab("tab")
    parameters = tab.run.parameters
    assert parameters is not None and parameters.target is not None
    assert parameters.target.point == "p"
    writeback = WritebackService(control, arb_names=lambda: ())
    _, wb = _native_controls(session, writeback, control)
    draft = writeback.create_draft(
        [ParameterWriteback("$source_qubit.rate", "rate", 99.0)],
        parameters=parameters,
        run_id=session.metadata.run_id,
        experiment_name="test/writeback",
    )
    commit_analysis(
        session.state,
        "tab",
        AnalysisPaneState(
            result=PaneSummary(),
            plots=None,
            params=session.state.get_tab("tab").analysis.params,
            writeback_draft=draft,
        ),
    )
    other = ResultEntry.create(
        "foreign",
        result_root=tmp_path / "Foreign",
        database_root=tmp_path / "ForeignDB",
    )
    selected = other.new_point("other")
    selected.add_component("Q1", kind="run-source/qubit", rate=5.0)
    session.context.install_entry(other)
    control.use_point("other")
    session.context.apply_aliases(
        {"source_qubit": "Q1"}, point=session.context.current_point_label()
    )
    original_events = session.entry.ledger.events()
    foreign_events = other.ledger.events()
    selection = control.get_source_binding()
    try:
        wb.apply_writeback_for_pane("tab", "analysis")
        assert capture_focus(control).value("Q1.rate") == 99.0
        assert session.entry.ledger.events() == original_events
        assert other.ledger.events()[:-1] == foreign_events
        assert other.ledger.events()[-1].kind == "accepted"
        assert control.get_source_binding() == selection
        assert draft.is_active
        assert all(wb.get_writeback_applied_for_pane("tab", "analysis").values())
        session.context.install_entry(session.entry)
        control.use_point(parameters.target.point)
        assert capture_focus(control).lookup("Q1.rate").value == 7.0
    finally:
        draft.teardown()


@pytest.mark.parametrize("started_at", [None, "2026-10-08T00:00:00+00:00"])
@pytest.mark.parametrize("completion", ["complete", "partial", "stopped", "unknown"])
def test_native_load_retains_history_and_resaves_captured_source(
    tmp_path: Path,
    qapp: QApplication,
    completion: Literal["complete", "partial", "stopped", "unknown"],
    started_at: str | None,
) -> None:
    with native_save_session(tmp_path, qapp) as session:
        session.metadata = session.metadata.model_copy(
            update={"completion": completion, "started_at": started_at}
        )
        commit_run(
            session.state,
            "tab",
            RunPaneState(
                result=replace(
                    require_record(session.state.get_tab("tab").run),
                    metadata=session.metadata.model_dump(mode="json"),
                ),
                storage=session.state.get_tab("tab").run.storage,
                parameters=session.state.get_tab("tab").run.parameters,
            ),
        )
        initial_report = session.save()
        assert all(output.status == "saved" for output in initial_report.outputs), (
            "Historical unknown evidence must be saveable"
        )
        path = session.native_data_path
        stored = datafile.load(path)
        events = session.entry.ledger.events()
        service = LoadService(
            session.state, plan_layout=session.save_service.plan_layout
        )
        outcome = service.load_result("tab", str(path))
        original_capture = session.state.get_tab("tab").run.parameters
        other = ResultEntry.create(
            "other",
            result_root=tmp_path / "Elsewhere",
            database_root=tmp_path / "ElseDB",
        )
        other.new_point("other-point")
        session.context.install_entry(other)
        session.context.use_point("other-point")
        tab = session.state.get_tab("tab")
        record = require_record(tab.run)
        assert isinstance(record, RunRecord)
        assert isinstance(record.cfg, SavingCfg)
        assert isinstance(record.result, SavingResult)
        np.testing.assert_array_equal(record.result.signal, [1 + 2j, 3 - 4j, 5 + 6j])
        assert outcome.result_type == "RunRecord"
        assert require_metadata(tab.run) == metadata_from_container(stored)
        assert tab.run.source_path == str(path)
        assert tab.run.confirmed_run_id is None
        assert tab.run.parameters is original_capture
        assert session.entry.ledger.events() == events

        report = session.save()

        assert report.run_id == metadata_from_container(stored).run_id
        saved = metadata_from_container(datafile.load(path))
        assert saved == metadata_from_container(stored)
        assert all(event.kind == "saved" for event in session.entry.ledger.events())
        assert not other.ledger.events()


@pytest.mark.parametrize("save_all", [False, True])
def test_loaded_same_entry_different_point_resaves_original_run(
    tmp_path: Path, qapp: QApplication, save_all: bool
) -> None:
    with native_save_session(tmp_path, qapp) as session:
        session.save()
        source = session.native_data_path
        stored = metadata_from_container(datafile.load(source))
        assert stored.snapshot.point == "p"
        session.entry.new_point("destination-point")
        control = session.context
        control.use_point("destination-point")
        tab = session.state.get_tab("tab")
        service = LoadService(
            session.state, plan_layout=session.save_service.plan_layout
        )
        service.load_result("tab", str(source))
        assert tab.run.confirmed_run_id is None
        planned_copies: tuple[Path, ...] = ()
        if save_all:
            declare_panes(session, ("fit",))
            post_plots = Plots(NonPresentingHost())
            post_plots.subplots(num="post")
            post_plots.finish(present=False)
            commit_post_analysis(
                session.state,
                "tab",
                PostAnalysisPaneState(
                    result=PostSummary(), plots=post_plots, params=PaneParams(4.0)
                ),
            )
            planned_copies = tuple(
                output.path
                for section in session.state.get_artifact_snapshots("tab")
                for artifact in section.artifacts
                for member in artifact.members
                for output in member.outputs
                if output.format == "png"
                and output.path.is_relative_to(session.entry.result_path)
            )
            assert planned_copies
            assert all(
                path.parent
                == session.entry.result_path
                / "points"
                / stored.snapshot.point
                / "figures"
                for path in planned_copies
            )
        previous_events = session.entry.ledger.events()

        save = session.save_artifacts if save_all else session.save
        report = save()

        assert report.run_id == stored.run_id
        assert all(item.status == "saved" for item in report.outputs)
        assert (
            next(
                item.output.path
                for item in report.outputs
                if item.output.format == "data_h5"
            )
            == source
        )
        saved = metadata_from_container(datafile.load(source))
        assert require_metadata(tab.run) == saved
        assert tab.run.confirmed_run_id == stored.run_id
        assert tab.run.parameters is not None and tab.run.parameters.target is None
        assert tab.run.storage is None
        events = session.entry.ledger.events()
        assert events[:-1] == previous_events
        event = events[-1]
        assert event.kind == "saved"

        assert isinstance(event.payload, SavedPayload)
        assert event.payload.run_id == stored.run_id
        record = session.entry.ledger.get(event.id).record
        assert record is not None
        assert record["point"] == stored.snapshot.point
        assert list((session.entry.database_path / "runs").iterdir()) == [source.parent]
        if save_all:
            copies = [
                item.output.path
                for item in report.outputs
                if item.output.format == "png"
                and item.output.path.is_relative_to(session.entry.result_path)
            ]
            assert len(copies) == 2
            assert all(
                path.parent == session.entry.result_path / "points" / "p" / "figures"
                for path in copies
            )
            assert all(path.is_file() for path in copies)


@pytest.mark.parametrize("save_all", [False, True])
def test_loaded_foreign_selection_saves_recorded_names_and_historical_metadata(
    tmp_path: Path,
    qapp: QApplication,
    save_all: bool,
) -> None:
    with native_save_session(tmp_path, qapp) as session:
        session.save()
        source = session.native_data_path
        destination = ResultEntry.create(
            "destination",
            result_root=tmp_path / "Destination",
            database_root=tmp_path / "DestinationDB",
        )
        destination.new_point("destination-point")
        session.context.install_entry(destination)
        control = session.context
        control.use_point("destination-point")
        tab = session.state.get_tab("tab")
        captured = capture_focus(control).capture_storage()
        assert captured.point == "destination-point"
        service = LoadService(
            session.state, plan_layout=session.save_service.plan_layout
        )
        service.load_result("tab", str(source))
        assert require_metadata(tab.run) == metadata_from_container(
            datafile.load(source)
        )
        assert tab.run.parameters is not None and tab.run.parameters.target is None
        assert tab.run.storage is None
        source_events = session.entry.ledger.events()
        history = require_metadata(tab.run)
        if save_all:
            declare_panes(session, ("fit",))
        planned_paths = {
            output.path
            for section in session.state.get_artifact_snapshots("tab")
            for artifact in section.artifacts
            for member in artifact.members
            for output in member.outputs
        }

        save = session.save_artifacts if save_all else session.save
        report = save()

        assert report.run_id == history.run_id
        assert all(item.status == "saved" for item in report.outputs)
        assert planned_paths
        saved_data = next(
            item.output.path
            for item in report.outputs
            if item.output.format == "data_h5"
        )
        assert saved_data == source
        assert metadata_from_container(datafile.load(saved_data)) == history
        assert require_metadata(tab.run) == history
        assert tab.run.storage is None
        assert session.entry.ledger.events()[:-1] == source_events
        assert destination.ledger.events() == ()
        event = session.entry.ledger.events()[-1]
        assert event.kind == "saved"
        assert isinstance(event.payload, SavedPayload)
        assert event.payload.run_id == history.run_id
        assert tab.run.confirmed_run_id == history.run_id


@pytest.mark.parametrize("save_all", [False, True])
def test_unselected_entry_load_and_save_use_recorded_history(
    tmp_path: Path, qapp: QApplication, save_all: bool
) -> None:
    with native_save_session(tmp_path, qapp) as session:
        session.save()
        declare_panes(session)
        path = session.native_data_path
        stored = datafile.load(path)
        session.context.install_entry(session.entry)
        control = session.context
        assert session.state.session_env.parameters is not None
        assert session.state.session_env.parameters.target is not None
        assert session.state.session_env.parameters.target.point is None
        tab = session.state.get_tab("tab")
        before = {
            p.relative_to(tmp_path): p.read_bytes()
            for p in tmp_path.rglob("*")
            if p.is_file()
        }
        events = session.entry.ledger.events()
        service = LoadService(
            session.state, plan_layout=session.save_service.plan_layout
        )

        outcome = service.load_result("tab", str(path))

        assert outcome.result_type == "RunRecord"
        assert isinstance(require_record(tab.run), RunRecord)
        metadata = RunMetadataContent(require_record(tab.run).metadata)
        assert metadata.project() == metadata_from_container(stored)
        assert tab.run.source_path == str(path)
        assert tab.run.confirmed_run_id is None
        assert tab.run.parameters is not None and tab.run.parameters.target is None
        assert metadata.snapshot.entry_name == session.entry.result_path.name
        assert metadata.snapshot.point == "p"
        assert tab.run.storage is None
        assert tab.analysis.result is None
        assert tab.post_analysis.result is None
        assert tab.artifacts.snapshot()
        assert all(
            member.outputs
            for section in tab.artifacts.snapshot()
            for artifact in section.artifacts
            for member in artifact.members
        )
        assert {
            p.relative_to(tmp_path): p.read_bytes()
            for p in tmp_path.rglob("*")
            if p.is_file()
        } == before
        control.use_point("p")
        save = session.save_artifacts if save_all else session.save
        report = save()
        assert all(item.status == "saved" for item in report.outputs)
        assert (
            next(
                item.output.path
                for item in report.outputs
                if item.output.format == "data_h5"
            )
            == path
        )
        assert metadata_from_container(datafile.load(path)) == metadata_from_container(
            stored
        )
        assert session.entry.ledger.events()[:-1] == events


def test_native_experiment_mismatch_keeps_previous_result_and_history(
    tmp_path: Path, qapp: QApplication
) -> None:
    with native_save_session(tmp_path, qapp) as session:
        tab = session.state.get_tab("tab")
        session.save()
        path = session.native_data_path
        stored = datafile.load(path)
        stored.docs["metadata"]["experiment"] = "test/different"
        datafile.save(path, stored, replace=True)
        old_run = tab.run
        service = LoadService(
            session.state, plan_layout=session.save_service.plan_layout
        )

        with pytest.raises(LoadDataError) as error:
            service.load_result("tab", str(path))

        assert error.value.reason_code == "invalid_data_file"
        assert "test/different" in str(error.value)
        assert tab.run is old_run


def test_unreadable_native_load_keeps_previous_result_and_history(
    tmp_path: Path, qapp: QApplication
) -> None:
    with native_save_session(tmp_path, qapp) as session:
        tab = session.state.get_tab("tab")
        old_run = tab.run
        service = LoadService(
            session.state, plan_layout=session.save_service.plan_layout
        )

        with pytest.raises(LoadDataError) as error:
            service.load_result("tab", str(tmp_path / "missing.h5"))

        assert error.value.reason_code == "data_file_read_failed"
        assert tab.run is old_run
        assert require_metadata(tab.run) == session.metadata
