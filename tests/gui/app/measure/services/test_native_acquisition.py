"""Native run evidence publication, acquired ledger events and retained admission source."""

import logging
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from matplotlib.figure import Figure
from qtpy.QtWidgets import QApplication
from zcu_tools.datafile import load
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import (
    RunMetadata,
    RunMetadataContent,
    SoftwareProvenance,
)
from zcu_tools.experiment.native_persistence import metadata_from_container
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    SessionEnv,
)
from zcu_tools.gui.app.measure.artifacts import ArtifactTracker
from zcu_tools.gui.app.measure.catalog import ExperimentAccess
from zcu_tools.gui.app.measure.events.run import RunFinishedPayload
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.services.app_services import (
    AppServices,
    build_app_services,
)
from zcu_tools.gui.app.measure.services.guard import GuardService
from zcu_tools.gui.app.measure.services.operation_gate import OperationGate
from zcu_tools.gui.app.measure.services.run import RunService
from zcu_tools.gui.app.measure.state import RetiredPaneResources, RunPaneState, State
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.session.adapters.qt_owner_scheduler import QtOwnerScheduler
from zcu_tools.gui.session.context_types import (
    CommandOrigin,
    EntryRequest,
    PointCreateRequest,
)
from zcu_tools.gui.session.operation_handles import OperationOutcome
from zcu_tools.gui.session.operation_runner import OperationRunner
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.gui.session.services.progress import ProgressService
from zcu_tools.plotting.plots import NonPresentingHost, Plots
from zcu_tools.resources.entry import (
    AcquiredPayload,
    RecordsLedger,
    ResultEntry,
    SaveContext,
)

from tests.experiment._saving_support import SavingCfg, SavingResult
from tests.gui._context_reads import capture_focus
from tests.gui._progress_fakes import DirectProgressTransport
from tests.gui._qt_waits import qt_until
from tests.gui.app.measure._native_save_support import (
    GUI_ORIGIN,
    AnalysisSavingAdapter,
    NativeSaveSession,
    PaneParams,
    PaneSummary,
    PostSummary,
    SavingAdapter,
)
from tests.gui.app.measure._record_support import require_record, require_target
from tests.resources.entry.fakes import (
    register_fakes,
    registry_state,
    restore_registry,
)

from ._native_acquisition_support import RoleSavingAdapter


def _acquire_to_terminal(
    session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
    *,
    origin: CommandOrigin = GUI_ORIGIN,
    plots: Plots | None = None,
) -> tuple[int, RunFinishedPayload]:
    gate = OperationGate(session.bus)
    progress = ProgressService(DirectProgressTransport())
    run = RunService(
        session.state,
        OperationRunner(
            gate, session.handles, progress, session.background, session.bus
        ),
        session.bus,
        session.handles,
        gate=gate,
        devices=lambda: {},
        refresh_devices=lambda: None,
        plan_layout=session.save_service.plan_layout,
    )

    def provenance(*, context: RunContext) -> SoftwareProvenance:
        return session.metadata.provenance

    monkeypatch.setattr(
        "zcu_tools.gui.app.measure.services.run.capture_software_provenance", provenance
    )
    session.state.set_context(
        replace(session.state.session_env, soc=MagicMock(), soccfg=MagicMock())
    )
    session.state.get_tab("tab").cfg.reset()
    inputs = GuardService(session.state, access=ExperimentAccess()).capture_run_inputs(
        "tab"
    )
    finished: list[RunFinishedPayload] = []

    def terminal(payload: RunFinishedPayload) -> None:
        finished.append(payload)

    subscription = session.bus.subscribe(RunFinishedPayload, terminal)
    try:
        token = run.start_run(
            inputs,
            plots=plots if plots is not None else Plots(NonPresentingHost()),
            origin=origin,
        )
        # The admitted offline run returns and publishes its terminal payload.
        qt_until(lambda: bool(finished), label="native acquisition terminal")
    finally:
        subscription.unsubscribe()
    assert len(finished) == 1
    assert not session.state.is_tab_busy("tab")
    return token, finished[0]


def test_run_without_cfg_records_acquired_evidence(
    native_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = native_session

    def acquire(
        cfg: SavingCfg, *, context: RunContext
    ) -> RunRecord[SavingCfg, SavingResult]:
        record = SavingAdapter.run(cfg, context=context)
        return RunRecord(cfg=None, result=record.result)

    session.state.get_tab("tab").adapter = Adapter(
        spec=SavingAdapter.spec,
        make_form=SavingAdapter.make_form,
        run=acquire,
        guide=None,
    )
    token, terminal = _acquire_to_terminal(session, monkeypatch)
    assert terminal.outcome == "finished"
    outcome = session.handles.known_outcome(token)
    assert outcome is not None and outcome.status == "finished"
    record = require_record(session.state.get_tab("tab").run)
    assert record.cfg is None
    metadata = RunMetadataContent(record.metadata)
    (event,) = session.entry.ledger.events()
    assert event.kind == "acquired" and event.origin == "gui"
    assert event.at == metadata.finished_at
    assert isinstance(event.payload, AcquiredPayload)
    assert event.payload.run_id == metadata.run_id
    assert event.payload.experiment == metadata.experiment
    assert event.payload.point == "p"
    assert event.payload.roles == dict(metadata.snapshot.roles)
    assert not (session.entry.database_path / "runs").exists()


@pytest.mark.parametrize("frontend", ["gui", "mcp"])
def test_native_run_without_save_records_acquired_at_its_historical_entry(
    native_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
    frontend: str,
    tmp_path: Path,
) -> None:
    session = native_session
    other = ResultEntry.create(
        "other", result_root=tmp_path / "Result", database_root=tmp_path / "Database"
    )
    other.new_point("q")
    session.context.install_entry(other)
    session.context.use_point("q")
    origin = GUI_ORIGIN if frontend == "gui" else CommandOrigin("mcp")
    token, terminal = _acquire_to_terminal(session, monkeypatch, origin=origin)
    assert terminal.outcome == "finished"
    outcome = session.handles.known_outcome(token)
    assert outcome is not None and outcome.status == "finished"
    tab = session.state.get_tab("tab")
    metadata = RunMetadataContent(require_record(tab.run).metadata)
    record = require_record(tab.run)
    assert record is not None and record.cfg is not None
    events = other.ledger.events()
    assert len(events) == 1
    event = events[0]
    assert event.kind == "acquired" and event.origin == frontend
    assert event.id == other.ledger.events()[0].id
    assert event.at == metadata.finished_at
    assert isinstance(event.payload, AcquiredPayload)
    assert event.payload.run_id == metadata.run_id
    assert event.payload.experiment == metadata.experiment
    assert event.payload.point == "q"
    assert event.payload.roles == dict(metadata.snapshot.roles)
    assert session.entry.ledger.events() == ()
    assert tab.run.confirmed_run_id is None
    assert not (other.database_path / "runs").exists()
    assert session.completions == []
    session.save()
    session.save()
    assert [event.kind for event in other.ledger.events()] == ["acquired"]
    assert [
        event.kind
        for event in RecordsLedger(tmp_path / "result" / "other" / "records").events()
    ] == ["saved", "saved"]


@pytest.fixture
def role_application(
    native_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    qapp: QApplication,
) -> Generator[tuple[State, AppServices, BaseEventBus]]:
    """Compose offline production services and restore registry/Qt owners."""
    before = registry_state()
    state = State(SessionEnv(parameters=None, soc=MagicMock(), soccfg=MagicMock()))
    bus = BaseEventBus()
    registry = Registry()
    registry.register("role_saving", RoleSavingAdapter)

    def unavailable_stem(context: SaveContext) -> str:
        raise ValueError("output planning persistently failed")

    registry.register(
        "unplanned",
        Adapter(
            spec=replace(AnalysisSavingAdapter.spec, save_stem=unavailable_stem),
            make_form=AnalysisSavingAdapter.make_form,
            run=AnalysisSavingAdapter.run,
            guide=None,
            analysis=AnalysisSavingAdapter.analysis,
            post_analysis=AnalysisSavingAdapter.post_analysis,
        ),
    )

    def provenance(*, context: RunContext) -> SoftwareProvenance:
        return native_session.metadata.provenance

    monkeypatch.setattr(
        "zcu_tools.gui.app.measure.services.run.capture_software_provenance", provenance
    )
    services = build_app_services(
        state=state,
        bus=bus,
        registry=registry,
        progress_transport=DirectProgressTransport(),
        resource_versions=state.version.snapshot,
        render_host=lambda: None,
        owner_scheduler=QtOwnerScheduler(),
        project_root=str(tmp_path),
    )
    try:
        register_fakes()
        installed = registry_state()
        services.session.entry_control.new_entry(EntryRequest("birth"))
        services.session.context.new_point(
            PointCreateRequest("p", "birth point", GUI_ORIGIN)
        )
        for name in ("Q1", "Q2"):
            services.session.context.add_component(
                name,
                "fake/drive/a",
                {"rate": 10.0},
                point=services.session.context.current_point_label(),
            )
        services.session.context.apply_aliases(
            {"driver": "Q1"},
            point=services.session.context.current_point_label(),
        )
        yield state, services, bus
        assert registry_state() == installed
    finally:
        for tab_id in tuple(state.list_tab_ids()):
            services.tab.close_tab(tab_id)
        assert services.background.quiesce()
        services.background.deleteLater()
        qapp.processEvents()
        restore_registry(before)


@pytest.mark.parametrize("frontend", ["gui", "mcp"])
@pytest.mark.parametrize("target", [None, "Q2"])
def test_run_save_retains_admission_source_after_global_entry_and_alias_changes(
    role_application: tuple[State, AppServices, BaseEventBus],
    frontend: str,
    target: str | None,
) -> None:
    state, services, bus = role_application
    tab_id = services.tab.new_tab("role_saving")
    tab = state.get_tab(tab_id)
    birth = capture_focus(services.session.context)
    birth_storage = birth.capture_storage()
    services.session.entry_control.new_entry(EntryRequest("acquisition"))
    services.session.context.new_point(
        PointCreateRequest("run-point", "Run source", GUI_ORIGIN)
    )
    for name in ("Q1", "Q2"):
        services.session.context.add_component(
            name,
            "fake/drive/a",
            {"rate": 20.0},
            point=services.session.context.current_point_label(),
        )
    services.session.context.apply_aliases(
        {"driver": "Q2" if target is None else "Q1", "custom": "Q1"},
        point=services.session.context.current_point_label(),
    )
    origin = GUI_ORIGIN if frontend == "gui" else CommandOrigin("mcp")
    finished: list[RunFinishedPayload] = []

    def terminal(payload: RunFinishedPayload) -> None:
        finished.append(payload)

    subscription = bus.subscribe(RunFinishedPayload, terminal)
    try:
        tab.cfg.reset(aliases=None if target is None else {"driver": target})
        services.run_analyze_control.start_run(tab_id, origin=origin)
        # The admitted role-bound run returns and publishes its terminal payload.
        qt_until(lambda: bool(finished), label="role acquisition terminal")
    finally:
        subscription.unsubscribe()
    assert len(finished) == 1 and finished[0].outcome == "finished"
    metadata, parameters = (
        RunMetadataContent(require_record(tab.run).metadata),
        tab.run.parameters,
    )
    assert parameters is not None
    storage = parameters.capture_storage()
    assert metadata.snapshot.roles == {"driver": "Q2", "custom": "Q1"}
    assert (metadata.snapshot.entry_name, metadata.snapshot.point) == (
        storage.entry_name,
        "run-point",
    )
    (acquired,) = storage.ledger.events()
    assert isinstance(acquired.payload, AcquiredPayload)
    assert acquired.payload.run_id == metadata.run_id
    planned = state.get_artifact_snapshots(tab_id)
    assert all(
        output.path.is_relative_to(storage.database_path)
        for section in planned
        for artifact in section.artifacts
        for member in artifact.members
        for output in member.outputs
    )
    services.session.context.set_parameter(require_target(parameters), "Q2.rate", 30.0)
    services.session.context.apply_aliases(
        {"driver": "Q1"},
        point=services.session.context.current_point_label(),
    )
    services.session.entry_control.new_entry(EntryRequest("later"))
    assert parameters.value("$driver.rate") == 20.0
    report = services.save_control.save_data(tab_id, origin=origin)
    assert all(output.status == "saved" for output in report.outputs)
    stored = load(
        next(
            output.output.path
            for output in report.outputs
            if output.output.format == "data_h5"
        )
    )
    parameter_snapshot = stored.docs["metadata"]["parameter_snapshot"]
    assert isinstance(parameter_snapshot, dict)
    assert "names" not in parameter_snapshot
    assert metadata_from_container(stored).snapshot == metadata.snapshot
    assert metadata_from_container(stored).run_id == acquired.payload.run_id
    assert [event.kind for event in storage.ledger.events()] == ["acquired", "saved"]
    assert not birth_storage.ledger.events()


@pytest.mark.parametrize("failure", [False, True])
def test_native_run_core_stop_returns_record_but_exception_does_not(
    native_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
    failure: bool,
) -> None:
    session = native_session
    original = SavingAdapter.run

    def acquire(
        cfg: SavingCfg,
        *,
        context: RunContext,
    ) -> RunRecord[SavingCfg, SavingResult]:
        if failure:
            raise RuntimeError("offline acquisition failed")
        record = original(cfg, context=context)
        context.scope.stop.set()
        return record

    session.state.get_tab("tab").adapter = Adapter(
        spec=SavingAdapter.spec,
        make_form=SavingAdapter.make_form,
        run=acquire,
        guide=None,
    )
    token, terminal = _acquire_to_terminal(session, monkeypatch)
    outcome = session.handles.known_outcome(token)
    assert outcome is not None
    events = session.entry.ledger.events()
    if failure:
        assert terminal.outcome == outcome.status == "failed"
        assert events == ()
        assert session.state.get_tab("tab").run.result is None
    else:
        assert terminal.outcome == outcome.status == "finished"
        metadata = RunMetadataContent(
            require_record(session.state.get_tab("tab").run).metadata
        )
        assert metadata.completion == "complete"
        assert len(events) == 1 and isinstance(events[0].payload, AcquiredPayload)
        assert events[0].payload.run_id == metadata.run_id
    assert not (session.entry.database_path / "runs").exists()


def _await_outcome(services: AppServices, token: int) -> OperationOutcome:
    qt_until(
        lambda: services.handles.known_outcome(token) is not None,
        label="terminal outcome",
    )
    outcome = services.handles.known_outcome(token)
    assert outcome is not None
    return outcome


def test_persistent_output_planning_failure_does_not_block_analysis(
    role_application: tuple[State, AppServices, BaseEventBus],
    native_session: NativeSaveSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    state, services, _ = role_application
    tab_id = services.tab.new_tab("unplanned")
    control = services.run_analyze_control
    run = control.start_run(tab_id, origin=GUI_ORIGIN)
    outcome = _await_outcome(services, run)
    assert outcome == OperationOutcome(
        "failed",
        "Measurement data was retained in this tab. Save it to keep it on disk. "
        "Cause: output planning persistently failed",
    )
    record = require_record(state.get_tab(tab_id).run)

    primary = control.analyze(tab_id, PaneParams(), run_operation_id=run)
    assert _await_outcome(services, primary).status == "finished"
    assert services.tab.get_tab_analyze_result(tab_id) == PaneSummary()
    post = control.start_post_analyze(tab_id, PaneParams(), operation_id=primary)
    assert _await_outcome(services, post).status == "finished"
    assert services.tab.get_tab_post_analyze_result(tab_id) == PostSummary()
    members = [
        member
        for section in state.get_artifact_snapshots(tab_id)
        for artifact in section.artifacts
        for member in artifact.members
    ]
    assert members and all(not member.outputs for member in members)
    assert (
        sum(
            entry.exc_info is not None
            and "output planning persistently failed" in str(entry.exc_info[1])
            for entry in caplog.records
        )
        == 3
    )

    with pytest.raises(ValueError, match="^output planning persistently failed$"):
        services.save.save_data(tab_id, origin=GUI_ORIGIN)
    native_session.save()
    with pytest.raises(ValueError, match="^output planning persistently failed$"):
        services.load.load_result(tab_id, str(native_session.native_data_path))
    assert require_record(state.get_tab(tab_id).run) is record


def test_non_planning_publication_failure_is_not_retried(
    native_session: NativeSaveSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = native_session
    original_publish = session.state.set_run_pane
    attempts: list[str] = []

    def refuse_result(
        tab_id: str, pane: RunPaneState, artifacts: ArtifactTracker
    ) -> RetiredPaneResources:
        if pane.result is not None:
            attempts.append(tab_id)
            raise OSError("publication failed")
        return original_publish(tab_id, pane, artifacts)

    # No public Run input can force the State publication port to fail.
    monkeypatch.setattr(session.state, "set_run_pane", refuse_result)
    token, terminal = _acquire_to_terminal(session, monkeypatch)
    assert terminal.outcome == "failed"
    assert terminal.error_message == "publication failed"
    assert session.handles.known_outcome(token) == OperationOutcome(
        "failed", "OSError('publication failed')"
    )
    assert attempts == ["tab"]
    assert session.state.get_tab("tab").run.result is None
    assert session.entry.ledger.events() == ()


class _FailingFinalDraw(NonPresentingHost):
    def __init__(self, *, fail_release: bool) -> None:
        self.fail_release = fail_release
        self.released: list[Figure] = []

    def refresh(self, figure: Figure, *, final: bool = False) -> None:
        if final:
            raise RuntimeError("final draw failed")

    def release(self, figure: Figure) -> None:
        self.released.append(figure)
        if self.fail_release:
            raise OSError("plot detach failed")


def _assert_saved_acquisition(session: NativeSaveSession, run_id: str) -> RunMetadata:
    saved = session.save()
    assert all(output.status == "saved" for output in saved.outputs)
    assert saved.run_id == run_id
    (data_path,) = (
        item.output.path for item in saved.outputs if item.output.path.name == "data.h5"
    )
    stored = load(data_path)
    metadata = metadata_from_container(stored)
    assert metadata.run_id == run_id
    np.testing.assert_array_equal(stored.vars["data"].values, [1 + 2j, 3 - 4j, 5 + 6j])
    return metadata


def _retained_failed_acquisition(
    session: NativeSaveSession, token: int, terminal: RunFinishedPayload
) -> tuple[str, str]:
    assert terminal.outcome == "failed"
    pane = session.state.get_tab("tab").run
    assert pane.source_operation_id == token
    run_id = RunMetadataContent(require_record(pane).metadata).run_id
    assert run_id != session.metadata.run_id
    outcome = session.handles.known_outcome(token)
    assert outcome is not None and outcome.status == "failed"
    assert terminal.error_message == outcome.error
    assert outcome.error is not None and outcome.error.startswith(
        "Measurement data was retained in this tab. Save it to keep it on disk. Cause: "
    )
    return run_id, outcome.error


@pytest.mark.parametrize("fail_release", [False, True])
def test_native_run_final_draw_failure_preserves_acquisition(
    native_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fail_release: bool,
) -> None:
    session = native_session
    host = _FailingFinalDraw(fail_release=fail_release)

    def acquire(
        cfg: SavingCfg, *, context: RunContext
    ) -> RunRecord[SavingCfg, SavingResult]:
        figure, _ = context.plots.subplots(num="measurement")
        figure.show()
        return SavingAdapter.run(cfg, context=context)

    session.state.get_tab("tab").adapter = Adapter(
        spec=SavingAdapter.spec,
        make_form=SavingAdapter.make_form,
        run=acquire,
        guide=None,
    )
    token, terminal = _acquire_to_terminal(session, monkeypatch, plots=Plots(host))
    run_id, message = _retained_failed_acquisition(session, token, terminal)
    assert "final draw failed" in message and "plot detach failed" not in message
    assert len(host.released) == 1
    assert "RuntimeError: final draw failed" in caplog.text
    if fail_release:
        assert "OSError: plot detach failed" in caplog.text
    (acquired,) = session.entry.ledger.events()
    assert acquired.kind == "acquired" and isinstance(acquired.payload, AcquiredPayload)
    assert acquired.payload.run_id == run_id
    assert session.native_data_path.name == "data.h5"
    assert not (session.entry.database_path / "runs").exists()
    _assert_saved_acquisition(session, run_id)


def test_native_run_planning_failure_leaves_outputs_unplanned_until_save(
    native_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = native_session
    plans: list[SaveContext] = []

    def save_stem(context: SaveContext) -> str:
        plans.append(context)
        if len(plans) == 1:
            raise ValueError("output planning failed")
        return SavingAdapter.save_stem(context)

    session.state.get_tab("tab").adapter = Adapter(
        spec=replace(SavingAdapter.spec, save_stem=save_stem),
        make_form=SavingAdapter.make_form,
        run=SavingAdapter.run,
        guide=None,
    )
    token, terminal = _acquire_to_terminal(session, monkeypatch)
    run_id, message = _retained_failed_acquisition(session, token, terminal)
    assert "output planning failed" in message
    assert "ValueError: output planning failed" in caplog.text
    sections = session.state.get_artifact_snapshots("tab")
    assert sections[0].artifacts[0].members[0].outputs == ()
    (acquired,) = session.entry.ledger.events()
    assert acquired.kind == "acquired" and isinstance(acquired.payload, AcquiredPayload)
    assert acquired.payload.run_id == run_id
    assert not (session.entry.database_path / "runs").exists()
    assert [plan.run_id for plan in plans] == [run_id]
    _assert_saved_acquisition(session, run_id)
    assert [plan.run_id for plan in plans] == [run_id, run_id]


def test_native_run_ledger_failure_is_visible_and_retains_result_for_save(
    native_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = native_session
    blocked = session.entry.result_path / "records" / "ledger.jsonl"
    blocked.mkdir()
    token, terminal = _acquire_to_terminal(session, monkeypatch)
    assert terminal.outcome == "failed" and terminal.error_message
    assert str(blocked) in terminal.error_message
    outcome = session.handles.known_outcome(token)
    assert outcome is not None and outcome.status == "failed"
    logged_error = next(
        record.exc_info[1]
        for record in caplog.records
        if record.name == "zcu_tools.gui.app.measure.services.run"
        and record.levelno >= logging.ERROR
        and record.exc_info is not None
    )
    assert terminal.error_message == outcome.error
    assert outcome.error is not None
    assert (
        "Measurement data was retained in this tab. Save it to keep it on disk."
        in outcome.error
    )
    assert str(logged_error) in outcome.error
    tab = session.state.get_tab("tab")
    metadata = RunMetadataContent(require_record(tab.run).metadata)
    assert tab.run.source_operation_id == token
    assert tab.run.confirmed_run_id is None
    assert not (session.entry.database_path / "runs").exists()
    blocked.rmdir()
    stored = _assert_saved_acquisition(session, metadata.run_id)
    assert stored.started_at == metadata.started_at
    assert stored.finished_at == metadata.finished_at
    assert [event.kind for event in session.entry.ledger.events()] == ["saved"]


def test_native_run_without_storage_reports_missing_acquired_destination(
    native_session: NativeSaveSession,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = native_session
    captured = session.state.session_env.parameters
    assert captured is not None
    session.state.set_context(
        replace(
            session.state.session_env,
            parameters=DocumentSetCapture(
                point=captured.document(),
                library=captured.library,
                target=captured.target,
            ),
        )
    )
    token, terminal = _acquire_to_terminal(session, monkeypatch)
    assert terminal.outcome == "finished"
    outcome = session.handles.known_outcome(token)
    assert outcome is not None and outcome.status == "finished"
    assert session.state.get_tab("tab").run.result is not None
    assert require_record(session.state.get_tab("tab").run).metadata == {}
    assert session.entry.ledger.events() == ()
    assert any(
        record.name == "zcu_tools.gui.app.measure.services.run"
        and record.levelno >= logging.WARNING
        for record in caplog.records
    )
