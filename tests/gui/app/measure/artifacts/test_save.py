"""Synchronous native Save through real state, writers and ledger."""

import json
import shutil
import threading
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import h5py
import numpy as np
import pytest
from matplotlib.figure import Figure
from qtpy.QtWidgets import QApplication
from zcu_tools.datafile import load
from zcu_tools.experiment import RunRecord
from zcu_tools.experiment.native_persistence import metadata_from_container
from zcu_tools.gui.app.measure.adapter import Adapter, SessionEnv
from zcu_tools.gui.app.measure.artifacts import ArtifactSnapshot, SaveStatus
from zcu_tools.gui.app.measure.catalog import ExperimentAccess
from zcu_tools.gui.app.measure.controller import Controller, DiagnosticSink
from zcu_tools.gui.app.measure.events.completion import SaveArtifactsFinishedPayload
from zcu_tools.gui.app.measure.events.tab import (
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.app.measure.services.guard import GuardService
from zcu_tools.gui.app.measure.services.load import LoadService
from zcu_tools.gui.app.measure.services.pane_commit import (
    commit_analysis,
    commit_post_analysis,
    commit_run,
)
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RunPaneState,
    State,
)
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.context_types import CommandOrigin
from zcu_tools.resources.entry import (
    AnalyzedPayload,
    LedgerEvent,
    ResultEntry,
    SavedPayload,
)

from tests.experiment._saving_support import SavingCfg, SavingCore, SavingResult
from tests.gui.app.measure._native_save_support import (
    GUI_ORIGIN,
    NativeSaveSession,
    PaneParams,
    PaneSummary,
    PostSummary,
    declare_panes,
)
from tests.gui.app.measure._record_support import require_record
from tests.gui.app.measure.services._native_acquisition_support import RoleSavingAdapter
from tests.gui.app.measure.services._run_support import make_plots, make_run_service
from tests.program._profiles import load_soccfg


def statuses(session: NativeSaveSession) -> dict[str, SaveStatus]:
    return {
        item.name: item.status for item in session.state.get_artifact_snapshots("tab")
    }


def files_under(root: Path) -> set[Path]:
    return {path for path in root.rglob("*") if path.is_file()}


def block_labber(session: NativeSaveSession) -> None:
    """Put a file where the Labber folder goes, so only that output fails."""
    session.entry.database_path.mkdir(parents=True, exist_ok=True)
    (session.entry.database_path / "Labber").write_text("not a directory")


def commit_record(
    session: NativeSaveSession, record: RunRecord[SavingCfg, SavingResult]
) -> None:
    """Publish record as the tab's Run, at the same place."""
    current = session.state.get_tab("tab").run
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=record,
            storage=current.storage,
            parameters=current.parameters,
            layout=current.layout,
        ),
    )


def test_save_all_rewrites_one_copy_at_the_previewed_paths(
    native_session: NativeSaveSession, tmp_path: Path
) -> None:
    session = native_session
    declare_panes(session)
    require_record(session.state.get_tab("tab").run).metadata["author_notes"] = {
        "quality": [1, None]
    }
    previewed = {
        file.path
        for item in session.state.get_artifact_snapshots("tab")
        for file in item.files
    }
    name = f"saving_{session.metadata.run_id}"
    assert session.state.get_tab("tab").run.confirmed_run_id is None
    mcp = CommandOrigin("mcp")
    for origin, note in (
        (GUI_ORIGIN, "first"),
        (mcp, "second"),
        (GUI_ORIGIN, "second"),
    ):
        report = session.control.save_artifacts("tab", comment=note, origin=origin)
        assert {item.path for item in report.outputs} == previewed
        assert all(item.status == "saved" for item in report.outputs)

    assert session.state.get_tab("tab").run.confirmed_run_id == session.metadata.run_id
    assert set(statuses(session).values()) == {SaveStatus.SAVED}
    assert previewed <= files_under(tmp_path)
    [native] = tmp_path.rglob("*.h5")
    [labber] = tmp_path.rglob("*.hdf5")
    assert native == session.entry.database_path / "runs" / name / "data.h5"
    assert labber.name == f"{name}.hdf5"
    stored = load(native)
    assert stored.docs["metadata"]["author_notes"] == {"quality": [1, None]}
    assert metadata_from_container(stored).snapshot == session.metadata.snapshot
    np.testing.assert_array_equal(
        stored.vars["signal"].values, [1 + 2j, 3 - 4j, 5 + 6j]
    )
    with h5py.File(labber) as log:
        # The Run started at 2026-10-08T00:00Z; a later Save does not move the date.
        assert float(np.asarray(log.attrs["creation_time"])) == 1791417600
        assert "second" in str(log.attrs["comment"])
        assert "first" not in str(log.attrs["comment"])
    events = session.entry.ledger.events()
    assert [event.origin for event in events] == ["gui", "mcp", "gui"]
    for event in events:
        assert isinstance(event.payload, SavedPayload)
        assert {item.path for item in event.payload.outputs} == set(map(str, previewed))


def test_analysis_files_hold_the_inputs_of_the_saved_result(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    declare_panes(session)
    session.state.update_tab_analyze_param_instance("tab", PaneParams(99.0))
    report = session.save_artifacts("analysis")
    assert [item.path.name for item in report.outputs] == [
        "analysis_results_fit.png",
        "analysis_results_residual.png",
        "analysis.json",
    ]
    document = json.loads(report.outputs[-1].path.read_text())
    assert document["parameters"] == {"gain": 2.0}
    assert document["summary"] == {"mean": 3.0}
    assert statuses(session) == {
        "data": SaveStatus.NOT_SAVED,
        "analysis": SaveStatus.SAVED,
        "post_analysis": SaveStatus.NOT_SAVED,
    }
    assert not session.native_data_path.exists()


def test_measured_runs_save_where_the_tab_opened_under_their_own_names(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    state, tab = session.state, session.state.get_tab("tab")
    tab.adapter = Adapter(
        spec=replace(tab.adapter.spec, save_stem=lambda context: "mux.t1_custom"),
        make_form=tab.adapter.make_form,
        run=tab.adapter.run,
        guide=None,
    )
    other = ResultEntry.create(
        "other",
        result_root=session.entry.result_path.parent,
        database_root=session.entry.database_path.parent,
    )
    other.new_point("q")
    session.context.install_entry(other)
    session.context.use_point("q")
    state.set_context(replace(state.session_env, soc=MagicMock(), soccfg=load_soccfg()))
    service, _gate, background, _handles = make_run_service(state)
    for _ in range(2):
        inputs = GuardService(state, access=ExperimentAccess()).capture_run_inputs(
            "tab"
        )
        service.start_run(inputs, plots=make_plots())
        background.run_work()
        assert all(item.status == "saved" for item in session.save().outputs)

    paths = sorted(session.entry.database_path.rglob("data.h5"))
    runs = [metadata_from_container(load(path)) for path in paths]
    assert [path.parent.name for path in paths] == [
        f"mux.t1_custom_{run.run_id}" for run in runs
    ]
    assert len({run.run_id for run in runs}) == 2
    assert {run.snapshot.point for run in runs} == {"p"}
    assert len(list(session.entry.database_path.rglob("*.hdf5"))) == 2
    assert other.ledger.events() == ()


def test_opened_copy_keeps_its_data_and_saves_analysis_beside_it(
    native_session: NativeSaveSession, tmp_path: Path
) -> None:
    session = native_session
    session.control.save_artifacts("tab", comment="cooldown 7", origin=GUI_ORIGIN)
    copy = tmp_path / "Downloads" / "data.h5"
    copy.parent.mkdir()
    shutil.copy(session.native_data_path, copy)
    before, content = files_under(tmp_path), copy.read_bytes()
    LoadService(session.state).load_result("tab", str(copy))

    assert session.state.get_tab("tab").run.comment == "cooldown 7"
    assert statuses(session) == {}
    with pytest.raises(FailedPreconditionError, match="nothing to save"):
        session.save_artifacts()
    declare_panes(session, ("fit",))
    with pytest.raises(FailedPreconditionError, match="read-only"):
        session.control.save_artifacts("tab", comment="edited", origin=GUI_ORIGIN)
    with pytest.raises(FailedPreconditionError, match="read-only"):
        session.control.set_comment("tab", "edited")
    assert session.state.get_tab("tab").run.comment == "cooldown 7"
    session.save_artifacts()

    assert {
        str(path.relative_to(copy.parent)) for path in files_under(tmp_path) - before
    } == {
        "figures/analysis_results_fit.png",
        "analysis/analysis.json",
        "analysis/post_analysis.json",
    }
    assert copy.read_bytes() == content
    assert len(session.entry.ledger.events()) == 1


def test_new_run_starts_with_an_empty_comment(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    session.save()
    commit_run(session.state, "tab", RunPaneState())
    assert session.state.get_tab("tab").run.comment == ""
    assert session.state.get_tab("tab").run.confirmed_run_id is None


@pytest.mark.parametrize("failure", ["missing_cfg", "invalid_shape"])
def test_unwritable_data_is_reported_and_saves_other_artifacts(
    native_session: NativeSaveSession, failure: str
) -> None:
    session = native_session
    cfg = SavingCfg()
    result = SavingCore().run(cfg, context=None)
    metadata = session.metadata.model_dump(mode="json")
    if failure == "invalid_shape":
        result.signal = result.signal[:1]
    commit_record(
        session, RunRecord(None if failure == "missing_cfg" else cfg, result, metadata)
    )
    declare_panes(session)
    report = session.save_artifacts()
    data = [item for item in report.outputs if item.artifact == "data"]
    other = [item for item in report.outputs if item.artifact != "data"]
    assert len(data) == 2 and len(other) == 4
    assert all(item.status == "failed" and item.error for item in data)
    assert all(not item.path.exists() for item in data)
    assert all(item.status == "saved" and item.path.is_file() for item in other)
    assert session.completions[-1].report == report
    assert session.entry.ledger.events()[-1].kind == "saved"


def test_save_appends_saved_event_after_transplanted_foreign_history(
    native_session: NativeSaveSession, tmp_path: Path
) -> None:
    session = native_session
    foreign = ResultEntry.create(
        "foreign", result_root=tmp_path / "source", database_root=tmp_path / "db"
    )
    foreign.ledger.append(
        LedgerEvent(
            id=str(uuid4()),
            kind="analyzed",
            at="2026-10-06T02:00:00Z",
            origin="notebook",
            payload=AnalyzedPayload(analysis_kind="prior-fit", run_ids=(), summary={}),
        )
    )
    history = foreign.ledger.events()
    session.entry.ledger.source_path.write_bytes(
        foreign.ledger.source_path.read_bytes()
    )
    session.save()
    saved = session.entry.ledger.events()[-1]
    assert saved.kind == "saved"
    assert session.entry.ledger.events() == (*history, saved)


@pytest.mark.parametrize("rejection", ["metadata", "busy", "no_run_result", "unknown"])
def test_refused_save_changes_nothing(
    native_session: NativeSaveSession, rejection: str
) -> None:
    session = native_session
    session.control.set_comment("tab", "retained")
    tab, names, error = "tab", None, FailedPreconditionError
    if rejection == "metadata":
        require_record(session.state.get_tab("tab").run).metadata["completion"] = "bad"
        error = ValueError
    elif rejection == "busy":
        session.state.set_tab_analyzing("tab", analyzing=True)
    elif rejection == "no_run_result":
        commit_run(session.state, "tab", RunPaneState(comment="retained"))
    else:
        names = ("data", "fit")
    before = session.state.get_artifact_snapshots("tab")
    with pytest.raises(error) as caught:
        session.control.save_artifacts(
            tab, names, comment="rejected", origin=GUI_ORIGIN
        )
    if rejection == "no_run_result":
        assert isinstance(caught.value, FailedPreconditionError)
        assert caught.value.reason_code == "no_run_result"
    assert session.state.get_tab("tab").run.comment == "retained"
    assert session.state.get_artifact_snapshots("tab") == before
    assert session.completions == []
    assert session.entry.ledger.events() == ()
    assert not session.entry.database_path.exists()


def test_save_unknown_tab_preserves_precondition_error(
    native_session: NativeSaveSession,
) -> None:
    with pytest.raises(FailedPreconditionError) as caught:
        native_session.control.save_artifacts("missing", origin=GUI_ORIGIN)
    assert str(caught.value) == "Unknown tab: 'missing'"
    assert caught.value.reason_code == "unknown_tab"


@pytest.mark.parametrize("output_failure", [False, True])
def test_save_events_observe_committed_state_and_complete_report(
    native_session: NativeSaveSession, output_failure: bool
) -> None:
    session = native_session
    declare_panes(session)
    if output_failure:
        block_labber(session)
    seen: list[tuple[object, tuple[ArtifactSnapshot, ...], str]] = []

    def observe(
        payload: SaveArtifactsFinishedPayload | TabInteractionChangedPayload,
    ) -> None:
        tab = session.state.get_tab("tab")
        shown = session.state.get_artifact_snapshots("tab")
        seen.append((payload, shown, tab.run.comment))

    subscriptions = [
        session.bus.subscribe(SaveArtifactsFinishedPayload, observe),
        session.bus.subscribe(TabInteractionChangedPayload, observe),
    ]
    try:
        report = session.control.save_artifacts(
            "tab", comment="committed", origin=GUI_ORIGIN
        )
    finally:
        for subscription in subscriptions:
            subscription.unsubscribe()

    committed = session.state.get_artifact_snapshots("tab")
    assert all(item[1:] == (committed, "committed") for item in seen)
    [fact] = [
        item[0] for item in seen if isinstance(item[0], TabInteractionChangedPayload)
    ]
    [done] = [
        item[0] for item in seen if isinstance(item[0], SaveArtifactsFinishedPayload)
    ]
    assert fact.tab_id == done.tab_id == "tab"
    assert done.report == report
    failed = [item for item in report.outputs if item.status == "failed"]
    if output_failure:
        assert fact.fact is TabInteractionFact.SAVE_FAILED
        [item] = failed
        assert item.error and done.error == f"{item.path}: {item.error}"
        assert statuses(session)["data"] is SaveStatus.PARTIALLY_SAVED
    else:
        assert fact.fact is TabInteractionFact.SAVE_SUCCEEDED
        assert failed == [] and done.error is None


@pytest.fixture
def role_controller(
    tmp_path: Path, qapp: QApplication
) -> Generator[tuple[Controller, BaseEventBus]]:
    """Compose the real diagnostic owner without hardware or mutable registries."""
    bus = BaseEventBus()
    registry = Registry()
    registry.register("role_saving", RoleSavingAdapter)
    controller = Controller(
        state=State(SessionEnv(parameters=None, soc=None, soccfg=None)),
        registry=registry,
        view=None,
        bus=bus,
        project_root=str(tmp_path),
    )
    try:
        yield controller, bus
    finally:
        controller.close()
        qapp.processEvents()


@pytest.mark.parametrize("output_failure", [False, True])
def test_controller_projects_native_save_completion_to_diagnostic_sinks(
    native_session: NativeSaveSession,
    role_controller: tuple[Controller, BaseEventBus],
    output_failure: bool,
) -> None:
    session = native_session
    declare_panes(session)
    if output_failure:
        block_labber(session)
    report = session.save_artifacts()
    controller, bus = role_controller
    sink = MagicMock(spec=DiagnosticSink)
    controller.add_diagnostic_sink(sink)
    try:
        bus.emit(session.completions[-1])
    finally:
        controller.remove_diagnostic_sink(sink)

    diagnostics = [call.args for call in sink.notify_diagnostic.call_args_list]
    # Every completion gives one summary line; failures add the full detail.
    expected_severities = ["info", "error"] if output_failure else ["info"]
    assert [item[0] for item in diagnostics] == expected_severities
    summary = diagnostics[0][2]
    assert report.run_id in summary
    assert f"{len(report.outputs)} files" in summary
    if output_failure:
        assert all(
            item.error in diagnostics[1][2]
            for item in report.outputs
            if item.error is not None
        )


def test_failed_resave_shows_not_saved_and_keeps_the_run_identity(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    declare_panes(session, ())
    session.save()
    session.control.set_comment("tab", "changed")
    assert statuses(session)["data"] is SaveStatus.UNSAVED_CHANGES
    shutil.rmtree(session.entry.database_path)
    session.entry.database_path.write_text("in the way")
    report = session.save_artifacts("data")

    assert [item.status for item in report.outputs] == ["failed", "failed"]
    assert statuses(session) == {
        "data": SaveStatus.NOT_SAVED,
        "analysis": SaveStatus.SAVED,
        "post_analysis": SaveStatus.SAVED,
    }
    assert session.state.get_tab("tab").run.confirmed_run_id == report.run_id


def test_first_save_that_writes_nothing_does_not_confirm_the_run(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    session.entry.database_path.parent.mkdir(parents=True, exist_ok=True)
    session.entry.database_path.write_text("in the way")
    assert {item.status for item in session.save().outputs} == {"failed"}
    assert session.state.get_tab("tab").run.confirmed_run_id is None


def test_one_figure_failure_is_isolated_and_all_writing_stays_on_the_owner(
    native_session: NativeSaveSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = native_session
    plots = declare_panes(session)
    threads: list[int] = []
    render = Figure.savefig

    def encode(figure: Figure, *args, **kwargs) -> None:
        threads.append(threading.get_ident())
        if figure is plots["fit"]:
            raise RuntimeError("encoder failed")
        render(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", encode)
    report = session.save_artifacts()
    [failed] = [item for item in report.outputs if item.status == "failed"]
    assert failed.path.name == "analysis_results_fit.png"
    assert "encoder failed" in (failed.error or "")
    assert threads == [threading.get_ident()] * 2
    assert statuses(session) == {
        "data": SaveStatus.SAVED,
        "analysis": SaveStatus.PARTIALLY_SAVED,
        "post_analysis": SaveStatus.SAVED,
    }
    assert len(session.entry.ledger.events()) == 1


def test_unsupported_analysis_field_fails_only_its_json(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    commit_analysis(
        session.state,
        "tab",
        AnalysisPaneState(
            result={"unsupported": object()}, plots=None, params=PaneParams()
        ),
    )
    native, labber, document = session.save_artifacts().outputs
    assert native.status == labber.status == "saved"
    assert document.status == "failed"
    assert document.error and "summary.unsupported" in document.error


def test_new_analysis_replaces_only_the_analysis_artifacts(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    declare_panes(session)
    session.save_artifacts()
    commit_post_analysis(
        session.state,
        "tab",
        PostAnalysisPaneState(
            result=PostSummary(0.8), plots=None, params=PaneParams(5.0)
        ),
    )
    assert statuses(session) == {
        "data": SaveStatus.SAVED,
        "analysis": SaveStatus.SAVED,
        "post_analysis": SaveStatus.NOT_SAVED,
    }
    commit_analysis(
        session.state,
        "tab",
        AnalysisPaneState(result=PaneSummary(7.0), plots=None, params=PaneParams(8.0)),
    )
    assert statuses(session) == {
        "data": SaveStatus.SAVED,
        "analysis": SaveStatus.NOT_SAVED,
    }
    commit_run(session.state, "tab", RunPaneState())
    assert statuses(session) == {}


def test_ledger_failure_reports_no_success(
    native_session: NativeSaveSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = native_session
    declare_panes(session, ())

    def fail_ledger(*args: object, **kwargs: object) -> None:
        raise OSError("ledger denied")

    monkeypatch.setattr(type(session.entry.ledger), "append", fail_ledger)
    with pytest.raises(OSError, match="ledger denied"):
        session.save_artifacts()
    assert session.native_data_path.is_file()
    assert session.completions == []
    assert set(statuses(session).values()) == {SaveStatus.UNSAVED_CHANGES}
