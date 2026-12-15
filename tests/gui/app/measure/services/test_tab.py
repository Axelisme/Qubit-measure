from __future__ import annotations

from collections.abc import Generator
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from matplotlib.figure import Figure
from qtpy.QtWidgets import QApplication
from zcu_tools.experiment.artifacts import ArtifactRef, SaveReport
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    ContextReadiness,
    SessionEnv,
)
from zcu_tools.gui.app.measure.artifacts import (
    SaveStatus,
)
from zcu_tools.gui.app.measure.services.pane_commit import (
    commit_analysis,
    commit_post_analysis,
    commit_run,
)
from zcu_tools.gui.app.measure.services.ports import TabSnapshot
from zcu_tools.gui.app.measure.services.tab import TabService
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RunPaneState,
    SavePaneState,
    Session,
    State,
)
from zcu_tools.gui.app.measure.writeback import (
    ParameterWriteback,
    WritebackService,
)
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.plotting.plots import NonPresentingHost, Plots
from zcu_tools.resources.entry import JsonObject
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui.app.measure._cfg_fakes import (
    parameter_capture,
)
from tests.gui.app.measure._form_fakes import form_resources, form_sources
from tests.gui.app.measure._native_save_support import (
    GUI_ORIGIN,
    NativeSaveSession,
    native_save_session,
)
from tests.gui.app.measure._record_support import require_record


@pytest.mark.parametrize(
    ("metadata", "expected_run_id"),
    [
        ({}, None),
        ({"device_snapshot": {}}, None),
        ({"run_id": "20261101T000000Z-abc123"}, "20261101T000000Z-abc123"),
        (
            {"run_id": "20261101T000000Z-abc123", "completion": "unused-invalid"},
            "20261101T000000Z-abc123",
        ),
    ],
)
def test_tab_snapshot_is_single_pure_render_model(
    metadata: JsonObject, expected_run_id: str | None
) -> None:
    state = State(
        SessionEnv(
            parameters=parameter_capture(),
            soc=MagicMock(),
            soccfg=MagicMock(),
            readiness=ContextReadiness.POINT,
        )
    )
    analyze_params = object()
    state.add_tab(
        "tab",
        Session(
            adapter_name="fake",
            adapter=MagicMock(),
            cfg=MagicMock(),
            run=RunPaneState(result=RunRecord(None, object(), metadata=metadata)),
            analysis=AnalysisPaneState(result=MagicMock(), params=analyze_params),
            save=SavePaneState(comment="draft note"),
        ),
    )
    # TabService's render model reads State and each pane's draft directly.
    # Readiness / save paths come off State's aggregates, not sibling
    # app-services. The registry is unused by get_snapshot.
    service = TabService(
        state,
        MagicMock(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=MagicMock(),
    )

    snapshot = service.get_snapshot("tab")

    assert snapshot.tab_id == "tab"
    assert snapshot.run is not None
    assert snapshot.run.acquisition_run_id == expected_run_id
    assert snapshot.interaction is not None  # render path fills every live field
    assert snapshot.interaction.has_run_result is True
    assert snapshot.interaction.has_active_context is True  # ctx.readiness=ACTIVE
    assert snapshot.analysis is not None
    assert snapshot.analysis.params is analyze_params
    assert snapshot.save is not None
    assert asdict(snapshot.save)["comment"] == "draft note"
    assert state.get_tab("tab").analysis.params is analyze_params


def test_removing_a_tab_only_forgets_its_own_versions() -> None:
    state = _active_state()
    first = "experiment-aabbccdd"
    sibling = "experiment-aabbccdd-extra-eeff0011"
    for tab_id in (first, sibling):
        state.add_tab(
            tab_id,
            Session(adapter_name="fake", adapter=MagicMock(), cfg=MagicMock()),
        )
        state.update_tab_comment(tab_id, "draft")

    state.remove_tab(first)

    assert state.version.get(f"tab:{first}") == 0
    assert state.version.get(f"tab:{first}:save") == 0
    assert state.version.get(f"tab:{sibling}") == 1
    assert state.version.get(f"tab:{sibling}:save") == 1


@pytest.mark.parametrize("publication", ["absent", "numeric", "figures_only", "empty"])
@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_snapshot_projects_analysis_presence(publication: str, stage: str) -> None:
    """Presence survives missing numeric data and an empty published collection."""
    state = _active_state()
    state.add_tab(
        "tab",
        Session(
            adapter_name="fake",
            adapter=MagicMock(),
            cfg=MagicMock(),
            analysis=AnalysisPaneState(
                result=object() if stage == "post_analysis" else None
            ),
        ),
    )
    plots = None
    if publication in ("figures_only", "empty"):
        plots = Plots(NonPresentingHost())
        if publication == "figures_only":
            plots.subplots(num="fit")
        plots.finish()
    result = object() if publication == "numeric" else None
    if publication != "absent":
        if stage == "analysis":
            commit_analysis(state, "tab", AnalysisPaneState(result=result, plots=plots))
        else:
            commit_post_analysis(
                state, "tab", PostAnalysisPaneState(result=result, plots=plots)
            )
    service = TabService(
        state,
        MagicMock(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=MagicMock(),
    )

    snapshot = service.get_snapshot("tab")

    pane = snapshot.analysis if stage == "analysis" else snapshot.post_analysis
    assert pane is not None
    assert pane.has_result is (publication != "absent")
    assert pane.result is result
    assert pane.figures is plots


def _writeback_factory() -> WritebackService:
    context = ContextService(
        SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
        BaseEventBus(),
        bind_assets=ArbWaveformDatabase.info_at,
    )
    return WritebackService(context, arb_names=lambda: ())


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
@pytest.mark.parametrize("closed", [False, True])
def test_snapshot_rejects_foreign_draft(stage: str, closed: bool) -> None:
    state = _active_state()
    local, other = _writeback_factory(), _writeback_factory()
    foreign = other.create_draft(
        [ParameterWriteback("general.ext.a", "foreign", proposed_value=9)],
        parameters=None,
        experiment_name="synthetic",
    )
    state.add_tab(
        "tab", Session(adapter_name="synthetic", adapter=MagicMock(), cfg=MagicMock())
    )
    if closed:
        foreign.teardown()
    getattr(state.get_tab("tab"), stage).writeback_draft = foreign
    tabs = TabService(
        state,
        MagicMock(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=local,
    )
    with pytest.raises(InvalidInputError, match="unknown writeback draft"):
        tabs.get_snapshot("tab")


def test_snapshot_projects_empty_writeback_draft_existence() -> None:
    state = _active_state()
    factory = _writeback_factory()
    draft = factory.create_draft([], parameters=None, experiment_name="fake")
    state.add_tab(
        "tab",
        Session(
            adapter_name="fake",
            adapter=MagicMock(),
            cfg=MagicMock(),
            analysis=AnalysisPaneState(writeback_draft=draft),
        ),
    )
    snapshot = TabService(
        state,
        MagicMock(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=factory,
    ).get_snapshot("tab")

    assert snapshot.analysis is not None
    assert snapshot.analysis.has_writeback_draft is True
    assert snapshot.analysis.writeback_items == ()


def test_snapshot_rejects_closed_owned_draft() -> None:
    state = _active_state()
    factory = _writeback_factory()
    draft = factory.create_draft([], parameters=None, experiment_name="synthetic")
    draft.teardown()
    state.add_tab(
        "tab",
        Session(
            adapter_name="fake",
            adapter=MagicMock(),
            cfg=MagicMock(),
            analysis=AnalysisPaneState(writeback_draft=draft),
        ),
    )
    with pytest.raises(FailedPreconditionError, match="torn down"):
        TabService(
            state,
            MagicMock(),
            form_resources(state),
            form_sources=lambda aliases: form_sources(state, aliases),
            writeback=factory,
        ).get_snapshot("tab")


def test_snapshot_projects_running_owner_without_session_run_flag() -> None:
    state = _active_state()
    for tab_id in ("running", "idle"):
        state.add_tab(
            tab_id,
            Session(
                adapter_name="fake",
                adapter=MagicMock(),
                cfg=MagicMock(),
            ),
        )
    state.set_tab_running("running", running=True)
    service = TabService(
        state,
        MagicMock(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=MagicMock(),
    )

    running = service.get_snapshot("running").interaction
    idle = service.get_snapshot("idle").interaction

    assert running is not None
    assert running.is_running is True
    assert running.global_run_active is False
    assert idle is not None
    assert idle.is_running is False
    assert idle.global_run_active is True


def _active_state() -> State:
    return State(
        SessionEnv(
            parameters=parameter_capture(),
            soc=MagicMock(),
            soccfg=MagicMock(),
            readiness=ContextReadiness.POINT,
        )
    )


def test_snapshot_carries_post_analyze_fields() -> None:
    state = _active_state()
    post_params = object()
    post_fig = Figure()
    post_plots = Plots(NonPresentingHost())
    post_plots.adopt("fit", post_fig)
    post_plots.finish()
    state.add_tab(
        "tab",
        Session(
            adapter_name="ge",
            adapter=MagicMock(),
            cfg=MagicMock(),
            run=RunPaneState(result=RunRecord(None, object())),
            analysis=AnalysisPaneState(result=MagicMock()),
            post_analysis=PostAnalysisPaneState(
                result=MagicMock(),
                params=post_params,
                plots=post_plots,
            ),
        ),
    )
    service = TabService(
        state,
        MagicMock(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=MagicMock(),
    )

    snapshot = service.get_snapshot("tab")

    assert snapshot.post_analysis is not None
    assert snapshot.post_analysis.params is post_params
    assert snapshot.post_analysis.figures is not None
    assert snapshot.post_analysis.figures is post_plots
    assert snapshot.post_analysis.figures["fit"] is post_fig
    assert snapshot.post_analysis.result is not None


def test_initialize_post_analyze_params_seeds_from_primary_result() -> None:
    state = _active_state()
    adapter = MagicMock()
    built = object()
    adapter.get_post_analyze_params.return_value = built
    state.add_tab(
        "tab",
        Session(
            adapter_name="ge",
            adapter=adapter,
            cfg=MagicMock(),
            run=RunPaneState(result=RunRecord(None, object())),
            analysis=AnalysisPaneState(result=MagicMock()),  # primary result present
        ),
    )
    service = TabService(
        state,
        MagicMock(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=MagicMock(),
    )

    out = service.initialize_tab_post_analyze_params("tab")

    assert out is built
    assert state.get_tab("tab").post_analysis.params is built


def test_initialize_post_analyze_params_fast_fails_without_primary_result() -> None:
    import pytest

    state = _active_state()
    state.add_tab(
        "tab",
        Session(
            adapter_name="ge",
            adapter=MagicMock(),
            cfg=MagicMock(),
            run=RunPaneState(result=RunRecord(None, object())),
            analysis=AnalysisPaneState(result=None),  # no primary analyze result
        ),
    )
    service = TabService(
        state,
        MagicMock(),
        form_resources(state),
        form_sources=lambda aliases: form_sources(state, aliases),
        writeback=MagicMock(),
    )

    with pytest.raises(RuntimeError, match="primary analyze result"):
        service.initialize_tab_post_analyze_params("tab")


def _native_snapshot(session: NativeSaveSession) -> TabSnapshot:
    return TabService(
        session.state,
        registry=MagicMock(),
        cfg_resources=MagicMock(),
        form_sources=MagicMock(),
        writeback=MagicMock(),
    ).get_snapshot("tab")


@pytest.fixture
def native_session(tmp_path: Path, qapp: QApplication) -> Generator[NativeSaveSession]:
    with native_save_session(tmp_path, qapp) as session:
        yield session


def test_tab_snapshot_loaded_artifacts_have_no_success_record(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    record = require_record(session.state.get_tab("tab").run)
    assert record is not None
    run = session.state.get_tab("tab").run
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=replace(record, metadata=session.metadata.model_dump(mode="json")),
            source_path="existing.hdf5",
            parameters=run.parameters,
            storage=run.storage,
        ),
        plan_layout=session.save_service.plan_layout,
    )
    snapshot = _native_snapshot(session)

    assert snapshot.run is not None and snapshot.run.source_path == "existing.hdf5"
    assert [
        (section.section, artifact.ref, artifact.status)
        for section in snapshot.artifacts
        for artifact in section.artifacts
    ] == [
        ("run", ArtifactRef("run", "measurement_data"), SaveStatus.NOT_SAVED),
    ]
    data = snapshot.artifacts[0].artifacts[0]
    assert [output.format for output in data.members[0].outputs] == [
        "data_h5",
        "labber",
    ]
    assert all(output.status == "reserved" for output in data.members[0].outputs)
    assert data.members[0].outputs[0].path == (session.native_data_path)


def test_tab_snapshot_tracks_actual_success_and_draft_or_result_drift(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    assert (
        _native_snapshot(session).artifacts[0].artifacts[0].status
        is SaveStatus.NOT_SAVED
    )
    first = session.control.save_data("tab", comment="initial", origin=GUI_ORIGIN)
    data = _native_snapshot(session).artifacts[0].artifacts[0]
    assert data.status is SaveStatus.SAVED
    assert [output.path for output in data.members[0].outputs] == [
        item.output.path for item in first.outputs
    ]

    session.state.update_tab_comment("tab", "edited")
    assert (
        _native_snapshot(session).artifacts[0].artifacts[0].status
        is SaveStatus.UNSAVED_CHANGES
    )
    session.state.update_tab_comment("tab", "initial")
    assert (
        _native_snapshot(session).artifacts[0].artifacts[0].status
        is SaveStatus.UNSAVED_CHANGES
    )
    session.control.save_data("tab", origin=GUI_ORIGIN)
    assert (
        _native_snapshot(session).artifacts[0].artifacts[0].status is SaveStatus.SAVED
    )

    record = require_record(session.state.get_tab("tab").run)
    assert record is not None
    run = session.state.get_tab("tab").run
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=replace(record, metadata=session.metadata.model_dump(mode="json")),
            storage=None if run.parameters is None else run.parameters.storage,
            parameters=run.parameters,
        ),
        plan_layout=session.save_service.plan_layout,
    )
    assert (
        _native_snapshot(session).artifacts[0].artifacts[0].status
        is SaveStatus.NOT_SAVED
    )
    commit_run(
        session.state,
        "tab",
        RunPaneState(
            result=replace(record, metadata=session.metadata.model_dump(mode="json")),
            source_path="imported.hdf5",
            parameters=run.parameters,
            storage=run.storage,
        ),
        plan_layout=session.save_service.plan_layout,
    )
    loaded = _native_snapshot(session)
    assert loaded.run is not None and loaded.run.source_path == "imported.hdf5"
    assert loaded.artifacts[0].artifacts[0].status is SaveStatus.NOT_SAVED
    assert all(
        output.status == "reserved"
        for output in loaded.artifacts[0].artifacts[0].members[0].outputs
    )


def test_artifact_failure_replaces_previous_output_evidence_without_marking_draft_saved(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    first = session.control.save_data("tab", origin=GUI_ORIGIN)
    assert (
        _native_snapshot(session).artifacts[0].artifacts[0].status is SaveStatus.SAVED
    )
    session.state.update_tab_comment("tab", "next")
    assert (
        _native_snapshot(session).artifacts[0].artifacts[0].status
        is SaveStatus.UNSAVED_CHANGES
    )
    failed = SaveReport(
        first.run_id,
        tuple(
            replace(item, status="failed", error="disk full") for item in first.outputs
        ),
    )
    session.state.get_tab("tab").artifacts.apply_report(failed)
    after_failure = _native_snapshot(session).artifacts[0].artifacts[0]
    assert after_failure.status is SaveStatus.NOT_SAVED
    assert [
        (output.format, output.path, output.status, output.error)
        for output in after_failure.members[0].outputs
    ] == [
        (item.output.format, item.output.path, item.status, item.error)
        for item in failed.outputs
    ]
