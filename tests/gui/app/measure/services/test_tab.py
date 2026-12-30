from __future__ import annotations

from collections.abc import Generator
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from matplotlib.figure import Figure
from qtpy.QtWidgets import QApplication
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
)
from zcu_tools.gui.app.measure.services.ports import TabSnapshot
from zcu_tools.gui.app.measure.services.tab import TabService
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RunPaneState,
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
from tests.gui.app.measure.services._tab_support import make_tab_service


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
            run=RunPaneState(
                result=RunRecord(None, object(), metadata=metadata),
                comment="draft note",
            ),
            analysis=AnalysisPaneState(result=MagicMock(), params=analyze_params),
        ),
    )
    # TabService's render model reads State and each pane's draft directly.
    # Readiness / save paths come off State's aggregates, not sibling
    # app-services. The registry is unused by get_snapshot.
    service = make_tab_service(state)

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
    service = make_tab_service(state)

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
        form_sources=lambda: form_sources(state),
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
        form_sources=lambda: form_sources(state),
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
            form_sources=lambda: form_sources(state),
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
    service = make_tab_service(state)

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
    service = make_tab_service(state)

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
    service = make_tab_service(state)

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
    service = make_tab_service(state)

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


def test_tab_snapshot_shows_the_latest_save_of_each_artifact(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    [planned] = _native_snapshot(session).artifacts
    assert planned.status is SaveStatus.NOT_SAVED
    report = session.control.save_artifacts("tab", comment="initial", origin=GUI_ORIGIN)
    [data] = _native_snapshot(session).artifacts
    assert data.status is SaveStatus.SAVED
    assert [file.path for file in data.files] == [item.path for item in report.outputs]
    assert [file.path for file in planned.files] == [file.path for file in data.files]

    session.state.update_tab_comment("tab", "edited")
    assert _native_snapshot(session).artifacts[0].status is SaveStatus.UNSAVED_CHANGES
