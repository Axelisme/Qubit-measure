"""Tab render projections and saved artifact evidence for independent panes."""

from __future__ import annotations

from io import BytesIO
from unittest.mock import MagicMock

import pytest
from zcu_tools.gui.app.measure.artifacts import SaveStatus
from zcu_tools.gui.app.measure.services.pane_commit import (
    commit_analysis,
    commit_post_analysis,
)
from zcu_tools.gui.app.measure.services.tab import TabService
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
)
from zcu_tools.gui.app.measure.writeback import ParameterWriteback, WritebackService
from zcu_tools.plotting.plots import NonPresentingHost, Plots

from tests.gui._context_reads import capture_focus
from tests.gui.app.measure._form_fakes import form_resources
from tests.gui.app.measure._native_save_support import (
    NativeSaveSession,
    PaneSummary,
    PostSummary,
    native_save_session,
)
from tests.gui.app.measure._pane_adapter import (
    PaneParams,
)


@pytest.fixture
def native_session(tmp_path, qapp):
    with native_save_session(tmp_path, qapp) as session:
        yield session


def test_snapshot_exposes_independent_panes_and_paths(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    state, tab_id = session.state, "tab"
    run_result = state.get_tab(tab_id).run.result
    primary, post = PaneSummary(), PostSummary()
    primary_plots = Plots(NonPresentingHost())
    primary_plots.subplots(num="fit")
    primary_plots.finish()
    post_plots = Plots(NonPresentingHost())
    post_plots.subplots(num="fit")
    post_plots.finish()
    writeback = WritebackService(session.context, arb_names=lambda: ())
    primary_draft, post_draft = (
        writeback.create_draft(
            [ParameterWriteback("general.ext.a", description, proposed_value=value)],
            parameters=capture_focus(session.context),
            experiment_name="synthetic",
        )
        for description, value in (("primary", 1), ("post", 2))
    )
    commit_analysis(
        state,
        tab_id,
        AnalysisPaneState(
            result=primary,
            plots=primary_plots,
            params=PaneParams(initial_state="excited"),
            writeback_draft=primary_draft,
        ),
    )
    commit_post_analysis(
        state,
        tab_id,
        PostAnalysisPaneState(
            result=post,
            plots=post_plots,
            params=PaneParams(initial_state="ground"),
            writeback_draft=post_draft,
        ),
    )
    tabs = TabService(
        state, MagicMock(), form_resources(state), MagicMock(), writeback=writeback
    )
    snapshot = tabs.get_snapshot(tab_id)
    assert snapshot.run is not None and snapshot.run.result is run_result
    assert snapshot.analysis is not None and snapshot.analysis.result is primary
    assert snapshot.post_analysis is not None and snapshot.post_analysis.result is post
    assert [item.description for item in snapshot.analysis.writeback_items] == [
        "primary"
    ]
    assert [item.description for item in snapshot.post_analysis.writeback_items] == [
        "post"
    ]
    assert [(item.name, item.status) for item in snapshot.artifacts] == [
        ("data", SaveStatus.NOT_SAVED),
        ("analysis", SaveStatus.NOT_SAVED),
        ("post_analysis", SaveStatus.NOT_SAVED),
    ]
    report = session.save_artifacts()
    saved = tabs.get_snapshot(tab_id)
    assert [
        (item.name, file.path, file.status, file.error)
        for item in saved.artifacts
        for file in item.files
    ] == [
        (item.artifact, item.path, item.status, item.error) for item in report.outputs
    ]
    assert all(item.status is SaveStatus.SAVED for item in saved.artifacts)
    primary_plots.release()
    post_plots.release()


def test_named_panes_project_paths_and_retire_original_collections(
    native_session: NativeSaveSession,
) -> None:
    session = native_session
    state, tab_id = session.state, "tab"
    original = Plots(NonPresentingHost())
    old_figure, _ = original.subplots(num="old")
    original.finish()
    commit_analysis(
        state, tab_id, AnalysisPaneState(result=PaneSummary(), plots=original)
    )
    replacement = Plots(NonPresentingHost())
    first, _ = replacement.subplots(num="fit")
    second, _ = replacement.subplots(num="diagnostic")
    replacement.finish()
    commit_analysis(
        state, tab_id, AnalysisPaneState(result=PaneSummary(), plots=replacement)
    )
    png = BytesIO()
    old_figure.savefig(png, format="png")
    assert png.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    post = Plots(NonPresentingHost())
    post_figure, _ = post.subplots(num="fit")
    post.finish()
    commit_post_analysis(
        state, tab_id, PostAnalysisPaneState(result=PostSummary(), plots=post)
    )
    tabs = TabService(
        state, MagicMock(), form_resources(state), MagicMock(), writeback=MagicMock()
    )
    snapshot = tabs.get_snapshot(tab_id)
    assert (
        snapshot.analysis is not None
        and snapshot.analysis.figures is not None
        and snapshot.analysis.figures is replacement
    )
    assert (
        snapshot.post_analysis is not None
        and snapshot.post_analysis.figures is not None
        and snapshot.post_analysis.figures is post
    )
    assert snapshot.analysis.figures["fit"] is first
    assert snapshot.analysis.figures["diagnostic"] is second
    assert snapshot.post_analysis.figures["fit"] is post_figure
    layout = state.get_tab(tab_id).run.layout
    assert layout is not None
    assert [[file.path for file in item.files] for item in snapshot.artifacts[1:]] == [
        [
            layout.figure("analysis", "fit"),
            layout.figure("analysis", "diagnostic"),
            layout.analysis("analysis"),
        ],
        [layout.figure("post_analysis", "fit"), layout.analysis("post_analysis")],
    ]
    newer = Plots(NonPresentingHost())
    newer.subplots(num="fit")
    newer.finish()
    commit_analysis(state, tab_id, AnalysisPaneState(result=PaneSummary(), plots=newer))
    assert state.get_tab(tab_id).post_analysis.plots is None
    current = tabs.get_snapshot(tab_id)
    assert [item.name for item in current.artifacts] == ["data", "analysis"]
    assert [file.path for file in current.artifacts[1].files] == [
        layout.figure("analysis", "fit"),
        layout.analysis("analysis"),
    ]
    replacement.release()
    post.release()
    newer.release()
