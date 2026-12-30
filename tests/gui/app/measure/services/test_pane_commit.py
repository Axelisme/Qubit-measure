"""Publishing a pane retires what it replaces, on a real State, drafts and plots."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Literal
from unittest.mock import MagicMock

import pytest
from matplotlib.figure import Figure
from zcu_tools.gui.app.measure.services import pane_commit
from zcu_tools.gui.app.measure.state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RunPaneState,
)
from zcu_tools.gui.app.measure.writeback import WritebackDraft, WritebackService
from zcu_tools.plotting.plots import NonPresentingHost, Plots

from tests.gui.app.measure._native_save_support import (
    NativeSaveSession,
    native_save_session,
)

Stage = Literal["run", "analysis", "post_analysis"]
VERSIONS = ("result", "analyze", "post_analyze")


class _Host(NonPresentingHost):
    def __init__(self, *, fail_release: bool = False) -> None:
        self.released: list[Figure] = []
        self.fail_release = fail_release

    def release(self, figure: Figure) -> None:
        self.released.append(figure)
        if self.fail_release:
            raise RuntimeError("host release failed")


@pytest.fixture
def session(tmp_path, qapp) -> Iterator[NativeSaveSession]:
    with native_save_session(tmp_path, qapp) as value:
        yield value


def _plots(host: _Host, *names: str) -> Plots:
    plots = Plots(host)
    for name in names:
        plots.subplots(num=name)
    plots.finish()
    return plots


def _draft(session: NativeSaveSession) -> WritebackDraft:
    service = WritebackService(session.context, arb_names=lambda: ())
    return service.create_draft([], parameters=None, experiment_name="saving")


def _commit(session: NativeSaveSession, stage: Stage, result: object) -> object:
    """Publish a new pane of the stage and require it in place."""
    state, tab = session.state, session.state.get_tab("tab")
    if stage == "run":
        pane = RunPaneState(result=tab.run.result, layout=tab.run.layout)
        pane_commit.commit_run(state, "tab", pane)
    elif stage == "analysis":
        pane = AnalysisPaneState(result=result)
        pane_commit.commit_analysis(state, "tab", pane)
    else:
        pane = PostAnalysisPaneState(result=result)
        pane_commit.commit_post_analysis(state, "tab", pane)
    assert getattr(tab, stage) is pane
    return pane


@pytest.mark.parametrize(
    ("stage", "retired", "bumped", "artifacts"),
    [
        ("run", (0, 1), VERSIONS, ["data"]),
        ("analysis", (0, 1), VERSIONS[1:], ["data", "analysis"]),
        ("post_analysis", (1,), VERSIONS[2:], ["data", "analysis", "post_analysis"]),
    ],
)
def test_a_new_pane_retires_itself_and_the_later_stages(
    session: NativeSaveSession,
    stage: Stage,
    retired: tuple[int, ...],
    bumped: tuple[str, ...],
    artifacts: list[str],
) -> None:
    state, tab = session.state, session.state.get_tab("tab")
    host = _Host()
    plots = [_plots(host, "fit"), _plots(host, "correction")]
    drafts = [_draft(session), _draft(session)]
    primary = AnalysisPaneState(result=1, plots=plots[0], writeback_draft=drafts[0])
    pane_commit.commit_analysis(state, "tab", primary)
    # Figures without numbers are a result too.
    post = PostAnalysisPaneState(result=None, plots=plots[1], writeback_draft=drafts[1])
    pane_commit.commit_post_analysis(state, "tab", post)
    before = {key: state.version.get(f"tab:tab:{key}") for key in VERSIONS}

    _commit(session, stage, 2)

    assert [draft.is_active for draft in drafts] == [n not in retired for n in (0, 1)]
    assert host.released == [
        plots[n]["fit" if n == 0 else "correction"] for n in retired
    ]
    after = {key: state.version.get(f"tab:tab:{key}") for key in VERSIONS}
    assert after == {key: n + (key in bumped) for key, n in before.items()}
    assert [item.name for item in state.get_artifact_snapshots("tab")] == artifacts
    assert (tab.analysis is primary) is (stage == "post_analysis")
    if stage != "post_analysis":
        assert not tab.has_post_analyze_result()


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
def test_a_published_analysis_keeps_its_own_options_and_files(
    session: NativeSaveSession, stage: Literal["analysis", "post_analysis"]
) -> None:
    state, tab = session.state, session.state.get_tab("tab")
    layout = tab.run.layout
    assert layout is not None
    pane_commit.commit_analysis(state, "tab", AnalysisPaneState(result=1))
    params, plots = {"gain": 2}, _plots(_Host(), "curve")
    if stage == "analysis":
        pane = AnalysisPaneState(result=1, plots=plots, params=params)
        pane_commit.commit_analysis(state, "tab", pane)
    else:
        pane = PostAnalysisPaneState(result=1, plots=plots, params=params)
        pane_commit.commit_post_analysis(state, "tab", pane)
    params["gain"] = 9
    assert pane.result_params == {"gain": 2}
    assert not pane.figures_replaced
    *_, saved = state.get_artifact_snapshots("tab")
    assert saved.name == stage
    assert [file.path for file in saved.files] == [
        layout.figure(stage, "curve"),
        layout.analysis(stage),
    ]
    _commit(session, stage, 2)
    assert getattr(tab, stage).figures_replaced


def test_unsavable_run_is_refused_before_anything_changes(
    session: NativeSaveSession,
) -> None:
    state = session.state
    held = state.get_tab("tab").run
    version = state.version.get("tab:tab:result")
    assert held.result is not None
    record = replace(held.result, metadata={"run_id": "incomplete"})
    with pytest.raises(ValueError, match="/docs/metadata"):
        pane_commit.commit_run(
            state, "tab", RunPaneState(result=record, layout=held.layout)
        )
    assert state.get_tab("tab").run is held
    assert state.version.get("tab:tab:result") == version


@pytest.mark.parametrize("stage", ["analysis", "post_analysis"])
@pytest.mark.parametrize("held", ["absent", "numbers", "figures", "draft"])
def test_the_preview_names_what_the_next_commit_would_retire(
    session: NativeSaveSession, stage: Literal["analysis", "post_analysis"], held: str
) -> None:
    """held is what Post holds; Primary always has numbers and a draft."""
    state, host = session.state, _Host()
    primary = AnalysisPaneState(result=1, writeback_draft=_draft(session))
    pane_commit.commit_analysis(state, "tab", primary)
    post = PostAnalysisPaneState(
        result=1 if held == "numbers" else None,
        plots=_plots(host, "correction") if held == "figures" else None,
        writeback_draft=_draft(session) if held == "draft" else None,
    )
    pane_commit.commit_post_analysis(state, "tab", post)
    versions = state.version.snapshot()

    preview = state.preview_pane_transition("tab", stage)

    assert preview.analysis_result is (stage == "analysis")
    assert preview.analysis_writeback is (stage == "analysis")
    assert preview.post_analysis_result is (held in ("numbers", "figures"))
    assert preview.post_analysis_writeback is (held == "draft")
    assert state.version.snapshot() == versions
    assert state.get_tab("tab").post_analysis is post
    assert host.released == []


def test_a_failed_cleanup_is_logged_and_the_rest_still_retires(
    session: NativeSaveSession, caplog: pytest.LogCaptureFixture
) -> None:
    tab = session.state.get_tab("tab")
    broken = MagicMock(spec=WritebackDraft)
    broken.teardown.side_effect = RuntimeError("draft teardown failed")
    healthy, host = _draft(session), _Host(fail_release=True)
    plots = [_plots(host, "fit"), _plots(host, "correction")]
    tab.analysis = AnalysisPaneState(result=1, plots=plots[0], writeback_draft=broken)
    tab.post_analysis = PostAnalysisPaneState(
        result=1, plots=plots[1], writeback_draft=healthy
    )
    _commit(session, "analysis", 2)
    assert not healthy.is_active
    assert host.released == [plots[0]["fit"], plots[1]["correction"]]
    assert "draft teardown failed" in caplog.text
    assert "host release failed" in caplog.text
