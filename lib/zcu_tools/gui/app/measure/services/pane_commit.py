"""Publish pane replacements and retire their owned presentation and drafts.

Call on State's owner thread with a complete pane whose producer has finished.
Retirement errors are logged after publication and never roll back the pane or its versions.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from zcu_tools.experiment.artifacts import (
    Artifact,
    ArtifactFile,
    data_files,
    json_file,
)
from zcu_tools.gui.app.measure.figure_export import render_save_figure_png

from ..state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RetiredPaneResources,
    RunPaneState,
    State,
)

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.figure import Figure

    from zcu_tools.experiment import PreparedRunData
    from zcu_tools.experiment.artifacts import AnalysisDocument
    from zcu_tools.plotting.plots import Plots
    from zcu_tools.resources.entry import SaveLayout

    from ..registry import RegisteredAdapter

logger = logging.getLogger(__name__)


def discard_unpublished_plots(plots: Plots) -> None:
    """Stop an unsuccessful producer and detach even if its final draw fails.

    Call when the operation discards its unpublished presentation. Finish without
    presenting, then always release attachments. Cleanup errors propagate to the
    operation's failure-isolation policy; detached Figures remain caller-owned.
    """
    try:
        plots.finish(present=False)
    finally:
        plots.release()


def retire_resources(retired: RetiredPaneResources) -> None:
    """Close detached drafts and release plots, logging each failure separately.

    Use only after publication or tab removal. Continue through all resources;
    this command does not restore State or retry failed retirement.
    """
    for draft in retired.writeback_drafts:
        try:
            draft.teardown()
        except Exception:
            logger.exception("Retired pane draft teardown failed")
    for plots in retired.plots:
        try:
            plots.release()
        except Exception:
            logger.exception("Retired pane plot release failed")


def commit_run(
    state: State,
    tab_id: str,
    pane: RunPaneState,
) -> None:
    """Replace Run and invalidate Analysis/Post, then retire their resources.

    pane fixes the result and acquisition evidence; None
    result clears Run. Unknown tabs raise KeyError; off-owner calls raise
    RuntimeError before mutation. A measured Run registers its data artifact; an
    opened file's data is already on disk, so it registers none.
    """
    retired = state.set_run_pane(tab_id, pane)
    if pane.layout is not None and pane.source_path is None:
        data = _data_artifact(state.get_tab(tab_id).adapter, pane.layout, pane)
        pane.saves.replace(("data",), (data,))
    state.version.bump(f"tab:{tab_id}:result")
    state.version.bump(f"tab:{tab_id}:analyze")
    state.version.bump(f"tab:{tab_id}:post_analyze")
    retire_resources(retired)


def commit_analysis(
    state: State,
    tab_id: str,
    pane: AnalysisPaneState[Any, Any],
) -> None:
    """Replace primary Analysis, invalidate Post, and retire both old stages.

    pane contains the completed result/plots, editable params and optional draft.
    Snapshot params into result_params so later edits cannot change saved inputs.
    Unknown tabs and off-owner calls fail as for commit_run. An artifact name or
    path used twice raises ValueError before publication. Cleanup never rolls back publication.
    """
    tab = state.get_tab(tab_id)
    pane.result_params = deepcopy(pane.params)
    pane.figures_replaced = bool(tab.analysis.plots)
    old = (*tab.analysis.artifacts, *tab.post_analysis.artifacts)
    _register(tab.run, tab.adapter, "analysis", pane, old=old)
    retired = state.set_analysis_pane(tab_id, pane)
    state.version.bump(f"tab:{tab_id}:analyze")
    state.version.bump(f"tab:{tab_id}:post_analyze")
    retire_resources(retired)


def commit_post_analysis(
    state: State,
    tab_id: str,
    pane: PostAnalysisPaneState[Any, Any],
) -> None:
    """Replace Post without altering primary Analysis and retire the old Post.

    pane contains a completed Post result/plots, params and optional draft.
    Snapshot params into result_params. A missing primary raises RuntimeError
    before publication. Unknown tabs, name, owner-thread and failure rules match
    commit_analysis, including figures-only (None result) publications.
    """
    tab = state.get_tab(tab_id)
    if not tab.has_analyze_result():
        raise RuntimeError(
            f"Cannot record post-analysis for tab {tab_id!r}: no primary analyze result"
        )
    pane.result_params = deepcopy(pane.params)
    pane.figures_replaced = bool(tab.post_analysis.plots)
    old = tab.post_analysis.artifacts
    _register(tab.run, tab.adapter, "post_analysis", pane, old=old)
    retired = state.set_post_analysis_pane(tab_id, pane)
    state.version.bump(f"tab:{tab_id}:post_analyze")
    retire_resources(retired)


def _data_artifact(
    adapter: RegisteredAdapter, layout: SaveLayout, pane: RunPaneState
) -> Artifact:
    if pane.result is None:
        raise ValueError("A Run without a result has no data to save")

    def prepare() -> PreparedRunData:
        return adapter.prepare_data(pane.result, comment=pane.comment)

    return Artifact("data", data_files(layout, prepare, pane.result.metadata))


def _register(
    run: RunPaneState,
    adapter: RegisteredAdapter,
    stage: Literal["analysis", "post_analysis"],
    pane: AnalysisPaneState[Any, Any] | PostAnalysisPaneState[Any, Any],
    *,
    old: tuple[str, ...],
) -> None:
    """Swap the artifacts named old for pane's, and record pane's names on it.

    A name or path another artifact uses raises ValueError and changes nothing.
    """
    if run.layout is None:
        return
    artifacts = _stage_artifacts(adapter, run.layout, stage, pane)
    names = tuple(artifact.name for artifact in artifacts)
    if "data" in names:
        # An opened file lists no data artifact, so the name would look free.
        raise ValueError("Artifact name 'data' is reserved for the measurement")
    run.saves.replace(old, artifacts)
    pane.artifacts = names


def _stage_artifacts(
    adapter: RegisteredAdapter,
    layout: SaveLayout,
    stage: Literal["analysis", "post_analysis"],
    pane: AnalysisPaneState[Any, Any] | PostAnalysisPaneState[Any, Any],
) -> tuple[Artifact, ...]:
    """Return what stage saves: one artifact named after it, with everything.

    This is the only place that fixes a stage's artifacts and their names.
    """
    if pane.result is None and pane.plots is None:
        return ()

    def write_figure(figure: Figure, out: Path) -> None:
        out.write_bytes(render_save_figure_png(figure))

    def document() -> AnalysisDocument:
        return adapter.analysis_document(pane.result, pane.result_params, pane=stage)

    figures = (
        ArtifactFile(layout.figure(stage, name), partial(write_figure, figure))
        for name, figure in (pane.plots or {}).items()
    )
    return (Artifact(stage, (*figures, json_file(layout.analysis(stage), document))),)
