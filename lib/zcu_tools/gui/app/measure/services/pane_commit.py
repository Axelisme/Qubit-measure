"""Publish pane replacements and retire their owned presentation and drafts.

Call on State's owner thread with a complete pane whose producer has finished.
OutputPlanningError carries a planner failure before any mutation. Retirement
errors are logged after publication and never roll back the pane or its versions.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from datetime import datetime
from typing import TYPE_CHECKING, Any

from zcu_tools.experiment.artifacts import ArtifactRef
from zcu_tools.experiment.metadata import MetadataFieldError, has_native_metadata
from zcu_tools.resources.entry import ArtifactKey, SaveLayout

from ..artifacts import ArtifactDeclaration, ArtifactTracker
from ..state import (
    AnalysisPaneState,
    PostAnalysisPaneState,
    RetiredPaneResources,
    RunPaneState,
    Session,
    State,
)

if TYPE_CHECKING:
    from zcu_tools.plotting.plots import Plots

    from ..artifacts import LayoutPlanner

logger = logging.getLogger(__name__)


class OutputPlanningError(Exception):
    """The output planner raised before publication; cause is its original error."""

    def __init__(self, cause: Exception) -> None:
        """Retain the original cause so callers can recover or re-raise it."""
        super().__init__(str(cause) or repr(cause))
        self.cause = cause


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
    *,
    plan_layout: LayoutPlanner | None = None,
) -> None:
    """Replace Run and invalidate Analysis/Post, then retire their resources.

    plan_layout supplies Save's output planner; None leaves outputs unplanned.
    pane fixes the result and acquisition evidence; None
    result clears Run. Unknown tabs raise KeyError; off-owner calls raise
    RuntimeError before mutation. OutputPlanningError leaves the old panes intact.
    """
    # This read validates owner-thread access before adapter/path planning.
    state.get_artifact_snapshots(tab_id)
    tab = state.get_tab(tab_id)
    layout = _save_layout(pane, tab=tab, plan_layout=plan_layout)
    artifacts = ArtifactTracker()
    if pane.result is not None:
        artifacts.replace_section(
            "run",
            (
                ArtifactDeclaration(
                    ArtifactRef("run", "measurement_data"),
                    (ArtifactKey("run", "measurement_data", "data"),),
                ),
            ),
            layout=layout,
        )
    retired = state.set_run_pane(tab_id, pane, artifacts)
    state.version.bump(f"tab:{tab_id}:result")
    state.version.bump(f"tab:{tab_id}:analyze")
    state.version.bump(f"tab:{tab_id}:post_analyze")
    retire_resources(retired)


def commit_analysis(
    state: State,
    tab_id: str,
    pane: AnalysisPaneState[Any, Any],
    *,
    plan_layout: LayoutPlanner | None = None,
) -> None:
    """Replace primary Analysis, invalidate Post, and retire both old stages.

    plan_layout supplies Save's output planner; None leaves outputs unplanned.
    pane contains the completed result/plots, editable params and optional draft.
    Snapshot params into result_params so later edits cannot change saved inputs.
    Unknown tabs and off-owner calls fail as for commit_run. Cleanup never rolls
    back publication; OutputPlanningError leaves the previous panes intact.
    """
    state.get_artifact_snapshots(tab_id)
    tab = state.get_tab(tab_id)
    artifacts = deepcopy(tab.artifacts)
    layout = _save_layout(tab.run, tab=tab, plan_layout=plan_layout)
    artifacts.replace_section(
        "analysis", _pane_declarations("analysis", pane), layout=layout
    )
    artifacts.replace_section("post_analysis", (), layout=layout)
    pane.result_params = deepcopy(pane.params)
    pane.figures_replaced = bool(tab.analysis.plots)
    retired = state.set_analysis_pane(tab_id, pane, artifacts)
    state.version.bump(f"tab:{tab_id}:analyze")
    state.version.bump(f"tab:{tab_id}:post_analyze")
    retire_resources(retired)


def commit_post_analysis(
    state: State,
    tab_id: str,
    pane: PostAnalysisPaneState[Any, Any],
    *,
    plan_layout: LayoutPlanner | None = None,
) -> None:
    """Replace Post without altering primary Analysis and retire the old Post.

    plan_layout supplies Save's output planner; None leaves outputs unplanned.
    pane contains a completed Post result/plots, params and optional draft.
    Snapshot params into result_params. A missing primary raises RuntimeError
    before publication. Unknown tabs, owner-thread and failure rules match
    commit_analysis, including figures-only (None result) publications.
    """
    state.get_artifact_snapshots(tab_id)
    tab = state.get_tab(tab_id)
    if not tab.has_analyze_result():
        raise RuntimeError(
            f"Cannot record post-analysis for tab {tab_id!r}: no primary analyze result"
        )
    artifacts = deepcopy(tab.artifacts)
    layout = _save_layout(tab.run, tab=tab, plan_layout=plan_layout)
    artifacts.replace_section(
        "post_analysis", _pane_declarations("post_analysis", pane), layout=layout
    )
    pane.result_params = deepcopy(pane.params)
    pane.figures_replaced = bool(tab.post_analysis.plots)
    retired = state.set_post_analysis_pane(tab_id, pane, artifacts)
    state.version.bump(f"tab:{tab_id}:post_analyze")
    retire_resources(retired)


def _save_layout(
    run: RunPaneState,
    *,
    tab: Session[Any, Any, Any, Any],
    plan_layout: LayoutPlanner | None,
) -> SaveLayout | None:
    """Use Save's planner when both metadata and a planner are available."""
    record = run.result
    if (
        record is None
        or not has_native_metadata(record.metadata)
        or plan_layout is None
    ):
        return None
    try:
        return plan_layout(tab, record, datetime.now().astimezone()).layout
    except MetadataFieldError:
        # Historical naming fields can be unreadable without blocking Load.
        return None
    except Exception as error:
        raise OutputPlanningError(error) from error


def _pane_declarations(
    section: str,
    pane: AnalysisPaneState[Any, Any] | PostAnalysisPaneState[Any, Any],
) -> tuple[ArtifactDeclaration, ...]:
    """Declare successful pane figures and JSON, including JSON-only results."""
    if pane.result is None and pane.plots is None:
        return ()
    ref = ArtifactRef(section, "results")
    figures = (
        ()
        if pane.plots is None
        else tuple(
            ArtifactKey(section, ref.name, "figure", name) for name in pane.plots
        )
    )
    return (
        ArtifactDeclaration(
            ref,
            figures + (ArtifactKey(section, ref.name, "analysis", section),),
        ),
    )
