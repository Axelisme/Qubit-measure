"""Detached owner evidence for recipe execution queries and writeback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from zcu_tools.format_version import YamlValue
from zcu_tools.gui.app.measure.remote.analysis_types import AnalysisPresentation
from zcu_tools.gui.app.measure.remote.form_description import RecipeFieldObservation
from zcu_tools.mcp.measure.analysis_execution import (
    AnalysisRecovery,
    ExecutionPhase,
    InvalidAnalysisValue,
)

if TYPE_CHECKING:
    from zcu_tools.mcp.measure.recipe_writeback import (
        WritebackProposal,
        WritebackReceipt,
    )


@dataclass(frozen=True)
class RecipeFailure:
    """Primary exception type, human diagnostic and attempted action phase.

    message can include a formal Save error encountered while unwinding the
    primary error. phase uses operation for unclassified author or Run errors.
    recovery is the source-bound Post read route, when available.
    """

    type: str
    message: str
    phase: ExecutionPhase = "operation"
    recovery: AnalysisRecovery | None = None


@dataclass(frozen=True)
class RecipeAnalysisDetail:
    """One completed owner analysis, not a recomputed fit or estimate selection.

    stage identifies primary/post and op is its session handle. summary preserves
    all owner estimates, including nulls and nested values, in native units.
    invalid preserves the owner's paths/reasons without interpreting quality.
    presentation captures Run/stage/figure replacement facts, or None if absent.
    """

    stage: Literal["primary", "post"]
    op: int
    summary: YamlValue
    invalid: tuple[InvalidAnalysisValue, ...]
    presentation: AnalysisPresentation | None = None


@dataclass(frozen=True)
class RecipeRunDetail:
    """Evidence associated with one Run attempt, retained after terminal outcome.

    tab/adapter identify its authored target, run_id is the owner's acquisition
    identity or None until known. op is the session Run handle or None before
    start acknowledgement. conditions is the owner's root logical observation
    immediately before Run, including inputs, values and validation diagnostics;
    None means capture did not complete. analyses retains completed stage facts
    in order. writeback is the last explicit proposal for this Run, or None if
    the author never requested it. writeback_receipts retains each explicit accept
    attempt, including confirmed prefixes and diagnostics. Reading details sends
    no RPC and saves nothing.
    """

    tab: str
    adapter: str
    run_id: str | None = None
    op: int | None = None
    conditions: RecipeFieldObservation | None = None
    analyses: tuple[RecipeAnalysisDetail, ...] = ()
    writeback: WritebackProposal | None = None
    writeback_receipts: tuple[WritebackReceipt, ...] = ()
