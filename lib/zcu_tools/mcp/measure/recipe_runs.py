"""One retained Run attempt behind the recipe summary and detail projections."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from zcu_tools.mcp.measure.recipe_api import RecipeRun, SaveResult
from zcu_tools.mcp.measure.recipe_details import RecipeRunDetail

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.remote.form_description import RecipeFieldObservation
    from zcu_tools.mcp.measure.raw_save import SaveReport
    from zcu_tools.mcp.measure.recipe_details import RecipeAnalysisDetail, RecipeFailure
    from zcu_tools.mcp.measure.recipe_writeback import (
        WritebackItem,
        WritebackProposal,
        WritebackReceipt,
    )


@dataclass
class RunAttempt:
    """Mutable facts for one attempted Run, guarded by the recipe runtime.

    tab and adapter identify the target. op and run_id are known on GUI
    acknowledgement and result delivery respectively. conditions is the
    pre-Run Form read. status and stop_requested describe the acquisition.
    saves, save_errors and analyses retain delivery order within each list.
    analysis_ops holds the last completed handle per stage. candidates pairs
    recipe IDs with owner candidates for the latest proposal, and
    writeback_receipts records Applies.
    """

    tab: str
    adapter: str
    op: int | None = None
    run_id: str | None = None
    conditions: RecipeFieldObservation | None = None
    status: Literal["completed", "failed"] = "completed"
    stop_requested: bool = False
    saves: list[SaveResult] = field(default_factory=list)
    save_errors: list[RecipeFailure] = field(default_factory=list)
    analyses: list[RecipeAnalysisDetail] = field(default_factory=list)
    analysis_ops: dict[Literal["primary", "post"], int] = field(default_factory=dict)
    candidates: tuple[tuple[WritebackItem, str], ...] = ()
    writeback: WritebackProposal | None = None
    writeback_receipts: list[WritebackReceipt] = field(default_factory=list)

    @property
    def handle(self) -> int:
        """Return the acknowledged session handle, or raise before acknowledgement."""
        if self.op is None:
            raise RuntimeError("Recipe Run has no acknowledged GUI handle")
        return self.op

    def summary(self) -> RecipeRun:
        """Project acquisition, Save receipts and cleanup exceptions."""
        return RecipeRun(
            tab=self.tab,
            adapter=self.adapter,
            run_id=self.run_id,
            status=self.status,
            stop_requested=self.stop_requested,
            saves=tuple(self.saves),
            save_errors=tuple(self.save_errors),
        )

    def detail(self) -> RecipeRunDetail:
        """Project detached Form, analysis and writeback observations."""
        return deepcopy(
            RecipeRunDetail(
                tab=self.tab,
                adapter=self.adapter,
                run_id=self.run_id,
                op=self.op,
                conditions=self.conditions,
                analyses=tuple(self.analyses),
                writeback=self.writeback,
                writeback_receipts=tuple(self.writeback_receipts),
            )
        )

    def record_save(self, report: SaveReport) -> SaveResult:
        """Retain the GUI's current Save receipt and return an author-owned copy."""
        outputs = tuple(
            output
            for section in report.artifacts.values()
            for artifact in section.values()
            for members in artifact.members.values()
            for output in members
        )
        saved = SaveResult(
            "failed"
            if any(output.status == "failed" for output in outputs)
            else "completed",
            report.run_id,
            outputs,
            (report,),
        )
        self.saves.append(saved)
        return deepcopy(saved)
