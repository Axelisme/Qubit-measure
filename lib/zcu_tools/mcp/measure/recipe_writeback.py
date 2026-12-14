"""Recipe writeback questions, explicit choices and owner-confirmed receipts."""

from collections.abc import Mapping, Sequence, Set
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    StrictStr,
    model_validator,
)

from zcu_tools.core.script_protocol import Answer, OperationStatus, Question
from zcu_tools.format_version import YamlValue
from zcu_tools.mcp.core.reply import PngImage
from zcu_tools.mcp.measure.recipe_details import RecipeAnalysisDetail
from zcu_tools.mcp.measure.session import GuiRpcError
from zcu_tools.mcp.measure.tool_context import MeasureToolContext
from zcu_tools.mcp.measure.writeback_recovery import (
    CHECK_WRITEBACK_STATUS,
    WritebackRecovery,
    begin_writeback,
    writeback_recovery,
)

WRITEBACK_PANES: Mapping[
    Literal["primary", "post"], Literal["analysis", "post_analysis"]
] = {"primary": "analysis", "post": "post_analysis"}


@dataclass(frozen=True)
class WritebackDestination:
    """Concrete path and preview-time entry and point, nullable without an entry."""

    path: str
    entry_name: str | None
    point: str | None


@dataclass(frozen=True)
class WritebackItem:
    """One captured proposal for review before owner Apply.

    id identifies this candidate within its question. name is the owner target
    name, destination the preview location, and value the proposed value in
    destination units. quality carries optional producer diagnostics. stage
    identifies the analysis draft which supplied the candidate.
    """

    id: str
    name: str
    destination: WritebackDestination
    value: YamlValue
    quality: BaseModel | None
    stage: Literal["primary", "post"]


@dataclass(frozen=True)
class WritebackProposal:
    """Detached ordered candidates from the selected analysis drafts."""

    items: tuple[WritebackItem, ...]


class InvalidWritebackSelectionError(ValueError):
    """The responder or author selected candidates outside the helper contract."""


class WritebackStageNotAnalyzedError(ValueError):
    """The requested stage has no completed analysis for the current Run."""


class _DraftOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: tuple[StrictStr | StrictInt, ...] = Field(
        description="Logical Spec path. Use field names and original list indexes."
    )


class _ValueOp(_DraftOp):
    value: JsonValue


class _SelectOp(_DraftOp):
    select: str | None


class _CommandOp(_DraftOp):
    command: str


class WritebackSelection(BaseModel):
    """Select one candidate and optionally replace its value or edit its Form.

    id is taken from the pending proposal. Omit value and edits to use the
    current draft. value (including explicit null) replaces a parameter.
    edits applies a nonempty ordered batch of value, select or command ops at
    module Spec paths. The owner validates and applies the ops.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        json_schema_extra={"not": {"required": ["value", "edits"]}},
    )

    id: str = Field(min_length=1)
    value: YamlValue = None
    edits: tuple[_ValueOp | _SelectOp | _CommandOp, ...] = Field(
        default=(), min_length=1
    )

    @model_validator(mode="after")
    def validate_override(self) -> Self:
        """Value replacement and field edits are mutually exclusive."""
        if {"value", "edits"} <= self.model_fields_set:
            raise ValueError("Specify value or edits, not both")
        return self


class WritebackAnswer(Answer):
    """Decision for one pending proposal. A skip requires empty selections.

    accepted controls whether the recipe should accept selected candidates.
    selections lists exactly the IDs to apply, including any requested edits.
    Answering only delivers the decision to the recipe.
    """

    accepted: bool
    selections: tuple[WritebackSelection, ...]


def validate_selection_ids(
    selections: Sequence[WritebackSelection], available: Set[str]
) -> None:
    """Reject repeated or unknown IDs without editing or applying a draft."""
    ids = {selection.id for selection in selections}
    if len(ids) != len(selections):
        raise InvalidWritebackSelectionError("Duplicate writeback candidate")
    if not ids.issubset(available):
        raise InvalidWritebackSelectionError("Unknown writeback candidate")


@dataclass(frozen=True)
class WritebackFigure:
    """One analysis stage's named PNG at an absolute MCP-session preview path."""

    stage: Literal["primary", "post"]
    name: str
    path: str


@dataclass(frozen=True)
class WritebackEvidence:
    """A recipe tab's Run ID, native analyses and review PNGs in image order."""

    tab: str
    run_id: str | None
    analyses: tuple[RecipeAnalysisDetail, ...]
    figures: tuple[WritebackFigure, ...]


class WritebackQuestion(Question[WritebackAnswer]):
    """Review captured candidates and adapter-owned analysis before Apply.

    proposal holds existing choices, evidence identifies their source and
    review PNG paths, and images carries those PNGs for the first MCP delivery.
    """

    proposal: WritebackProposal
    evidence: WritebackEvidence
    images: tuple[PngImage, ...] = Field(exclude=True, repr=False, default=())

    def validate_answer(self, answer: Answer) -> None:
        """Reject incompatible, duplicate or unknown choices before delivery."""
        if not isinstance(answer, WritebackAnswer):
            raise TypeError("Writeback requires WritebackAnswer")
        if not answer.accepted and answer.selections:
            raise InvalidWritebackSelectionError(
                "Rejected writeback cannot select items"
            )
        validate_selection_ids(
            answer.selections, {item.id for item in self.proposal.items}
        )


@dataclass(frozen=True)
class WritebackReceipt:
    """GUI-confirmed writeback result, including a successful prefix on failure.

    status is completed, cancelled, failed or unknown after a write timeout.
    submission_id/recovery query the GUI-lifetime receipt before resending.
    items lists captured candidates for the confirmed IDs in owner order.
    The GUI receipt carries actual committed values and destinations. error is
    the failed or uncertain attempt's diagnostic, or None on success.
    """

    status: OperationStatus | Literal["unknown"]
    items: tuple[WritebackItem, ...]
    error: str | None = None
    submission_id: str | None = None
    recovery: WritebackRecovery | None = None

    def raise_for_error(self) -> None:
        """Raise RuntimeError with the owner diagnostic unless completed."""
        if self.status != "completed":
            raise RuntimeError(self.error or f"Writeback {self.status}")


class _AppliedPane(BaseModel):
    subtab_id: Literal["analysis", "post_analysis"]
    ids: tuple[str, ...]


class _Acceptance(BaseModel):
    status: Literal["completed", "failed"]
    written: tuple[_AppliedPane, ...]
    error: str | None


def _writeback_failure_receipt(
    error: GuiRpcError, identity: str | None
) -> WritebackReceipt:
    """Keep a known submission queryable when a timeout hides the owner outcome."""
    uncertain = identity is not None and error.code == "timeout"
    return WritebackReceipt(
        "unknown" if uncertain else "failed",
        (),
        f"{error}. {CHECK_WRITEBACK_STATUS}" if uncertain else str(error),
        identity,
        writeback_recovery(identity) if identity is not None else None,
    )


def _writeback_stages(
    captured: tuple[tuple[WritebackItem, str], ...],
    chosen: Mapping[str, WritebackSelection],
) -> list[dict[str, object]]:
    stages: list[dict[str, object]] = []
    for stage, pane in WRITEBACK_PANES.items():
        selections = [
            (identity, chosen[item.id])
            for item, identity in captured
            if item.stage == stage and item.id in chosen
        ]
        if not selections:
            continue
        row: dict[str, object] = {
            "subtab_id": pane,
            "ids": [identity for identity, _ in selections],
        }
        edits = [
            {
                **selection.model_dump(mode="json", exclude_unset=True),
                "id": identity,
            }
            for identity, selection in selections
            if {"value", "edits"} & selection.model_fields_set
        ]
        if edits:
            row["edits"] = edits
        stages.append(row)
    return stages


def submit_writeback(
    tools: MeasureToolContext,
    tab: str,
    captured: tuple[tuple[WritebackItem, str], ...],
    selections: Sequence[WritebackSelection],
) -> WritebackReceipt:
    """Validate the latest selections, submit once and keep the confirmed prefix.

    captured pairs question choices with their owner draft IDs. The GUI owner
    applies selected edits in the same dispatch as the write. Submission timeout
    leaves a queryable receipt. No new mutation is attempted after failure.
    """
    validate_selection_ids(selections, {item.id for item, _ in captured})
    chosen = {selection.id: selection for selection in selections}
    stages = _writeback_stages(captured, chosen)
    identity: str | None = None
    try:
        identity = begin_writeback(tools, tab)
        reply = _Acceptance.model_validate(
            tools.gui.send_gui_rpc(
                "tab.writeback_accept",
                {"tab_id": tab, "stages": stages, "submission_id": identity},
            )
        )
    except GuiRpcError as error:
        receipt = _writeback_failure_receipt(error, identity)
    else:
        confirmed = {
            (row.subtab_id, identity) for row in reply.written for identity in row.ids
        }
        applied = tuple(
            item
            for item, identity in captured
            if item.id in chosen
            and (WRITEBACK_PANES[item.stage], identity) in confirmed
        )
        receipt = WritebackReceipt(
            reply.status,
            deepcopy(applied),
            reply.error,
            identity,
            writeback_recovery(identity),
        )
    return receipt
