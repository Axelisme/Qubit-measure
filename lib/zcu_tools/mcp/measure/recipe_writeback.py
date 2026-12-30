"""Writeback questions, choices, and the one write that apply and recipes share."""

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Literal, Self, TypedDict

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from zcu_tools.core.script_protocol import Answer, Question
from zcu_tools.format_version import YamlValue
from zcu_tools.gui.app.measure.remote.draft_types import DraftWireOp
from zcu_tools.mcp.core.reply import PngImage
from zcu_tools.mcp.measure.recipe_details import RecipeAnalysisDetail
from zcu_tools.mcp.measure.tool_context import MeasureToolContext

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
    edits: tuple[DraftWireOp, ...] = Field(default=(), min_length=1)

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


class WrittenDestination(TypedDict):
    """Document set that was written; point is None for the global documents."""

    entry_name: str
    point: str | None


@dataclass(frozen=True)
class WrittenItem:
    """One write the GUI confirmed, validated here because it crosses the RPC.

    subtab_id and id name the GUI draft item, and kind what was written. target is
    the concrete path, library key, component or asset key. value is what was
    stored, and destination where.
    """

    subtab_id: Literal["analysis", "post_analysis"]
    id: str
    kind: str
    target: str
    value: YamlValue
    destination: WrittenDestination


@dataclass(frozen=True)
class WritebackReceipt:
    """What one writeback wrote.

    items lists only confirmed writes, in write order. status is failed when a
    write stopped partway; error then says why and earlier items stay written.
    """

    status: Literal["completed", "failed"]
    items: tuple[WrittenItem, ...]
    error: str | None = None

    def raise_for_error(self) -> None:
        """Raise RuntimeError with the GUI's message unless completed."""
        if self.status != "completed":
            raise RuntimeError(self.error or f"Writeback {self.status}")


def send_writeback(
    ctx: MeasureToolContext, tab: str, chosen: Mapping[str, object]
) -> WritebackReceipt:
    """Write once with tab.writeback_apply; chosen holds its parameters after tab_id.

    A GuiRpcError propagates and is never resent. A refusal wrote nothing. A
    timeout or lost connection does not say whether the GUI wrote.
    """
    reply = ctx.send_gui_rpc("tab.writeback_apply", {"tab_id": tab, **chosen})
    return TypeAdapter(WritebackReceipt).validate_python(reply)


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
    """Write the chosen candidates of the latest question once.

    captured pairs question choices with their GUI draft IDs. The GUI applies the
    selected edits in the same call as the write. Errors follow send_writeback.
    """
    validate_selection_ids(selections, {item.id for item, _ in captured})
    chosen = {selection.id: selection for selection in selections}
    return send_writeback(tools, tab, {"stages": _writeback_stages(captured, chosen)})
