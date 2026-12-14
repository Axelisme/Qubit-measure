"""JSON target addresses shared by measure draft clients and owner dispatch."""

from typing import Annotated, Literal, TypedDict

from pydantic import ConfigDict, Field, TypeAdapter, with_config


@with_config(ConfigDict(extra="forbid"))
class TabDraftTarget(TypedDict):
    """The cfg draft for the open measure tab identified by tab_id."""

    kind: Literal["tab"]
    tab_id: str


@with_config(ConfigDict(extra="forbid"))
class WorkflowDraftTarget(TypedDict):
    """The plan or tunables draft (form) for the workflow identified by tab_id."""

    kind: Literal["workflow"]
    tab_id: str
    form: Literal["plan", "tunables"]


@with_config(ConfigDict(extra="forbid"))
class WritebackDraftTarget(TypedDict):
    """The item identified by id in the chosen analysis pane of tab_id."""

    kind: Literal["writeback"]
    tab_id: str
    pane: Literal["analysis", "post_analysis"]
    id: str


type DraftTarget = Annotated[
    TabDraftTarget | WorkflowDraftTarget | WritebackDraftTarget,
    Field(discriminator="kind"),
]

DRAFT_TARGET: TypeAdapter[DraftTarget] = TypeAdapter(DraftTarget)
