"""JSON draft addresses and operations shared by clients and owner dispatch."""

from typing import Annotated, Literal, TypedDict

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    StrictStr,
    TypeAdapter,
    with_config,
)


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


type DraftPath = Annotated[
    tuple[StrictStr | StrictInt, ...],
    Field(description="Logical field names and original list indexes; [] is the root."),
]
DRAFT_PATH: TypeAdapter[DraftPath] = TypeAdapter(DraftPath)


class _DraftOperation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: DraftPath


class DraftValueOp(_DraftOperation):
    """Replace the exact authored input at path with value (any JSON value)."""

    value: JsonValue


class DraftSelectOp(_DraftOperation):
    """Select an option label or library key at path, or clear it with null."""

    select: str | None


class DraftCommandOp(_DraftOperation):
    """Invoke the declared command name at path."""

    command: str


type DraftWireOp = DraftValueOp | DraftSelectOp | DraftCommandOp
DRAFT_OP: TypeAdapter[DraftWireOp] = TypeAdapter(DraftWireOp)
