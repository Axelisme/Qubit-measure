"""Edit, preview and submission records, separate from adapter proposals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from zcu_tools.resources.waveform_assets import ArbAssetUpdateStatus

if TYPE_CHECKING:
    from zcu_tools.gui.form_adapter import DraftOp

type WritebackPane = Literal["analysis", "post_analysis"]

# Shared edit default: leave the proposal unchanged; None replaces its value.
UNCHANGED: Any = object()


@dataclass(frozen=True)
class WritebackEdit:
    """One ordered agent edit; omitted values differ from explicit None.

    session_id is the draft-local item ID. target_name, when given, retargets
    the item. proposed_value, when supplied, replaces a parameter proposal.
    edits, when given, is an ordered list of value, select or command
    operations at module Spec paths. It stops at the first refused one and
    keeps those before it in the draft.
    """

    session_id: str
    target_name: str | None = None
    proposed_value: Any = UNCHANGED
    edits: tuple[DraftOp, ...] | None = None


@dataclass(frozen=True)
class WritebackValueDraft:
    """Detached root proposal for a non-Form item.

    value is the parameter proposal, record object, or bounded arb summary.
    readonly is true for records and arb assets; only parameters accept edits.
    """

    value: object
    readonly: bool


type WritebackKind = Literal["parameter", "module", "record", "arb_asset"]


@dataclass(frozen=True)
class WritebackValues:
    """Complete preview facts for one item at its captured destination.

    actual_path is the captured parameter path, library key or record component,
    after any draft-local retarget edit. current is the latest stored value at
    that destination, or None if missing. proposed is the complete validated
    value; for a module it is the Spec from the item's Form, evaluated against
    the creation capture and dumped in the same shape as a stored library
    entry. unit is the resources-provided static schema label for display only,
    or None for destinations without one (including ext and module items).
    Values never convert. warning gives any known Apply conflict; None means
    no preview warning.
    """

    actual_path: str
    current: object
    proposed: object
    unit: str | None
    warning: str | None = None


class ArbAssetSummary(TypedDict):
    """Sample count, reference duration (µs) and maximum |I + iQ|; no arrays."""

    sample_count: int
    duration_us: float
    peak_abs: float


@dataclass(frozen=True)
class ArbAssetValues(WritebackValues):
    """Arb asset preview with a typed summary instead of raw sample arrays."""

    current: ArbAssetUpdateStatus | None
    proposed: ArbAssetSummary


class WritebackDestination(TypedDict):
    """Fixed persisted destination in the current Result root.

    entry_name names the entry directory. point is a saved point label, or None
    for the entry-level global documents. This receipt always names an entry.
    """

    entry_name: str
    point: str | None


@dataclass(frozen=True)
class PaneWrite:
    """Items to write from one pane's current draft.

    ids are unique draft-local item IDs, written whether or not they are checked;
    None writes the checked items and () writes nothing. edits change the draft
    first and may only name items listed in ids, once each.
    """

    pane: WritebackPane
    ids: tuple[str, ...] | None = None
    edits: tuple[WritebackEdit, ...] = ()


@dataclass(frozen=True)
class WrittenItem:
    """One confirmed write, never a later preview.

    subtab_id and id name the draft item, and kind its write owner. target is the
    concrete path, library key, component or asset key that was written. value is
    what the owner stored: a full record row, or an asset's status and sizes.
    destination is the document set that received it.
    """

    subtab_id: WritebackPane
    id: str
    kind: WritebackKind
    target: str
    value: object
    destination: WritebackDestination


@dataclass(frozen=True)
class Submission:
    """What one submission wrote.

    items lists the confirmed writes in commit order. error is None when every
    requested item is there; otherwise it says what stopped the rest. Items
    written before the failure stay written.
    """

    items: tuple[WrittenItem, ...]
    error: str | None = None
