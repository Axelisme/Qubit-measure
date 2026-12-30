"""Mutable parameter, module and record proposals supplied by adapters."""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from zcu_tools.core.element import ElementIdentity
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError

if TYPE_CHECKING:
    from zcu_tools.cfg_model import ModuleSpec
    from zcu_tools.core.waveform_format import WaveformSamples
    from zcu_tools.resources.entry.ledger_models import JsonObject

    from .contracts import WritebackKind


class WritebackUnavailableError(FailedPreconditionError):
    """The Run's captured parameters cannot back a proposal; the message says why.

    Raise it while producing proposals to keep the analysis. create_draft then
    returns a draft without items and shows the message in unavailable_reasons.
    """


@dataclass
class WritebackItem(ABC):
    """Mutable proposal; stderr is its standard error in working units, or None.

    The destination is a direct container path or captured role path. selected
    sets the initial checkbox state (True by default); the draft owns later
    manual selection changes. note optionally explains the proposal or its
    initial selection in plain text; None means no note. Adapters decide quality,
    and editing or applying a draft does not reinterpret that note. Session
    identity belongs to the service, not the proposing adapter.
    element optionally carries the author's original index/name from the same
    Run/Load result; None means no element identity was supplied. It is display
    metadata only and never changes target_name, destination or write permission.
    """

    stderr: float | None = field(default=None, kw_only=True)
    element: ElementIdentity | None = field(default=None, kw_only=True)
    # ``target_name`` is the apply destination name (point parameter / library
    # module / record component). It is mutable: agent/UI
    # may retarget the writeback before applying.
    target_name: str
    description: str
    # ``session_id`` (``<kind>-<n>``, e.g. ``param-1``) is the stable identifier for
    # UI/wire/dedup. Stamped once by WritebackDraft when items are copied at
    # analyze time (never by the adapter), and decoupled from target_name so
    # retargeting does not change the id.
    session_id: str = field(default="", init=False)
    selected: bool = field(default=True, kw_only=True)
    note: str | None = field(default=None, kw_only=True)


@dataclass
class ParameterWriteback(WritebackItem):
    """Propose a working-unit value at target_name, resolving captured roles only.

    create_kind names the registered component kind to create at Apply when the
    component is absent. None keeps existing missing-component errors. Existing
    components retain their kind and other fields; new ones use model defaults
    except for the proposed field. The destination is active at Apply time.
    """

    proposed_value: Any
    create_kind: str | None = None


@dataclass
class ModuleWriteback(WritebackItem):
    """Propose a persistent module Spec for the library key target_name.

    proposal is a concrete persistent ModuleSpec (pulse, readout or reset);
    child library keys stay keys. The writeback draft edits a Form copy of it,
    so the proposal object is never modified. role_id optionally names the
    role template this proposal represents while it is reviewed; the library
    does not persist it.
    """

    proposal: ModuleSpec
    role_id: str | None = None


@dataclass
class RecordWriteback(WritebackItem):
    """Append adapter-owned JSON record to target_name, a concrete component.

    record is detached and passed unchanged to the append owner, apart from its
    run_id/point/at/source provenance envelope. The framework does not interpret
    fields or select coordinate devices. Adapters document their shared format
    policy in lab authoring documentation. Review fields remain independent.
    IDs and wire receipt kinds use ``record``. The append owner stores rows in
    records/components/<target_name>.jsonl, separate from the event ledger.
    """

    record: JsonObject


@dataclass
class ArbAssetWriteback(WritebackItem):
    """Publish validated time/I/Q samples as the entry's arb asset target_name.

    samples hold the reference time in microseconds and normalized I/Q. The
    key can be referenced by module proposals in the same draft. Review can
    change selection but cannot edit the key or samples. Apply never replaces
    an existing asset.
    """

    samples: WaveformSamples


_ITEM_KINDS: dict[type[WritebackItem], WritebackKind] = {
    ParameterWriteback: "parameter",
    ModuleWriteback: "module",
    RecordWriteback: "record",
    ArbAssetWriteback: "arb_asset",
}


def writeback_kind(item: WritebackItem) -> WritebackKind:
    """Return the proposal's shared draft and receipt kind, rejecting unknown types."""
    for item_type, kind in _ITEM_KINDS.items():
        if isinstance(item, item_type):
            return kind
    raise InvalidInputError(f"unsupported writeback item type: {type(item).__name__}")
