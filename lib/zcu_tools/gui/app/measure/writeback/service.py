from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pydantic import JsonValue

from zcu_tools.cfg_model import ModuleSpec
from zcu_tools.core.json_values import json_values_equal
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.form import FormErrors, FormWritePath
from zcu_tools.gui.form_adapter import DraftOp, apply_ops, shown_errors
from zcu_tools.gui.session.context_control import ContextControlPort
from zcu_tools.gui.session.context_types import DocumentSetRef
from zcu_tools.gui.session.library_entry import ModuleEntryForm
from zcu_tools.gui.session.parameters import ModuleSlotError
from zcu_tools.gui.session.types import DocumentSetCapture
from zcu_tools.resources.context.library import LibraryFormatError
from zcu_tools.resources.entry import document_unit
from zcu_tools.resources.entry import writeback as concrete
from zcu_tools.resources.entry.ledger_models import AcceptedWrite, JsonObject
from zcu_tools.resources.waveform_assets import validate_arb_data_key

from .assets import concrete_arb_asset, preview_arb_asset
from .contracts import (
    UNCHANGED,
    PaneWrite,
    Submission,
    WritebackEdit,
    WritebackKind,
    WritebackPane,
    WritebackValueDraft,
    WritebackValues,
    WrittenItem,
)
from .item_draft import (
    capture_summaries,
    read_parameter_ops,
    snapshot_item_value,
    summarize_value,
)
from .items import (
    ArbAssetWriteback,
    ModuleWriteback,
    ParameterWriteback,
    RecordWriteback,
    WritebackItem,
    WritebackUnavailableError,
    writeback_kind,
)
from .values import destination_path, read_destination_value

logger = logging.getLogger(__name__)


# Kind prefixes are deliberately draft-local. Two independent drafts can both
# expose ``param-1`` without sharing any Form or mutable item state.
_KIND_PREFIX: dict[WritebackKind, str] = {
    "parameter": "param",
    "module": "ml",
    "record": "record",
    "arb_asset": "arb",
}


@dataclass
class _DraftEntry:
    """Writeback's private item/Form association.

    ``WritebackItem`` is an adapter proposal and intentionally does not carry
    an editing Form or presentation summaries. A module item's Form (None for
    other items and without a captured context) and S2 display-only baseline
    summaries stay here, owned by ``WritebackDraft``
    (app-local read model, not adapter contract).
    """

    item: WritebackItem
    form: ModuleEntryForm | None = None
    # S2 display-only baseline — not on WritebackItem, not persisted/wire.
    current_summary: str | None = None
    proposed_summary: str | None = None
    applied: bool = False


@dataclass(frozen=True)
class _RunSource:
    """Captured Run facts, independent of the editable destination/proposals."""

    experiment_name: str
    run_id: str | None
    device_snapshot: (
        Mapping[str, JsonObject] | Callable[[], Mapping[str, JsonObject] | None] | None
    )
    # Why this Run's capture yields no proposals, or () when it can.
    unavailable_reasons: tuple[str, ...] = ()


def _entries_to_apply(
    entries: Sequence[_DraftEntry], item_ids: tuple[str, ...] | None
) -> list[_DraftEntry]:
    """Resolve explicit IDs independently of the GUI checkbox selection."""
    if item_ids is None:
        return [entry for entry in entries if entry.item.selected]
    requested = set(item_ids)
    if len(requested) != len(item_ids):
        raise InvalidInputError("duplicate writeback item IDs")
    unknown = requested - {entry.item.session_id for entry in entries}
    if unknown:
        raise InvalidInputError(f"unknown writeback item IDs: {sorted(unknown)}")
    return [entry for entry in entries if entry.item.session_id in requested]


class WritebackDraft:
    """Own one pane's detached proposals, Forms, captured source and applied state.

    Create through WritebackService.create_draft. Public operations require an
    active draft; teardown is idempotent. Forms are draft-local, and app callers
    must obtain control admission immediately before each Form access or edit.
    Source evaluation stays fixed while preview and Apply use active documents.
    """

    __slots__ = (
        "_owner",
        "_write",
        "_entries",
        "_closed",
        "_parameters",
        "_run_source",
    )

    def __init__(
        self,
        owner: WritebackService,
        write_port: ContextControlPort,
        items: Iterable[WritebackItem],
        parameters: DocumentSetCapture | None,
        *,
        arb_names: Sequence[str],
        run_source: _RunSource,
    ) -> None:
        self._run_source = copy.deepcopy(run_source)
        self._owner = owner
        self._write = write_port
        self._entries: list[_DraftEntry] = []
        self._parameters = parameters
        self._closed = False
        for raw_item in items:
            item = self._copy_item(raw_item)
            prefix = self._kind_prefix(item)
            item.session_id = self._next_session_id(self._entries, prefix)
            entry = _DraftEntry(item)
            entry.current_summary, entry.proposed_summary = capture_summaries(
                item, parameters
            )
            if isinstance(item, ModuleWriteback) and parameters is not None:
                entry.form = self._open_form(
                    entry, item.proposal, parameters, arb_names
                )
            self._entries.append(entry)

    @property
    def parameters(self) -> DocumentSetCapture | None:
        """Fixed creation capture, or None for a context-free empty draft.

        This read-only source fixes role bindings and library values, not the
        Apply destination. Later selection changes never replace it.
        """
        return self._parameters

    @property
    def device_snapshot(self) -> Mapping[str, JsonObject] | None:
        """Project detached Run device settings; malformed historical evidence raises.

        Deferred sources validate only on this explicit read. None means the
        Run did not capture device evidence, not that validation failed.
        """
        source = self._run_source.device_snapshot
        return copy.deepcopy(source() if callable(source) else source)

    @property
    def unavailable_reasons(self) -> tuple[str, ...]:
        """Say why proposals were omitted; empty when nothing was omitted."""
        return self._run_source.unavailable_reasons

    @property
    def experiment_name(self) -> str:
        """Experiment name fixed at creation, used as accepted evidence kind."""
        return self._run_source.experiment_name

    @property
    def run_id(self) -> str | None:
        """Historical RunMetadata identity fixed at creation, or None without it.

        Save does not change this value. It identifies a Run, not whether that
        Run has a saved file; native Load retains the file's original identity.
        """
        return self._run_source.run_id

    @property
    def items(self) -> tuple[WritebackItem, ...]:
        """Current item projection, without any editor identity."""
        return tuple(entry.item for entry in self._entries)

    def validate_selection(
        self, service: WritebackService, item_ids: tuple[str, ...] | None
    ) -> None:
        """Validate ownership, activity and IDs without reading or writing context.

        service is used only for identity against the creating service.
        Foreign drafts raise InvalidInputError before closed drafts raise
        FailedPreconditionError. None selects checked items; () selects none.
        Explicit IDs ignore checkboxes and resolve in draft order, not ID order.
        Duplicate or unknown IDs raise InvalidInputError. No values or
        destinations are evaluated, and no snapshot or write is made.
        WritebackService.submit calls this for every draft before any edit; app
        frontends still obtain tab/pane admission through WritebackControlPort.
        """
        if self._owner is not service:
            raise InvalidInputError("unknown writeback draft")
        self._selected_entries(item_ids)

    def _require_active(self) -> None:
        if self._closed:
            raise FailedPreconditionError("writeback draft has been torn down")

    def _selected_entries(self, item_ids: tuple[str, ...] | None) -> list[_DraftEntry]:
        self._require_active()
        return _entries_to_apply(self._entries, item_ids)

    @property
    def is_active(self) -> bool:
        """Whether this draft has not been torn down."""
        return not self._closed

    def preview(self) -> list[WritebackItem]:
        """Return ordered proposal projections; a closed draft raises."""
        self._require_active()
        return list(self.items)

    def preview_values(
        self, *, session_id: str | None = None
    ) -> dict[str, WritebackValues]:
        """Read the active document set, or current=None without an open entry.

        Proposed module values evaluate against the creation capture, never
        current focus, point, or slot references. Missing destinations have
        current=None. An invalid module Form raises LibraryEntryInvalid.
        session_id=None reads every item, including unselected items. A supplied
        session_id reads only that item's facts, without lowering siblings; an
        unknown ID raises KeyError before reading the destination. Empty bulk
        reads return {}; empty item reads raise KeyError. Preview does not authorize
        Apply: without an entry it still evaluates proposals from their fixed
        source, but reports current=None. Inactive drafts are rejected.
        Target/source/I/O and requested proposal validation errors propagate.
        """
        self._require_active()
        items = self.items
        if session_id is not None:
            items = tuple(item for item in items if item.session_id == session_id)
            if not items:
                raise KeyError(session_id)
        if not items:
            return {}
        parameters = self._require_parameters()
        target = (
            self._write.read_context(point=self._write.current_point_label()).target
            if self._write.get_entry_info() is not None
            else None
        )
        current = None if target is None else self._write.read_target(target)
        values: dict[str, WritebackValues] = {}
        for item in items:
            path = destination_path(item, parameters)
            if isinstance(item, ArbAssetWriteback):
                values[item.session_id] = preview_arb_asset(item, path, current)
                continue
            if isinstance(item, RecordWriteback):
                proposed = item.record
            elif isinstance(item, ParameterWriteback):
                proposed = AcceptedWrite.model_validate(
                    {"path": path, "value": item.proposed_value}
                ).value
            else:
                entry = self._find_draft_entry(item.session_id)
                proposed = self._module_spec(entry).model_dump(mode="python")
            values[item.session_id] = WritebackValues(
                actual_path=path,
                current=(
                    read_destination_value(self._write, self, item, current, path)
                    if current is not None
                    else None
                ),
                proposed=proposed,
                unit=(
                    document_unit(current.document(), path)
                    if isinstance(item, ParameterWriteback) and current is not None
                    else None
                ),
            )
        return values

    def _require_parameters(self) -> DocumentSetCapture:
        parameters = self.parameters
        return DocumentSetCapture.empty() if parameters is None else parameters

    def edit(
        self,
        session_id: str,
        *,
        selected: bool | None = None,
        target_name: str | None = None,
        proposed_value: Any = UNCHANGED,
        edits: Mapping[FormWritePath, JsonValue] | None = None,
    ) -> None:
        """Apply one draft-local edit, in the order selection, target, value, edits.

        selected only changes the GUI default apply selection. An arb asset
        only accepts selection; target_name, proposed_value or edits raise
        InvalidInputError without changes. For other items, target_name retargets the item.
        proposed_value replaces a parameter proposal; other
        items raise InvalidInputError. edits writes one batch into a module
        item's Form with FormState.write semantics: the batch installs whole,
        ordinary invalid values stay in the Form and are reported by preview
        and apply, and structurally unknown paths raise InvalidInputError
        naming the item without changing the Form. Edits on a non-module item
        raise InvalidInputError; on a module item without a captured context,
        FailedPreconditionError. Earlier changes in this call are kept when a
        later one fails. Content changes mark the item unapplied.
        """
        self._require_active()
        entry = self._find_draft_entry(session_id)
        item = entry.item
        if isinstance(item, ArbAssetWriteback) and (
            target_name is not None
            or proposed_value is not UNCHANGED
            or edits is not None
        ):
            raise InvalidInputError(
                f"{session_id!r} is an arb asset proposal; it cannot be edited or retargeted"
            )
        if selected is not None and selected != item.selected:
            item.selected = selected
        if target_name is not None and target_name != item.target_name:
            item.target_name = target_name
            self._mark_unapplied(entry)
            # Keep the bounded proposed summary in sync for a module retarget.
            if isinstance(item, ModuleWriteback):
                # Preserve original current_summary; recompute proposed_summary
                # from new target (still bounded, not full cfg).
                is_update = entry.current_summary == "present"
                action = "update" if is_update else "create"
                if item.role_id:
                    entry.proposed_summary = f"{action} {item.role_id}"
                else:
                    entry.proposed_summary = f"{action} → {item.target_name}"
        if proposed_value is not UNCHANGED:
            if not isinstance(item, ParameterWriteback):
                raise InvalidInputError(
                    f"{session_id!r} is not a parameter item; proposed_value invalid"
                )
            if not self._values_equal(proposed_value, item.proposed_value):
                item.proposed_value = copy.deepcopy(proposed_value)
                entry.proposed_summary = summarize_value(proposed_value)
                self._mark_unapplied(entry)
        if edits is not None:
            self._write_form(entry, edits)

    def _write_form(
        self, entry: _DraftEntry, edits: Mapping[FormWritePath, JsonValue]
    ) -> None:
        """Write one batch into a module item's Form; see edit for errors."""
        session_id = entry.item.session_id
        if not isinstance(entry.item, ModuleWriteback):
            raise InvalidInputError(
                f"{session_id!r} is not a module item; edits invalid"
            )
        form = self._require_form(entry)
        try:
            form.state.write(edits, form.env)
        except ValueError as exc:
            # FormState rejects unknown/overlapping paths and missing sources
            # before installing anything; report them as the agent's input error.
            raise InvalidInputError(f"{session_id!r}: {exc}") from exc

    def get_item_form(self, session_id: str) -> ModuleEntryForm:
        """Return the module item's Form that edits, preview and apply all use.

        Viewers write it with form.state.write(batch, form.env), execute
        form.state.run_command(path, name, form.env), or use a FormEditor
        on (form.state, form.env). Both operations publish through the same
        state subscription and mark the item unapplied. App callers obtain
        admission through get_writeback_item_form_for_pane immediately before
        each operation, not just when opening the view. A non-module
        item raises InvalidInputError; a module item without a captured
        context raises FailedPreconditionError. Inactive drafts and
        unknown IDs raise as for edit.
        """
        self._require_active()
        entry = self._find_draft_entry(session_id)
        if not isinstance(entry.item, ModuleWriteback):
            raise InvalidInputError(f"{session_id!r} is not a module item; no Form")
        return self._require_form(entry)

    def read_item_draft(self, session_id: str) -> ModuleEntryForm | WritebackValueDraft:
        """Copy the active item's Form or root value, without reading destinations.

        Unknown IDs, closed drafts and unavailable Forms raise as in get_item_form.
        A detached Form retains its fixed source but no shared-state subscriptions.
        """
        self._require_active()
        entry = self._find_draft_entry(session_id)
        if isinstance(entry.item, ModuleWriteback):
            return self._require_form(entry).detached_copy()
        return snapshot_item_value(entry.item)

    def edit_item_draft(
        self, session_id: str, ops: Sequence[DraftOp], *, on_change: Callable[[], None]
    ) -> tuple[bool, FormErrors | None]:
        """Apply ordered logical ops to an active editable item.

        Module items use Spec paths. Parameters accept value ops at the root;
        record and arb items reject editing. The first refused op stops the list
        with a LogicalEditError; the ops before it stay in the draft. Ordinary
        invalid values stay authored. Return whether input changed and all
        current Spec errors, if any. A change marks this item unapplied without
        writing, then calls on_change, before any refusal is raised.
        """
        self._require_active()
        entry = self._find_draft_entry(session_id)
        item = entry.item
        if isinstance(item, ParameterWriteback):
            value, refusal = read_parameter_ops(item.proposed_value, ops)
            changed = not self._values_equal(value, item.proposed_value)
            self.edit(session_id, proposed_value=value)
            if changed:
                on_change()
            if refusal is not None:
                raise refusal
            return changed, None
        if not isinstance(item, ModuleWriteback):
            raise InvalidInputError(
                f"{writeback_kind(item)} writeback items are read-only"
            )
        form = self._require_form(entry)
        changed = apply_ops(form.state, ops, form.env, on_change=on_change)
        result = form.result()
        if isinstance(result, FormErrors):
            return changed, shown_errors(form.state.input, result)
        return changed, None

    @property
    def evidence(self) -> concrete.WritebackEvidence:
        """Provenance recorded with this draft's writes."""
        return concrete.WritebackEvidence(origin="gui", run_id=self.run_id)

    def prepare(
        self, item_ids: tuple[str, ...] | None
    ) -> tuple[list[_DraftEntry], tuple[concrete.WritebackItem, ...]]:
        """Check the chosen items' final content and return the writes they ask for.

        IDs follow validate_selection. Entries and writes match by position. An
        invalid module Form raises LibraryEntryInvalid; any other bad value, path
        or repeated destination raises InvalidInputError. The destination is not
        read, so its schema and stored assets are only checked by the write.
        """
        entries = self._selected_entries(item_ids)
        if not entries:
            return [], ()
        try:
            writes = [self._concrete(entry) for entry in entries]
            paths: set[str] = set()
            for path, _ in writes:
                if path in paths:
                    raise InvalidInputError(
                        f"duplicate writeback destination: {path!r}"
                    )
                paths.add(path)
            items = tuple(item for _, item in writes)
            concrete.validate_writeback(items, evidence=self.evidence)
        except (ValueError, ModuleSlotError) as exc:
            raise InvalidInputError(str(exc)) from exc
        return entries, items

    def _concrete(self, entry: _DraftEntry) -> tuple[str, concrete.WritebackItem]:
        """Turn one proposal into its destination path and concrete write."""
        item = entry.item
        path = destination_path(item, self._require_parameters())
        if isinstance(item, ArbAssetWriteback):
            validate_arb_data_key(item.target_name)
            return path, concrete_arb_asset(item)
        if isinstance(item, RecordWriteback):
            return path, concrete.RecordWriteback(path, item.record)
        if isinstance(item, ParameterWriteback):
            value = AcceptedWrite(path=path, value=item.proposed_value).value
            return path, concrete.ParameterWriteback(
                path,
                value,
                {} if item.stderr is None else {"stderr": item.stderr},
                create_kind=item.create_kind,
            )
        # ADR-0008: Persist arb references as strings; resolve them only at use.
        return path, concrete.ModuleWriteback(path, self._module_spec(entry))

    def teardown(self) -> None:
        """Close this draft idempotently; later active operations raise.

        Item Forms hold no session or resource, so closing releases nothing.
        """
        self._closed = True

    @staticmethod
    def _copy_item(item: WritebackItem) -> WritebackItem:
        copied = copy.deepcopy(item)
        copied.session_id = ""
        return copied

    @staticmethod
    def _kind_prefix(item: WritebackItem) -> str:
        return _KIND_PREFIX[writeback_kind(item)]

    @staticmethod
    def _next_session_id(entries: list[_DraftEntry], prefix: str) -> str:
        count = sum(entry.item.session_id.startswith(f"{prefix}-") for entry in entries)
        return f"{prefix}-{count + 1}"

    def _find_draft_entry(self, session_id: str) -> _DraftEntry:
        for entry in self._entries:
            if entry.item.session_id == session_id:
                return entry
        raise InvalidInputError(f"unknown writeback session_id: {session_id!r}")

    def _open_form(
        self,
        entry: _DraftEntry,
        proposal: ModuleSpec,
        parameters: DocumentSetCapture,
        arb_names: Sequence[str],
    ) -> ModuleEntryForm:
        form = ModuleEntryForm(proposal, parameters, arb_names=arb_names)
        # The Form lives exactly as long as its entry, so the subscription is
        # never removed and its unsubscribe handle is not kept.
        form.state.subscribe(lambda: self._mark_unapplied(entry))
        form.subscribe_metadata(lambda: self._mark_unapplied(entry))
        return form

    def edit_items(self, changes: tuple[WritebackEdit, ...]) -> None:
        """Apply draft edits in order and validate each edited module Form.

        An invalid edit propagates and stops there; every edit and op before it
        stays in the draft. This never writes a destination.
        """
        self._require_active()
        for change in changes:
            entry = self._find_draft_entry(change.session_id)
            item = entry.item
            if change.edits is not None and isinstance(item, ArbAssetWriteback):
                raise InvalidInputError(
                    f"{change.session_id!r} is an arb asset proposal; it cannot be edited or retargeted"
                )
            self.edit(
                change.session_id,
                target_name=change.target_name,
                proposed_value=change.proposed_value,
            )
            if change.edits is not None:
                form = self.get_item_form(change.session_id)
                apply_ops(form.state, change.edits, form.env)
            if isinstance(item, ModuleWriteback):
                self._module_spec(entry)

    @staticmethod
    def _require_form(entry: _DraftEntry) -> ModuleEntryForm:
        if entry.form is None:
            raise FailedPreconditionError(
                f"{entry.item.session_id!r} has no Form without a captured context"
            )
        return entry.form

    def _module_spec(self, entry: _DraftEntry) -> ModuleSpec:
        """Return the module item's Spec; an invalid Form raises LibraryEntryInvalid."""
        return self._require_form(entry).spec()

    # App-local Qt presentation projection (S2) — not wire/persistence.
    def get_summaries(self, session_id: str) -> tuple[str | None, str | None]:
        """Return (current_summary, proposed_summary) for one item."""
        self._require_active()
        entry = self._find_draft_entry(session_id)
        return entry.current_summary, entry.proposed_summary

    def get_all_summaries(self) -> dict[str, tuple[str | None, str | None]]:
        """Return mapping session_id -> (current, proposed) for the draft."""
        self._require_active()
        return {
            e.item.session_id: (e.current_summary, e.proposed_summary)
            for e in self._entries
        }

    def get_all_applied(self) -> dict[str, bool]:
        """Return the draft-owned applied state for presentation."""
        self._require_active()
        return {entry.item.session_id: entry.applied for entry in self._entries}

    @staticmethod
    def _values_equal(left: object, right: object) -> bool:
        try:
            return json_values_equal(left, right)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _mark_unapplied(entry: _DraftEntry) -> None:
        entry.applied = False


class WritebackService:
    """Create independent drafts and write them through one ordered submission.

    Persistent writes use the existing ContextControlPort supplied at creation.
    Per-draft reads, edits and teardown belong to WritebackDraft.
    """

    def __init__(
        self,
        write_port: ContextControlPort,
        *,
        arb_names: Callable[[], Sequence[str]],
    ) -> None:
        """Write through write_port; read arb data options from arb_names.

        arb_names returns the arb waveform asset keys available to module
        Forms. It is called once when a draft with a module item is created.
        Each module Form also keeps its proposal's loaded arb keys in its
        choice snapshot.
        """
        self._write = write_port
        self._arb_names = arb_names

    # ------------------------------------------------------------------
    # Opaque draft lifecycle
    # ------------------------------------------------------------------

    def create_draft(
        self,
        items: Iterable[WritebackItem],
        *,
        parameters: DocumentSetCapture | None,
        experiment_name: str,
        run_id: str | None = None,
        device_snapshot: (
            Mapping[str, JsonObject]
            | Callable[[], Mapping[str, JsonObject] | None]
            | None
        ) = None,
    ) -> WritebackDraft:
        """Create a draft with one Form per module item at the creation capture.

        items is consumed once, here. If producing a proposal raises
        WritebackUnavailableError, or reading one needs a captured library of
        another format major, return a draft without items whose
        unavailable_reasons says so: the Run keeps its analysis. Other failures
        propagate and create no draft.

        The input is a proposal collection, not an adapter or stage. Items are
        deep-copied so draft-local ``session_id``, selection, target and value
        edits cannot mutate the adapter's proposal objects. Author element
        identities are detached at creation and never resolved against aliases.
        Initial selection and the optional display note come from each proposal.
        Quality decisions belong to the adapter; edits and Apply retain the note.
        Each module proposal
        is projected into a library entry Form (ModuleEntryForm): child library
        keys stay keys, and the optional hardware fields the shared Form
        generator leaves out return to Spec defaults. A proposal that is not a
        concrete persistent ModuleSpec raises TypeError and no draft is returned.

        parameters fixes expression/library resolution and baseline display,
        not the write destination. Preview and Apply use the active document set
        through write_port at that call. None provides no historical values;
        concrete parameter/record proposals can still write to an open entry.
        Module items without parameters have no Form and cannot be applied.
        experiment_name is the captured experiment name, never a frontend/event kind.
        run_id is the source RunMetadata.run_id, including unsaved Runs and
        historical native Loads; None means no native acquisition evidence.
        It stays fixed through Save, selection changes, edits and application.
        Application copies it into accepted evidence.
        device_snapshot maps Run-fixed device names to their JSON settings, or
        supplies a reader over detached Run evidence. Readers run only when
        draft.device_snapshot is requested and must preserve owner validation
        errors. None means no device evidence. Records are detached adapter-owned JSON;
        this service neither reads device facts nor adds coordinate fields.
        The append owner requires run_id and supplies only the provenance
        envelope (run_id/point/at/source). Record format follows adapter policy.
        """
        if not experiment_name.strip():
            raise InvalidInputError("experiment_name must be nonempty")
        run_source = _RunSource(experiment_name, run_id, device_snapshot)
        try:
            return self._create_draft(list(items), parameters, run_source)
        except (LibraryFormatError, WritebackUnavailableError) as exc:
            reasons = (f"Writeback unavailable: {exc}",)
            return self._create_draft(
                [], parameters, replace(run_source, unavailable_reasons=reasons)
            )

    def _create_draft(
        self,
        proposals: list[WritebackItem],
        parameters: DocumentSetCapture | None,
        run_source: _RunSource,
    ) -> WritebackDraft:
        arb_names: tuple[str, ...] = ()
        if parameters is not None and any(
            isinstance(item, ModuleWriteback) for item in proposals
        ):
            arb_names = tuple(
                dict.fromkeys(
                    (
                        *self._arb_names(),
                        *(
                            item.target_name
                            for item in proposals
                            if isinstance(item, ArbAssetWriteback)
                        ),
                    )
                )
            )
        return WritebackDraft(
            self,
            self._write,
            proposals,
            parameters,
            arb_names=arb_names,
            run_source=run_source,
        )

    def submit(self, writes: Sequence[tuple[WritebackDraft, PaneWrite]]) -> Submission:
        """Check every draft, then write them in order and stop at the first failure.

        Call on the owner thread. Foreign or closed drafts, bad IDs, refused edits,
        invalid content and a missing entry raise before anything is written; edits
        accepted before the refusal stay in the drafts. Each draft is then written
        to the active global or point documents. An unreadable destination or ledger
        also raises while nothing is stored. Any later failure is returned in error
        beside the confirmed items, without retry or rollback.
        """
        for draft, write in writes:
            draft.validate_selection(self, write.ids)
            edited = [edit.session_id for edit in write.edits]
            if len(set(edited)) != len(edited) or not set(edited) <= set(
                write.ids or ()
            ):
                raise InvalidInputError("Edits require distinct selected writeback IDs")
        for draft, write in writes:
            draft.edit_items(write.edits)
        # ADR-0075: check the final drafts, including edits made during Ask,
        # before the first pane writes.
        ready = [draft.prepare(write.ids) for draft, write in writes]
        if not any(items for _, items in ready):
            return Submission(())
        target = self._write.read_context(
            point=self._write.current_point_label()
        ).target
        if target is None:
            raise FailedPreconditionError(
                "Open an entry first", reason_code="no_context"
            )
        done = Submission(())
        for (draft, write), (entries, items) in zip(writes, ready, strict=True):
            if not items:
                continue
            try:
                pane = self._write_pane(target, draft, write.pane, entries, items)
            except Exception as exc:
                # This pane stored nothing. Only earlier panes make it a partial write.
                if not done.items:
                    raise
                logger.exception("Writeback stopped before writing a pane")
                return Submission(done.items, str(exc))
            done = Submission(done.items + pane.items, pane.error)
            if done.error is not None:
                break
        return done

    def _write_pane(
        self,
        target: DocumentSetRef,
        draft: WritebackDraft,
        pane: WritebackPane,
        entries: Sequence[_DraftEntry],
        items: tuple[concrete.WritebackItem, ...],
    ) -> Submission:
        """Write one checked pane and mark its confirmed items applied.

        entries and items come from draft.prepare. A failure before the first
        item is attempted propagates; a later one is returned in error.
        """
        error: str | None = None
        try:
            result = self._write.apply_writeback(target, items, evidence=draft.evidence)
        except concrete.WritebackApplyError as exc:
            logger.exception("Writeback stopped inside a pane")
            result, error = exc.result, str(exc.__cause__)
        written: list[WrittenItem] = []
        for row in result.committed:
            entry = entries[row.index]
            entry.applied = True
            written.append(
                WrittenItem(
                    subtab_id=pane,
                    id=entry.item.session_id,
                    kind=writeback_kind(entry.item),
                    target=row.path,
                    value=copy.deepcopy(row.value),
                    destination={
                        "entry_name": target.entry_name,
                        "point": target.point,
                    },
                )
            )
        return Submission(tuple(written), error)
