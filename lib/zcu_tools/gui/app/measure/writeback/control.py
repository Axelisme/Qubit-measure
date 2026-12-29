"""App-facing writeback control facet for UI and remote driving adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

from zcu_tools.gui.app.measure.events.tab import (
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.form_adapter import LogicalEditError

from ..services.guard import TabAction
from .contracts import WritebackAcceptance, WritebackApplied, WritebackSelection
from .submissions import WritebackCompleted, WritebackSubmission, WritebackSubmissions

WritebackPane: TypeAlias = Literal["analysis", "post_analysis"]

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.state import State
    from zcu_tools.gui.event_bus import BaseEventBus as EventBus
    from zcu_tools.gui.form import FormErrors
    from zcu_tools.gui.form_adapter import DraftOp
    from zcu_tools.gui.session.library_entry import ModuleEntryForm

    from ..services.guard import GuardService
    from .contracts import (
        WritebackEdit,
        WritebackValueDraft,
        WritebackValues,
        WritebackWritten,
    )
    from .service import WritebackDraft, WritebackService


@dataclass(frozen=True)
class CapturedWritebackPane:
    """One pane's explicit acceptance of its current draft.

    subtab_id is analysis or post_analysis. ids are unique nonempty draft-local
    item IDs whose current values and destinations will be written. edits updates
    selected items in that same pane before writing.
    """

    subtab_id: WritebackPane
    ids: tuple[str, ...]
    edits: tuple[WritebackEdit, ...] = ()


class WritebackControlPort(Protocol):
    """App-facing writeback surface for driving adapters."""

    def has_tab(self, tab_id: str) -> bool: ...

    def read_item_draft(
        self, tab_id: str, pane: WritebackPane, session_id: str
    ) -> ModuleEntryForm | WritebackValueDraft:
        """Copy a live pane item's Form or root proposal without Apply admission."""
        ...

    def edit_item_draft(
        self, tab_id: str, pane: WritebackPane, session_id: str, ops: Sequence[DraftOp]
    ) -> tuple[bool, FormErrors | None]:
        """Edit the item identified by tab_id, analysis pane and session_id.

        Apply ordered ops to the live draft only. Module ops use Spec paths;
        parameters only accept value at []. Record and arb items are read-only.
        A missing or inactive pane draft raises FailedPreconditionError. Tab
        admission and unknown item IDs reject before mutation. The first
        refused op raises LogicalEditError and keeps the ops before it.
        Return (changed, Spec errors or None); ordinary invalid values stay
        editable. A change marks the item unapplied and notifies observers.
        Nothing is written to the destination.
        """
        ...

    def get_writeback_item_form_for_pane(
        self, tab_id: str, pane: WritebackPane, session_id: str
    ) -> ModuleEntryForm:
        """Admit access to a module item's shared editing Form for this pane.

        Every call checks writeback permission, tab idle and current draft
        ownership. Call again immediately before each state.write or
        state.run_command; retaining a Form does not retain admission.
        See WritebackDraft.get_item_form for the Form's editing effects.
        """
        ...

    def set_writeback_item_for_pane(
        self, tab_id: str, pane: WritebackPane, session_id: str, **changes: Any
    ) -> None:
        """Edit one item; changes follow WritebackDraft.edit."""
        ...

    def apply_writeback_for_pane(
        self,
        tab_id: str,
        pane: WritebackPane,
        *,
        item_ids: tuple[str, ...] | None = None,
    ) -> dict[str, Any]: ...

    def get_writeback_summaries_for_pane(
        self, tab_id: str, pane: WritebackPane
    ) -> dict[str, tuple[str | None, str | None]]: ...

    def get_writeback_applied_for_pane(
        self, tab_id: str, pane: WritebackPane
    ) -> dict[str, bool]: ...

    def get_writeback_values_for_pane(
        self, tab_id: str, pane: WritebackPane, *, session_id: str | None = None
    ) -> dict[str, WritebackValues]:
        """Read captured pane facts; None means strict bulk, an ID means one item.

        Unknown IDs raise KeyError. Invalid/inactive/missing panes or drafts,
        unreadable targets and requested proposal validation failures propagate.
        Item reads do not lower siblings and never change selection or focus.
        """
        ...

    def write_writeback_for_pane(
        self,
        tab_id: str,
        pane: WritebackPane,
        changes: tuple[WritebackEdit, ...],
        *,
        submission_id: str | None = None,
    ) -> list[WritebackWritten]:
        """Edit/write one pane and optionally retain its reserved submission receipt.

        submission_id must be an unused ID from begin_writeback for this tab.
        Unknown, reused or foreign-tab IDs raise before editing or writing.
        None omits retained tracking; write errors retain the confirmed prefix
        when an ID is supplied, then propagate without retry or rollback.
        """
        ...

    def accept_writeback(
        self,
        tab_id: str,
        selections: tuple[CapturedWritebackPane, ...],
        *,
        submission_id: str | None = None,
    ) -> WritebackAcceptance:
        """Admit and submit all selected panes synchronously, Primary then Post.

        submission_id optionally names an unused reservation for this tab;
        unknown, reused or foreign-tab IDs raise before writes. Return one
        applied-ID tuple per selection. Repeated/out-of-order panes
        or invalid IDs raise before writing. No retry or rollback on failure.
        """
        ...

    def begin_writeback(self, tab_id: str) -> WritebackSubmission:
        """Reserve a queryable ID for an existing tab, without writing."""
        ...

    def get_writeback_receipt(self, submission_id: str) -> WritebackSubmission:
        """Read a detached receipt; unknown IDs raise InvalidInputError."""
        ...

    def get_context_version(self) -> int: ...


class WritebackControlFacet:
    """Composite adapter over writeback guards, draft service, and version reads."""

    def __init__(
        self,
        *,
        state: State,
        guard: GuardService,
        writeback: WritebackService,
        resource_versions: Callable[[], Mapping[str, int]],
        bus: EventBus,
    ) -> None:
        self._submissions = WritebackSubmissions()
        self._state = state
        self._guard = guard
        self._writeback = writeback
        self._resource_versions = resource_versions
        self._bus = bus

    def has_tab(self, tab_id: str) -> bool:
        return self._state.has_tab(tab_id)

    def _draft_for_pane(self, tab_id: str, pane: WritebackPane) -> WritebackDraft:
        tab = self._state.get_tab(tab_id)
        if pane == "analysis":
            draft = tab.analysis.writeback_draft
        elif pane == "post_analysis":
            draft = tab.post_analysis.writeback_draft
        else:
            raise InvalidInputError(f"unknown writeback pane: {pane!r}")
        if draft is None:
            raise FailedPreconditionError(
                f"No {'post ' if pane == 'post_analysis' else ''}writeback draft for tab {tab_id!r}"
            )
        if not draft.is_active:
            raise FailedPreconditionError(
                f"Writeback draft for tab {tab_id!r} pane {pane!r} has been torn down"
            )
        return draft

    def read_item_draft(
        self, tab_id: str, pane: WritebackPane, session_id: str
    ) -> ModuleEntryForm | WritebackValueDraft:
        """Copy a live pane item's Form or root proposal without Apply admission."""
        draft = self._draft_for_pane(tab_id, pane)
        draft.validate_selection(self._writeback, ())
        return draft.read_item_draft(session_id)

    def edit_item_draft(
        self, tab_id: str, pane: WritebackPane, session_id: str, ops: Sequence[DraftOp]
    ) -> tuple[bool, FormErrors | None]:
        """Edit the item identified by tab_id, analysis pane and session_id.

        Apply ordered ops to the live draft only. Module ops use Spec paths;
        parameters only accept value at []. Record and arb items are read-only.
        A missing or inactive pane draft raises FailedPreconditionError. Tab
        admission and unknown item IDs reject before mutation. The first
        refused op raises LogicalEditError and keeps the ops before it.
        Return (changed, Spec errors or None); ordinary invalid values stay
        editable. A change marks the item unapplied and notifies observers.
        Nothing is written to the destination.
        """
        self._guard.require_admission(tab_id, TabAction.WRITEBACK)
        draft = self._draft_for_pane(tab_id, pane)
        draft.validate_selection(self._writeback, ())
        try:
            changed, errors = draft.edit_item_draft(session_id, ops)
        except LogicalEditError:
            # The ops before the refused one may already have changed the draft.
            self._emit_draft_changed(tab_id)
            raise
        if changed:
            self._emit_draft_changed(tab_id)
        return changed, errors

    def get_writeback_item_form_for_pane(
        self, tab_id: str, pane: WritebackPane, session_id: str
    ) -> ModuleEntryForm:
        """Admit each Form access under the writeback, idle and draft checks.

        Consumers repeat this call before every state.write or state.run_command;
        a retained Form is not continuing admission. See get_item_form for
        the shared draft and its editing effects.
        """
        self._guard.require_admission(tab_id, TabAction.WRITEBACK)
        draft = self._draft_for_pane(tab_id, pane)
        draft.validate_selection(self._writeback, ())
        return draft.get_item_form(session_id)

    def set_writeback_item_for_pane(
        self, tab_id: str, pane: WritebackPane, session_id: str, **changes: Any
    ) -> None:
        self._guard.require_admission(tab_id, TabAction.WRITEBACK)
        draft = self._draft_for_pane(tab_id, pane)
        draft.validate_selection(self._writeback, ())
        draft.edit(session_id, **changes)
        self._emit_draft_changed(tab_id)

    def apply_writeback_for_pane(
        self,
        tab_id: str,
        pane: WritebackPane,
        *,
        item_ids: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        self._guard.require_admission(tab_id, TabAction.WRITEBACK)
        draft = self._draft_for_pane(tab_id, pane)
        try:
            draft.validate_selection(self._writeback, ())
            return draft.apply(item_ids=item_ids)
        finally:
            # The shared flow may have committed a successful prefix.
            self._emit_draft_changed(tab_id)

    def write_writeback_for_pane(
        self,
        tab_id: str,
        pane: WritebackPane,
        changes: tuple[WritebackEdit, ...],
        *,
        submission_id: str | None = None,
    ) -> list[WritebackWritten]:
        """Write once; a reserved ID retains the confirmed prefix and outcome."""
        with self._submissions.submit(tab_id, submission_id) as receipt:
            self._guard.require_admission(tab_id, TabAction.WRITEBACK)
            draft = self._draft_for_pane(tab_id, pane)

            def retain(values: tuple[WritebackApplied, ...]) -> None:
                if receipt is not None:
                    receipt.completed.extend(
                        WritebackCompleted(pane, item) for item in values
                    )

            try:
                draft.validate_selection(self._writeback, ())
                return draft.writeback_write(changes, on_applied=retain)
            finally:
                self._emit_draft_changed(tab_id)

    def accept_writeback(
        self,
        tab_id: str,
        selections: tuple[CapturedWritebackPane, ...],
        *,
        submission_id: str | None = None,
    ) -> WritebackAcceptance:
        """Validate all captured panes in one admitted owner call, then write.

        See WritebackControlPort.accept_writeback for ordering and receipt rules.
        Permission, idle and active draft checks apply before any submission.
        """
        with self._submissions.submit(tab_id, submission_id) as receipt:
            self._guard.require_admission(tab_id, TabAction.WRITEBACK)
            panes = tuple(selection.subtab_id for selection in selections)
            if panes not in (
                (),
                ("analysis",),
                ("post_analysis",),
                ("analysis", "post_analysis"),
            ):
                raise InvalidInputError(
                    "Captured writeback panes must be unique, Primary then Post"
                )
            groups: list[WritebackSelection] = []
            for selection in selections:
                draft = self._draft_for_pane(tab_id, selection.subtab_id)
                groups.append(WritebackSelection(draft, selection.ids, selection.edits))
            try:
                result = self._writeback.accept_drafts(tuple(groups))
                if receipt is not None:
                    receipt.error = result.error
                    for selection, values in zip(
                        selections, result.written, strict=True
                    ):
                        receipt.completed.extend(
                            WritebackCompleted(selection.subtab_id, item)
                            for item in values
                        )
                return result
            finally:
                self._emit_draft_changed(tab_id)

    def begin_writeback(self, tab_id: str) -> WritebackSubmission:
        """Reserve an ID without admission or writes; unknown tabs raise."""
        if not self.has_tab(tab_id):
            raise InvalidInputError(f"unknown tab_id: {tab_id!r}")
        return self._submissions.begin(tab_id)

    def get_writeback_receipt(self, submission_id: str) -> WritebackSubmission:
        """Read a detached retained receipt, without refreshing targets or drafts."""
        return self._submissions.receipt(submission_id)

    def get_writeback_values_for_pane(
        self, tab_id: str, pane: WritebackPane, *, session_id: str | None = None
    ) -> dict[str, WritebackValues]:
        """Read all pane facts or only session_id, without changing draft/selection.

        None keeps strict bulk validation, including unselected items. An ID
        excludes sibling lowering, and an unknown ID raises KeyError. Existing
        tab/pane/draft errors and requested target/source/I/O/validation failures
        propagate. Facts belong to this pane's creation capture, not active focus.
        """
        draft = self._draft_for_pane(tab_id, pane)
        draft.validate_selection(self._writeback, ())
        return draft.preview_values(session_id=session_id)

    def get_writeback_summaries_for_pane(
        self, tab_id: str, pane: WritebackPane
    ) -> dict[str, tuple[str | None, str | None]]:
        # Summaries are display-only, read from the pane's draft;
        # no guard needed beyond existence check (read-only).
        try:
            draft = self._draft_for_pane(tab_id, pane)
        except FailedPreconditionError:
            return {}
        draft.validate_selection(self._writeback, ())
        return draft.get_all_summaries()

    def get_writeback_applied_for_pane(
        self, tab_id: str, pane: WritebackPane
    ) -> dict[str, bool]:
        try:
            draft = self._draft_for_pane(tab_id, pane)
        except FailedPreconditionError:
            return {}
        draft.validate_selection(self._writeback, ())
        return draft.get_all_applied()

    def _emit_draft_changed(self, tab_id: str) -> None:
        self._bus.emit(
            TabInteractionChangedPayload(
                tab_id=tab_id,
                fact=TabInteractionFact.WRITEBACK_DRAFT_CHANGED,
            )
        )

    def get_context_version(self) -> int:
        return self._resource_versions().get("context", 0)
