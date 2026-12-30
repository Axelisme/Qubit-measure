"""App-facing writeback control facet for UI and remote driving adapters."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from zcu_tools.gui.app.measure.events.tab import (
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError

from ..services.guard import TabAction
from .contracts import PaneWrite, Submission, WritebackPane

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.state import State
    from zcu_tools.gui.event_bus import BaseEventBus as EventBus
    from zcu_tools.gui.form import FormErrors
    from zcu_tools.gui.form_adapter import DraftOp
    from zcu_tools.gui.session.library_entry import ModuleEntryForm

    from ..services.guard import GuardService
    from .contracts import WritebackValueDraft, WritebackValues
    from .service import WritebackDraft, WritebackService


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

    def submit_writeback(self, tab_id: str, writes: Sequence[PaneWrite]) -> Submission:
        """Edit, check and write the chosen items of each pane, once.

        writes names each pane at most once, analysis before post_analysis. A
        refused tab, a missing draft and everything WritebackService.submit checks
        raise with nothing written. A failure once writing has begun is returned
        in Submission.error beside the confirmed items.
        """
        ...

    def named_writes(
        self, tab_id: str, pane: WritebackPane | None, names: Sequence[str] | None
    ) -> tuple[PaneWrite, ...]:
        """Choose items by target_name, checked or not, for submit_writeback.

        pane None searches both panes; a pane without a draft has no items. names
        None chooses every item and [] none. An unknown or repeated name, or a
        name two searched items share, raises InvalidInputError.
        """
        ...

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


class WritebackControlFacet:
    """Composite adapter over writeback guards and the draft service."""

    def __init__(
        self,
        *,
        state: State,
        guard: GuardService,
        writeback: WritebackService,
        bus: EventBus,
    ) -> None:
        self._state = state
        self._guard = guard
        self._writeback = writeback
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
        return draft.edit_item_draft(
            session_id, ops, on_change=partial(self._emit_draft_changed, tab_id)
        )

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

    def submit_writeback(self, tab_id: str, writes: Sequence[PaneWrite]) -> Submission:
        self._guard.require_admission(tab_id, TabAction.WRITEBACK)
        drafts = [(self._draft_for_pane(tab_id, write.pane), write) for write in writes]
        if [write.pane for write in writes] not in (
            [],
            ["analysis"],
            ["post_analysis"],
            ["analysis", "post_analysis"],
        ):
            raise InvalidInputError(
                "Writeback panes must be unique, analysis before post_analysis"
            )
        try:
            return self._writeback.submit(drafts)
        finally:
            # A refused or failed submission may still have edited the drafts.
            self._emit_draft_changed(tab_id)

    def named_writes(
        self, tab_id: str, pane: WritebackPane | None, names: Sequence[str] | None
    ) -> tuple[PaneWrite, ...]:
        tab = self._state.get_tab(tab_id)
        drafts: dict[WritebackPane, WritebackDraft | None] = {
            "analysis": tab.analysis.writeback_draft,
            "post_analysis": tab.post_analysis.writeback_draft,
        }
        found = [
            (owner, item.target_name, item.session_id)
            for owner, draft in drafts.items()
            if draft is not None and pane in (None, owner)
            for item in draft.items
        ]
        known = [name for _, name, _ in found]
        if shared := sorted({name for name in known if known.count(name) > 1}):
            raise InvalidInputError(
                f"Ambiguous writeback item names: {', '.join(shared)}"
            )
        chosen = set(known if names is None else names)
        if names is not None and len(chosen) != len(names):
            raise InvalidInputError("Repeated writeback item names")
        if unknown := sorted(chosen - set(known)):
            raise InvalidInputError(
                f"Unknown writeback item names: {', '.join(unknown)}"
            )
        writes: list[PaneWrite] = []
        for owner in drafts:
            ids = tuple(i for p, name, i in found if p == owner and name in chosen)
            if ids:
                writes.append(PaneWrite(owner, ids))
        return tuple(writes)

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
