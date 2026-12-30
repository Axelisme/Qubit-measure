"""WritebackControlFacet public contract tests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from zcu_tools.cfg_model import ConstWaveformCfg, PulseSpec
from zcu_tools.gui.app.measure.adapter import SessionEnv
from zcu_tools.gui.app.measure.catalog import ExperimentAccess
from zcu_tools.gui.app.measure.events.tab import (
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.app.measure.services.guard import (
    GuardError,
    GuardService,
    TabAction,
)
from zcu_tools.gui.app.measure.state import Session, State
from zcu_tools.gui.app.measure.writeback import (
    ModuleWriteback,
    PaneWrite,
    ParameterWriteback,
    WritebackControlFacet,
    WritebackDraft,
    WritebackEdit,
    WritebackPane,
    WritebackService,
)
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.form_adapter import DraftOp, LogicalEdit, LogicalEditError
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.resources.entry import ResultEntry
from zcu_tools.resources.entry.ledger import RecordsLedger
from zcu_tools.resources.entry.ledger_models import LedgerEvent
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._context_reads import capture_focus


@dataclass
class ControlSession:
    facet: WritebackControlFacet
    state: State
    bus: BaseEventBus
    service: WritebackService
    draft: WritebackDraft
    foreign: WritebackDraft
    contexts: tuple[ContextService, ...]
    entries: tuple[ResultEntry, ...]


@pytest.fixture
def control_session(tmp_path: Path) -> ControlSession:
    contexts = []
    entries = []
    for name in ("local", "foreign"):
        entry = ResultEntry.create(
            name, result_root=tmp_path / "Result", database_root=tmp_path / "Database"
        )
        entry.new_point("a")
        context = ContextService(
            SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
            BaseEventBus(),
            bind_assets=ArbWaveformDatabase.info_at,
        )
        context.install_entry(entry)
        context.use_point("a")
        entries.append(entry)
        contexts.append(context)
    service = WritebackService(contexts[0], arb_names=lambda: ())
    other = WritebackService(contexts[1], arb_names=lambda: ())
    proposals = [
        ParameterWriteback("general.ext.a", "parameter", proposed_value=1),
        ModuleWriteback(
            "Q1.test",
            "module",
            PulseSpec(
                ch=0,
                nqz=1,
                freq=5000.0,
                gain=0.2,
                waveform=ConstWaveformCfg(length=0.1),
            ),
            selected=False,
        ),
    ]
    draft = service.create_draft(
        proposals, parameters=capture_focus(contexts[0]), experiment_name="synthetic"
    )
    foreign = other.create_draft(
        proposals, parameters=capture_focus(contexts[1]), experiment_name="synthetic"
    )
    state = State(
        SessionEnv(parameters=capture_focus(contexts[0]), soc=None, soccfg=None)
    )
    state.add_tab(
        "tab-1", Session(adapter_name="synthetic", adapter=MagicMock(), cfg=MagicMock())
    )
    state.get_tab("tab-1").analysis.result = object()
    state.get_tab("tab-1").analysis.writeback_draft = draft
    bus = BaseEventBus()
    facet = WritebackControlFacet(
        state=state,
        guard=GuardService(state, access=ExperimentAccess()),
        writeback=service,
        bus=bus,
    )
    return ControlSession(
        facet,
        state,
        bus,
        service,
        draft,
        foreign,
        tuple(contexts),
        tuple(entries),
    )


@pytest.mark.parametrize("pane", ["analysis", "post_analysis"])
@pytest.mark.parametrize(
    "operation", ["form", "edit", "submit", "values", "summaries", "applied"]
)
def test_foreign_pane_draft_is_rejected_without_effects(
    control_session: ControlSession, pane: WritebackPane, operation: str
) -> None:
    session = control_session
    getattr(session.state.get_tab("tab-1"), pane).writeback_draft = session.foreign
    facet = session.facet
    events = []
    session.bus.subscribe(TabInteractionChangedPayload, events.append)
    before = [entry.ledger.events() for entry in session.entries]
    operations = {
        "form": lambda: facet.get_writeback_item_form_for_pane("tab-1", pane, "ml-1"),
        "edit": lambda: facet.set_writeback_item_for_pane(
            "tab-1", pane, "param-1", proposed_value=9
        ),
        "submit": lambda: facet.submit_writeback(
            "tab-1",
            [
                PaneWrite(
                    pane, ("param-1",), (WritebackEdit("param-1", proposed_value=9),)
                )
            ],
        ),
        "values": lambda: facet.get_writeback_values_for_pane("tab-1", pane),
        "summaries": lambda: facet.get_writeback_summaries_for_pane("tab-1", pane),
        "applied": lambda: facet.get_writeback_applied_for_pane("tab-1", pane),
    }
    with pytest.raises(InvalidInputError, match="unknown writeback draft"):
        operations[operation]()
    assert session.foreign.preview_values(session_id="param-1")["param-1"].proposed == 1
    assert not any(session.foreign.get_all_applied().values())
    assert [entry.ledger.events() for entry in session.entries] == before
    assert all(
        not capture_focus(context).lookup("general.ext.a").present
        for context in session.contexts
    )
    assert [event.fact for event in events] == (
        [TabInteractionFact.WRITEBACK_DRAFT_CHANGED] if operation == "submit" else []
    )


@pytest.mark.parametrize("pane", ["analysis", "post_analysis"])
def test_pane_writeback_reads_edits_and_applies_its_own_draft(
    control_session: ControlSession, pane: WritebackPane
) -> None:
    session = control_session
    post = session.service.create_draft(
        [ParameterWriteback("general.ext.a", "post", proposed_value=2)],
        parameters=capture_focus(session.contexts[0]),
        experiment_name="synthetic",
    )
    session.state.get_tab("tab-1").post_analysis.writeback_draft = post
    facet = session.facet
    events = []
    session.bus.subscribe(TabInteractionChangedPayload, events.append)
    form = facet.get_writeback_item_form_for_pane("tab-1", "analysis", "ml-1")
    assert form is session.draft.get_item_form("ml-1")
    facet.set_writeback_item_for_pane("tab-1", pane, "param-1", proposed_value=9)
    result = facet.submit_writeback("tab-1", [PaneWrite(pane, ("param-1",))])
    assert [(item.subtab_id, item.id) for item in result.items] == [(pane, "param-1")]
    assert capture_focus(session.contexts[0]).value("general.ext.a") == 9
    assert session.draft.preview_values(session_id="param-1")["param-1"].proposed == (
        9 if pane == "analysis" else 1
    )
    assert post.preview_values()["param-1"].proposed == (
        9 if pane == "post_analysis" else 2
    )
    assert facet.get_writeback_applied_for_pane("tab-1", pane)["param-1"]
    assert [event.fact for event in events] == [
        TabInteractionFact.WRITEBACK_DRAFT_CHANGED
    ] * 2


@pytest.mark.parametrize(
    ("item_id", "accepted"),
    [("param-1", LogicalEdit((), 9)), ("ml-1", LogicalEdit(("gain",), 0.5))],
)
@pytest.mark.parametrize("keep_first", [True, False])
def test_refused_edit_list_notifies_only_when_the_draft_changed(
    control_session: ControlSession, item_id: str, accepted: DraftOp, keep_first: bool
) -> None:
    facet = control_session.facet
    events = []
    control_session.bus.subscribe(TabInteractionChangedPayload, events.append)
    refused = LogicalEdit(("missing",), 1)
    ops = [accepted, refused] if keep_first else [refused, accepted]
    with pytest.raises(LogicalEditError):
        facet.edit_item_draft("tab-1", "analysis", item_id, ops)
    assert len(events) == keep_first
    facet.edit_item_draft("tab-1", "analysis", item_id, [accepted])
    assert len(events) == 1  # Repeating the kept op changes nothing.


@pytest.mark.parametrize("item_ids", [("param-1",), ()])
def test_explicit_item_ids_override_selection(
    control_session: ControlSession, item_ids: tuple[str, ...]
) -> None:
    facet = control_session.facet
    facet.set_writeback_item_for_pane("tab-1", "analysis", "param-1", selected=False)
    result = facet.submit_writeback("tab-1", [PaneWrite("analysis", item_ids)])
    assert [item.id for item in result.items] == list(item_ids)
    assert facet.get_writeback_applied_for_pane("tab-1", "analysis")["param-1"] == bool(
        item_ids
    )


@pytest.mark.parametrize("operation", ["form", "edit", "submit"])
@pytest.mark.parametrize(
    "blocker", ["admission", "no_context", "unknown_tab", "closed", "foreign"]
)
def test_pane_checks_precede_item_validation(
    control_session: ControlSession, operation: str, blocker: str
) -> None:
    session = control_session
    session.state.get_tab("tab-1").analysis.writeback_draft = session.foreign
    events = []
    session.bus.subscribe(TabInteractionChangedPayload, events.append)
    tab_id = "missing" if blocker == "unknown_tab" else "tab-1"
    if blocker == "admission":
        session.state.set_tab_analyzing("tab-1", analyzing=True)
    if blocker == "no_context":
        session.state.set_context(replace(session.state.session_env, parameters=None))
    if blocker == "closed":
        session.foreign.teardown()
    facet = session.facet
    operations = {
        "form": lambda: facet.get_writeback_item_form_for_pane(
            tab_id, "analysis", "missing"
        ),
        "edit": lambda: facet.set_writeback_item_for_pane(
            tab_id, "analysis", "missing", selected=False
        ),
        "submit": lambda: facet.submit_writeback(
            tab_id, [PaneWrite("analysis", ("missing",))]
        ),
    }
    if blocker in ("admission", "no_context", "unknown_tab"):
        with pytest.raises(GuardError) as caught:
            operations[operation]()
        assert (
            caught.value.reason_code
            == {
                "admission": "tab_busy",
                "no_context": "no_context",
                "unknown_tab": "unknown_tab",
            }[blocker]
        )
    elif blocker == "closed":
        with pytest.raises(FailedPreconditionError, match="torn down"):
            operations[operation]()
    else:
        with pytest.raises(InvalidInputError, match="unknown writeback draft"):
            operations[operation]()
    assert [event.fact for event in events] == (
        [TabInteractionFact.WRITEBACK_DRAFT_CHANGED]
        if blocker == "foreign" and operation == "submit"
        else []
    )


@pytest.mark.parametrize("pane", ["analysis", "post_analysis"])
def test_pane_writeback_requires_an_existing_draft(
    control_session: ControlSession, pane: WritebackPane
) -> None:
    session = control_session
    session.state.get_tab("tab-1").analysis.writeback_draft = None
    session.state.get_tab("tab-1").post_analysis.writeback_draft = None
    with pytest.raises(FailedPreconditionError, match="No .*writeback draft"):
        session.facet.submit_writeback("tab-1", [PaneWrite(pane)])
    assert session.facet.get_writeback_summaries_for_pane("tab-1", pane) == {}
    assert session.facet.get_writeback_applied_for_pane("tab-1", pane) == {}


@pytest.mark.parametrize("pane", ["save"])
def test_unknown_pane_precedes_foreign_draft_validation(
    control_session: ControlSession, pane: WritebackPane
) -> None:
    """Invalid runtime pane values keep the existing rejection before draft checks."""
    session = control_session
    session.state.get_tab("tab-1").analysis.writeback_draft = session.foreign
    with pytest.raises(InvalidInputError, match="unknown writeback pane"):
        session.facet.submit_writeback("tab-1", [PaneWrite(pane)])
    with pytest.raises(InvalidInputError, match="unknown writeback pane"):
        session.facet.get_writeback_applied_for_pane("tab-1", pane)


def add_post_draft(session: ControlSession, name: str = "general.ext.post") -> None:
    """Give the tab a Post draft with one parameter named name."""
    session.state.get_tab(
        "tab-1"
    ).post_analysis.writeback_draft = session.service.create_draft(
        [ParameterWriteback(name, "post", proposed_value=2)],
        parameters=capture_focus(session.contexts[0]),
        experiment_name="synthetic",
    )


@pytest.mark.parametrize(
    "panes", [("post_analysis", "analysis"), ("analysis", "analysis")]
)
def test_submit_refuses_repeated_or_reversed_panes(
    control_session: ControlSession, panes: tuple[WritebackPane, ...]
) -> None:
    session = control_session
    add_post_draft(session)
    with pytest.raises(InvalidInputError, match="unique, analysis before"):
        session.facet.submit_writeback("tab-1", [PaneWrite(pane) for pane in panes])
    assert session.entries[0].ledger.events() == ()


@pytest.mark.parametrize(
    ("ids", "value", "message"),
    [(("param-1",), float("nan"), "finite"), ((), 9, "distinct selected")],
    ids=["invalid-content", "edit-of-unchosen-item"],
)
def test_refused_post_leaves_primary_unwritten(
    control_session: ControlSession, ids: tuple[str, ...], value: float, message: str
) -> None:
    session = control_session
    add_post_draft(session)
    edit = WritebackEdit("param-1", proposed_value=value)
    post = PaneWrite("post_analysis", ids, (edit,))
    with pytest.raises(InvalidInputError, match=message):
        session.facet.submit_writeback("tab-1", [PaneWrite("analysis"), post])
    assert session.entries[0].ledger.events() == ()


def test_failed_primary_write_leaves_post_unwritten(
    control_session: ControlSession,
) -> None:
    session = control_session
    add_post_draft(session)
    edit = WritebackEdit(
        "param-1", target_name="general.description", proposed_value=42
    )
    result = session.facet.submit_writeback(
        "tab-1",
        [PaneWrite("analysis", ("param-1",), (edit,)), PaneWrite("post_analysis")],
    )
    assert result.items == ()
    assert result.error is not None and "description" in result.error
    assert not capture_focus(session.contexts[0]).lookup("general.ext.post").present


def test_storage_failure_after_primary_keeps_its_written_items(
    control_session: ControlSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = control_session
    add_post_draft(session)
    append = RecordsLedger.append

    def fail_after_primary(ledger: RecordsLedger, event: LedgerEvent) -> None:
        if ledger.events():
            raise OSError("ledger unavailable")
        append(ledger, event)

    monkeypatch.setattr(RecordsLedger, "append", fail_after_primary)
    result = session.facet.submit_writeback(
        "tab-1", [PaneWrite("analysis"), PaneWrite("post_analysis")]
    )
    assert [(item.subtab_id, item.id) for item in result.items] == [
        ("analysis", "param-1")
    ]
    assert result.error == "ledger unavailable"


def test_named_writes_skip_a_pane_without_a_draft(
    control_session: ControlSession,
) -> None:
    session = control_session
    everything = PaneWrite("analysis", ("param-1", "ml-1"))
    assert session.facet.named_writes("tab-1", None, None) == (everything,)
    assert session.facet.named_writes("tab-1", "post_analysis", None) == ()
    add_post_draft(session)
    post = PaneWrite("post_analysis", ("param-1",))
    assert session.facet.named_writes("tab-1", None, None) == (everything, post)


def test_has_tab_reads_state(control_session: ControlSession) -> None:
    assert control_session.facet.has_tab("tab-1")
    assert not control_session.facet.has_tab("missing")


@pytest.mark.parametrize("pane", ["analysis", "post_analysis"])
@pytest.mark.parametrize("fails", [False, True])
def test_submit_publishes_shared_draft_once_even_after_a_refused_edit(
    pane, fails, tmp_path: Path
):
    entry = ResultEntry.create(
        "entry", result_root=tmp_path / "Result", database_root=tmp_path / "Database"
    )
    entry.new_point("a")
    bus = BaseEventBus()
    context_service = ContextService(
        SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
        bus,
        bind_assets=ArbWaveformDatabase.info_at,
    )
    context_service.install_entry(entry)
    control = context_service
    control.use_point("a")
    parameters = capture_focus(control)
    state = State(SessionEnv(parameters=parameters, soc=None, soccfg=None))
    state.add_tab(
        "tab-1",
        Session(
            adapter_name="fake",
            adapter=MagicMock(),
            cfg=MagicMock(),
        ),
    )
    service = WritebackService(control, arb_names=lambda: ())
    draft = service.create_draft(
        [
            ParameterWriteback("general.ext.a", "d", proposed_value=1),
            ParameterWriteback("general.ext.b", "d", proposed_value=2),
        ],
        parameters=parameters,
        experiment_name="test/writeback",
    )
    tab = state.get_tab("tab-1")
    getattr(tab, pane).writeback_draft = draft
    accepted_before = len(entry.ledger.events())
    observed = []
    bus.subscribe(
        TabInteractionChangedPayload,
        lambda event: observed.append(
            (
                event.tab_id,
                event.fact,
                draft.preview_values()["param-1"].proposed,
            )
        ),
    )
    guard = MagicMock()
    guard.require_admission.side_effect = lambda tab_id, action: (
        GuardService.require_admission(guard, tab_id, action)
    )
    facet = WritebackControlFacet(
        state=state,
        guard=guard,
        writeback=service,
        bus=bus,
    )
    change = WritebackEdit("param-1", proposed_value=11)
    if fails:
        refused = WritebackEdit("param-2", edits=())
        write = PaneWrite(pane, ("param-1", "param-2"), (change, refused))
        with pytest.raises(InvalidInputError, match="not a module item"):
            facet.submit_writeback("tab-1", [write])
        assert len(entry.ledger.events()) == accepted_before
        assert not capture_focus(control).lookup("general.ext.a").present
    else:
        write = PaneWrite(pane, ("param-1",), (change,))
        result = facet.submit_writeback("tab-1", [write])
        assert [item.id for item in result.items] == ["param-1"]
        assert len(entry.ledger.events()) == accepted_before + 1
        assert capture_focus(control).value("general.ext.a") == 11
    guard.admit.assert_called_once_with("tab-1", TabAction.WRITEBACK)
    assert observed == [
        ("tab-1", TabInteractionFact.WRITEBACK_DRAFT_CHANGED, 11),
    ]
