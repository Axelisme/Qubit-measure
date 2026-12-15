"""Fluxdep context ownership and terminal publication through Controller."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke
from zcu_tools.gui.app.fluxdep.controller import Controller
from zcu_tools.gui.app.fluxdep.event_bus import (
    InteractiveChangedPayload,
    SpectrumChangedPayload,
)
from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpectrumEntry
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError

from tests.gui.app.fluxdep._points import synthetic_pick_state


@pytest.fixture
def controller():
    state = FluxDepState()
    devs = np.linspace(-5.0, 5.0, 60)
    freqs = np.linspace(4.0, 5.0, 30)
    signals = np.asarray(
        np.exp(-(devs[:, None] ** 2)) * np.ones((1, 30)), dtype=np.complex128
    )
    state.put_spectrum(
        SpectrumEntry(
            name="sample",
            spec_type="OneTone",
            raw={
                "signals": signals,
                "dev_values": devs,
                "freqs": freqs,
                "fluxs": devs.copy(),
            },
            points={
                "dev_values": np.empty(0),
                "freqs": np.empty(0),
            },
        )
    )
    ctrl = Controller(state)
    ctrl.set_active_spectrum("sample")
    yield ctrl
    ctrl.interactive.dispose()


def test_line_open_edit_and_undo_publish_but_display_and_reopen_keep_fit(controller):
    owner = controller.interactive
    line = owner.begin_line_pick("sample")
    first = controller.state.get_spectrum("sample")
    assert first.aligned
    assert first.alignment_source is None
    assert first.flux_half == line.session.snapshot().flux_half

    line.plugin.actions.set_lines.execute(line.session, (1.0, 2.0))
    assert controller.state.get_spectrum("sample").flux_int == 2.0
    controller.state.set_fit_result((5.0, 1.0, 0.5))
    line.plugin.actions.conjugate.execute(line.session, True)
    assert owner.begin_line_pick("sample") is line
    assert not controller.state.fit_stale_reasons

    line.session.undo()  # Conjugate changed no lines.
    assert not controller.state.fit_stale_reasons
    line.plugin.actions.set_lines.execute(line.session, (3.0, 4.0))
    line.session.undo()
    assert controller.state.get_spectrum("sample").flux_int == 2.0
    assert controller.state.fit_stale_reasons


@pytest.fixture
def related_spectra(controller: Controller) -> Controller:
    controller.state.put_spectrum(
        replace(controller.state.get_spectrum("sample"), name="source")
    )
    controller.set_alignment("source", 1.0, 1.0625)
    return controller


def test_external_alignment_updates_existing_line_session_and_clears_undo(
    related_spectra,
):
    ctrl = related_spectra
    owner = ctrl.interactive
    ctrl.link_alignment("sample", "source")
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    before_open = ctrl.state.version.snapshot()
    pick = owner.begin_line_pick("sample")
    assert ctrl.state.version.snapshot() == before_open
    assert ctrl.state.get_spectrum("sample").alignment_source == "source"
    assert not ctrl.state.fit_stale_reasons
    pick.plugin.actions.conjugate.execute(pick.session, True)
    assert pick.session.can_undo()
    ctrl.set_active_spectrum("source")

    ctrl.set_alignment("source", 2.0, 2.125)

    reopened = owner.begin_line_pick("sample")
    assert reopened is pick
    snapshot = reopened.session.snapshot()
    assert (snapshot.flux_half, snapshot.flux_int) == (2.0, 2.125)
    assert snapshot.conjugate
    assert not reopened.session.can_undo()


def test_source_selection_publishes_identical_lines_and_undo_detaches(related_spectra):
    ctrl = related_spectra
    owner = ctrl.interactive
    pick = owner.begin_line_pick("sample")
    pick.plugin.actions.set_lines.execute(pick.session, (-2.0, 2.0))
    owner.select_alignment_source("sample", "source")
    linked = pick.session.snapshot()
    assert (linked.flux_half, linked.flux_int) == (1.0, 1.0625)

    owner.select_alignment_source("sample", None)
    assert ctrl.state.get_spectrum("sample").alignment_source is None
    assert pick.session.snapshot() == linked

    owner.select_alignment_source("sample", "source")
    assert ctrl.state.get_spectrum("sample").alignment_source == "source"
    assert pick.session.snapshot() == linked
    assert pick.session.can_undo()

    pick.session.undo()
    entry = ctrl.state.get_spectrum("sample")
    assert (entry.flux_half, entry.flux_int, entry.alignment_source) == (
        -2.0,
        2.0,
        None,
    )


def test_reselecting_current_alignment_source_is_noop(related_spectra):
    ctrl = related_spectra
    owner = ctrl.interactive
    pick = owner.begin_line_pick("sample")
    original = pick.session.snapshot()
    owner.select_alignment_source("sample", "source")
    linked = pick.session.snapshot()
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    versions = ctrl.state.version.snapshot()

    changes: list[SpectrumChangedPayload] = []
    subscription = ctrl.bus.subscribe(SpectrumChangedPayload, changes.append)
    try:
        owner.select_alignment_source("sample", "source")
    finally:
        subscription.unsubscribe()

    assert not changes
    assert ctrl.state.version.snapshot() == versions
    assert not ctrl.state.fit_stale_reasons
    assert ctrl.state.get_spectrum("sample").alignment_source == "source"
    assert pick.session.snapshot() == linked
    assert pick.session.can_undo()
    pick.session.undo()
    assert pick.session.snapshot() == original


def test_retargeting_to_identical_lines_preserves_follower_undo(related_spectra):
    ctrl = related_spectra
    owner = ctrl.interactive
    ctrl.state.put_spectrum(
        replace(ctrl.state.get_spectrum("source"), name="other_source")
    )
    follower = owner.begin_line_pick("sample")
    original = follower.session.snapshot()
    owner.select_alignment_source("sample", "source")
    linked = follower.session.snapshot()
    owner.begin_line_pick("source")

    owner.select_alignment_source("source", "other_source")

    assert ctrl.state.get_spectrum("sample").alignment_source == "other_source"
    assert follower.session.snapshot() == linked
    assert follower.session.can_undo()
    follower.session.undo()
    assert follower.session.snapshot() == original
    entry = ctrl.state.get_spectrum("sample")
    assert (entry.alignment_source, entry.flux_half, entry.flux_int) == (
        None,
        original.flux_half,
        original.flux_int,
    )


def test_source_selection_failure_reaches_caller_without_editing_session(
    related_spectra,
):
    ctrl = related_spectra
    owner = ctrl.interactive
    pick = owner.begin_line_pick("sample")
    before = pick.session.snapshot()
    versions = ctrl.state.version.snapshot()

    with pytest.raises(InvalidInputError, match="missing"):
        owner.select_alignment_source("sample", "missing")

    assert pick.session.snapshot() == before
    assert not pick.session.can_undo()
    assert ctrl.state.version.snapshot() == versions


def test_onetone_publishes_threshold_peaks_and_undo_across_alignment(
    onetone_controller,
):
    ctrl = onetone_controller
    owner = ctrl.interactive
    pick = owner.begin_onetone_pick("one")
    first = ctrl.state.get_spectrum("one")
    assert first.points_completed and first.point_count == 2
    assert first.onetone_state == pick.session.snapshot()

    pick.plugin.set_threshold.execute(pick.session, 20.0)
    edited = ctrl.state.get_spectrum("one")
    assert edited.point_count == 0
    assert edited.onetone_state == pick.session.snapshot()
    assert edited.onetone_state.threshold == 20.0
    line = owner.begin_line_pick("one")
    line.plugin.actions.set_lines.execute(line.session, (0.1, 0.6))
    ctrl.state.set_fit_result((5.0, 1.0, 0.5))
    assert owner.begin_onetone_pick("one") is pick
    assert not ctrl.state.fit_stale_reasons
    pick.session.undo()
    assert ctrl.state.get_spectrum("one").onetone_state == first.onetone_state
    np.testing.assert_array_equal(
        ctrl.state.get_spectrum("one").points["dev_values"], first.points["dev_values"]
    )


def test_spectrum_contexts_survive_display_switch_and_publish_by_name(
    controller: Controller,
):
    owner = controller.interactive
    other = deepcopy(controller.state.get_spectrum("sample"))
    other.name = "other"
    controller.state.put_spectrum(other)
    first = owner.begin_line_pick("sample")
    first.plugin.execute_command(
        first.session, "move_line", {"role": "half", "position": -1.0}
    )
    controller.state.set_fit_result((5.0, 1.0, 0.5))
    controller.set_active_spectrum("other")
    assert not controller.state.fit_stale_reasons
    assert first.session.can_undo()
    first.session.ensure_input_open()
    second = owner.begin_line_pick("other")
    second.plugin.execute_command(
        second.session, "move_line", {"role": "integer", "position": 3.0}
    )
    assert owner.begin_line_pick("sample") is first
    inspected_first = owner.inspect("sample")
    assert inspected_first is not None and inspected_first.context is first
    inspected_second = owner.inspect("other")
    assert inspected_second is not None and inspected_second.context is second
    first.session.undo()
    assert second.session.can_undo()
    assert controller.state.get_spectrum("other").aligned
    assert owner.current_line_pick("other") is second
    inspected_first = owner.inspect("sample")
    assert inspected_first is not None and inspected_first.context is first


def test_inspect_identity_and_facts_follow_committed_session(controller: Controller):
    owner = controller.interactive
    facts: list[InteractiveChangedPayload] = []
    subscription = controller.bus.subscribe(InteractiveChangedPayload, facts.append)
    try:
        assert owner.inspect() is None
        assert not facts
        context = owner.begin_line_pick("sample")
        active = owner.inspect()
        assert active is not None
        assert active.context is context
        assert active.kind == "line"
        assert active.spectrum_name == "sample"
        assert active.context_id > 0
        assert [fact.phase for fact in facts] == ["opened"]

        assert owner.begin_line_pick("sample") is context
        assert owner.inspect() == active
        assert [fact.phase for fact in facts] == ["opened"]
        context.plugin.execute_command(context.session, "swap_lines", {})
        context.session.undo()
        assert [fact.phase for fact in facts] == ["opened", "updated", "updated"]

        with pytest.raises(InvalidInputError, match="unknown"):
            context.plugin.execute_command(context.session, "unknown", {})
        assert len(facts) == 3
        controller.remove_spectrum("sample")
        assert facts[-1].phase == "closed"
        assert {fact.context_id for fact in facts} == {active.context_id}
        with pytest.raises(FailedPreconditionError, match="closed"):
            context.plugin.execute_command(context.session, "swap_lines", {})
    finally:
        subscription.unsubscribe()


def test_inspect_exposes_onetone_and_selection_without_consuming_undo(
    controller: Controller, cross_controller: Controller
):
    controller.set_alignment("sample", 0.0, 2.0)
    one = controller.interactive.begin_onetone_pick("sample")
    active = controller.interactive.inspect()
    assert active is not None and active.context is one
    assert active.kind == "onetone" and active.spectrum_name == "sample"
    one.plugin.set_threshold.execute(one.session, 0.5)
    assert one.session.can_undo()
    assert controller.interactive.inspect() == active
    assert one.session.can_undo()

    selection = cross_controller.interactive.begin_cross_selection()
    joint = cross_controller.interactive.inspect()
    assert joint is not None and joint.context is selection
    assert joint.kind == "selection" and joint.spectrum_name is None
    selection.plugin.clear.execute(selection.session, None)
    assert cross_controller.interactive.inspect() == joint
    assert selection.session.can_undo()
    cross_controller.set_points(
        "b",
        np.array([0.8]),
        np.array([4.8]),
        synthetic_pick_state(cross_controller.state, "b"),
    )
    assert cross_controller.interactive.inspect() == joint
    assert selection.session.can_undo()


def test_alignment_updates_stop_after_context_retirement(controller: Controller):
    owner = controller.interactive
    context = owner.begin_line_pick("sample")
    facts: list[InteractiveChangedPayload] = []
    subscription = controller.bus.subscribe(InteractiveChangedPayload, facts.append)
    deliveries: list[Callable[[], None]] = []

    def submit(compute, on_done, on_error):
        value = compute()
        deliveries.append(lambda: on_done(value))

    context.plugin.bind_background(submit)
    try:
        context.plugin.start_alignment(context.session)
        assert context.plugin.alignment_busy
        assert facts[-1].phase == "updated"
        controller.remove_spectrum("sample")
        count = len(facts)
        deliveries.pop()()
        assert len(facts) == count
        assert owner.inspect() is None
    finally:
        subscription.unsubscribe()


def test_inspect_tracks_kind_switch_and_terminal_facts(twotone_controller):
    owner = twotone_controller.interactive
    line = owner.begin_line_pick("two")
    old = owner.inspect()
    assert old is not None
    facts: list[InteractiveChangedPayload] = []
    subscription = twotone_controller.bus.subscribe(
        InteractiveChangedPayload, facts.append
    )
    try:
        picked = owner.begin_twotone_pick("two")
        active = owner.inspect()
        assert active is not None and active.context is picked
        assert active.kind == "twotone"
        assert active.context_id > old.context_id
        assert [fact.phase for fact in facts] == ["opened"]
        assert owner.current_line_pick("two") is line
        owner.finish_twotone_pick()
        assert owner.inspect() is None
        assert facts[-1].phase == "closed"
        assert facts[-1].context_id == active.context_id
        assert twotone_controller.state.spectrums["two"].points_completed
    finally:
        subscription.unsubscribe()


def test_closed_callback_context_is_not_overwritten(twotone_controller):
    owner = twotone_controller.interactive
    old = owner.begin_twotone_pick("two")
    reentered = []

    def on_fact(fact: InteractiveChangedPayload) -> None:
        if fact.phase == "closed":
            reentered.append(owner.begin_twotone_pick("two"))

    subscription = twotone_controller.bus.subscribe(InteractiveChangedPayload, on_fact)
    try:
        with pytest.raises(FailedPreconditionError, match="retirement"):
            owner.begin_line_pick("two")
        assert owner.current_twotone_pick("two") is reentered[0]
        assert reentered[0] is not old
        reentered[0].plugin.erase_all.execute(reentered[0].session, None)
    finally:
        subscription.unsubscribe()


def test_selection_and_spectrum_contexts_coexist(controller: Controller):
    controller.set_alignment("sample", -1.0, 1.0)
    controller.set_points(
        "sample",
        np.array([-0.5, 0.5]),
        np.array([4.2, 4.3]),
        synthetic_pick_state(controller.state, "sample"),
    )
    owner = controller.interactive
    line = owner.begin_line_pick("sample")
    selection = owner.begin_cross_selection()
    line_active = owner.inspect("sample")
    selection_active = owner.inspect_selection()
    assert line_active is not None and line_active.context is line
    assert selection_active is not None and selection_active.context is selection
    assert line_active.context_id != selection_active.context_id
    line.session.ensure_input_open()
    selection.session.ensure_input_open()
    line.plugin.execute_command(line.session, "swap_lines", {})
    selection.session.ensure_input_open()


def test_dispose_rejects_begin_from_closed_callback(controller: Controller):
    owner = controller.interactive
    old = owner.begin_line_pick("sample")
    facts: list[InteractiveChangedPayload] = []
    rejections: list[FailedPreconditionError] = []
    reentered_disposals: list[int] = []

    def on_fact(fact: InteractiveChangedPayload) -> None:
        facts.append(fact)
        if fact.phase == "closed":
            try:
                owner.begin_line_pick("sample")
            except FailedPreconditionError as exc:
                rejections.append(exc)
            owner.dispose()
            reentered_disposals.append(fact.context_id)

    subscription = controller.bus.subscribe(InteractiveChangedPayload, on_fact)
    try:
        owner.dispose()
        assert owner.inspect() is None
        assert len(rejections) == 1
        assert reentered_disposals == [facts[0].context_id]
        assert [fact.phase for fact in facts] == ["closed"]
        with pytest.raises(FailedPreconditionError, match="closed"):
            old.plugin.execute_command(old.session, "swap_lines", {})
        owner.dispose()
        assert len(facts) == 1
    finally:
        subscription.unsubscribe()


def test_dispose_isolates_closed_callback_failure(
    controller: Controller, caplog: pytest.LogCaptureFixture
):
    owner = controller.interactive
    old = owner.begin_line_pick("sample")
    active = owner.inspect()
    assert active is not None
    attempted: list[int] = []
    facts: list[InteractiveChangedPayload] = []
    failure = RuntimeError("closed subscriber failed")

    def fail_closed(fact: InteractiveChangedPayload) -> None:
        if fact.phase == "closed":
            attempted.append(fact.context_id)
            raise failure

    faulty = controller.bus.subscribe(InteractiveChangedPayload, fail_closed)
    healthy = controller.bus.subscribe(InteractiveChangedPayload, facts.append)
    try:
        owner.dispose()
        assert owner.inspect() is None
        assert attempted == [active.context_id]
        assert [fact.phase for fact in facts] == ["closed"]
        assert any(
            record.exc_info is not None and record.exc_info[1] is failure
            for record in caplog.records
        )
        with pytest.raises(FailedPreconditionError, match="closed"):
            old.session.ensure_input_open()
        owner.dispose()
        assert len(facts) == 1
    finally:
        healthy.unsubscribe()
        faulty.unsubscribe()


def test_begin_cannot_cross_disposal_in_closed_callback(twotone_controller):
    owner = twotone_controller.interactive
    old = owner.begin_twotone_pick("two")

    def on_fact(fact: InteractiveChangedPayload) -> None:
        if fact.phase == "closed":
            owner.dispose()

    subscription = twotone_controller.bus.subscribe(InteractiveChangedPayload, on_fact)
    try:
        with pytest.raises(FailedPreconditionError, match="retirement"):
            owner.begin_line_pick("two")
        assert owner.inspect() is None
        with pytest.raises(FailedPreconditionError, match="closed"):
            old.session.ensure_input_open()
    finally:
        subscription.unsubscribe()


def test_begin_rejects_source_removal_in_closed_callback(twotone_controller):
    owner = twotone_controller.interactive
    old = owner.begin_twotone_pick("two")

    def on_fact(fact: InteractiveChangedPayload) -> None:
        if fact.phase == "closed":
            twotone_controller.remove_spectrum("two")

    subscription = twotone_controller.bus.subscribe(InteractiveChangedPayload, on_fact)
    try:
        with pytest.raises(FailedPreconditionError, match="retirement"):
            owner.begin_line_pick("two")
        assert owner.inspect() is None
        assert twotone_controller.list_spectrums() == []
        with pytest.raises(FailedPreconditionError, match="closed"):
            old.session.ensure_input_open()
    finally:
        subscription.unsubscribe()


@pytest.mark.parametrize("change", ["remove", "alignment"])
def test_line_lifetime_depends_on_removal_not_publication(controller, change):
    ctx = controller.interactive.begin_line_pick("sample")
    if change == "remove":
        controller.remove_spectrum("sample")
    else:
        controller.set_alignment("sample", 0.0, 2.0)
    if change == "alignment":
        assert controller.interactive.current_line_pick() is ctx
    else:
        with pytest.raises(FailedPreconditionError):
            ctx.plugin.execute_command(ctx.session, "swap_lines", {})


def test_unknown_and_disposed_line_picker_contract(controller):
    owner = controller.interactive
    with pytest.raises(InvalidInputError):
        owner.begin_line_pick("missing")
    owner.dispose()
    owner.dispose()
    with pytest.raises(FailedPreconditionError):
        owner.begin_line_pick("sample")


def test_retired_worker_cannot_publish_into_replacement_context(controller):
    owner = controller.interactive
    old = owner.begin_line_pick("sample")
    deliveries: list[Callable[[], None]] = []

    def submit(compute, on_done, on_error):
        value = compute()
        deliveries.append(lambda: on_done(value))

    old.plugin.bind_background(submit)
    old.plugin.start_alignment(old.session)
    entry = controller.state.get_spectrum("sample")
    controller.remove_spectrum("sample")
    controller.state.put_spectrum(entry)
    controller.set_active_spectrum("sample")
    new = owner.begin_line_pick("sample")
    before = new.session.snapshot()
    deliveries.pop()()
    assert new.session.snapshot() == before
    assert controller.state.get_spectrum("sample").flux_half == before.flux_half


def test_twotone_reuse_kind_switch_and_terminal_publication(twotone_controller):
    from zcu_tools.analysis.fluxdep.twotone import analyze_twotone_pick

    ctrl = twotone_controller
    owner = ctrl.interactive
    line = owner.begin_line_pick("two")
    context = owner.begin_twotone_pick("two")
    assert owner.current_line_pick("two") is line
    assert owner.begin_twotone_pick("two") is context
    context.plugin.stroke.execute(
        context.session,
        BrushStroke((BrushPoint(-0.8, 4.56), BrushPoint(-0.3, 4.71)), 0.04, "erase"),
    )
    expected = analyze_twotone_pick(context.plugin.inputs, context.session.snapshot())
    assert expected.dev_values.size > 0
    changes: list[str] = []
    subscription = ctrl.bus.subscribe(
        SpectrumChangedPayload, lambda event: changes.append(event.name)
    )
    try:
        result = owner.finish_twotone_pick().result
    finally:
        subscription.unsubscribe()
    np.testing.assert_array_equal(result.dev_values, expected.dev_values)
    entry = ctrl.state.spectrums["two"]
    assert entry.points_completed
    np.testing.assert_array_equal(entry.points["dev_values"], expected.dev_values)
    np.testing.assert_array_equal(entry.points["freqs"], expected.freqs)
    assert changes == ["two"]
    assert owner.current_twotone_pick() is None
    with pytest.raises(FailedPreconditionError):
        context.plugin.erase_all.execute(context.session, None)
    with pytest.raises(FailedPreconditionError):
        owner.finish_twotone_pick()


def test_twotone_reuses_detection_after_alignment_until_spectrum_is_removed(
    twotone_hdf5,
):
    from zcu_tools.analysis.fluxdep.twotone_detect import twotone_signal

    ctrl = Controller(FluxDepState())
    owner = ctrl.interactive
    try:
        name = ctrl.load_spectrum(twotone_hdf5, "TwoTone", "bias")
        context = owner.begin_twotone_pick(name)
        params = context.session.snapshot().params
        signal = twotone_signal(context.plugin.inputs, params)
        owner.begin_line_pick(name)
        ctrl.set_alignment(name, -0.5, 0.5)

        reopened = owner.begin_twotone_pick(name)
        assert twotone_signal(reopened.plugin.inputs, params) is signal

        ctrl.remove_spectrum(name)
        assert ctrl.load_spectrum(twotone_hdf5, "TwoTone", "bias") == name
        fresh = owner.begin_twotone_pick(name)
        assert twotone_signal(fresh.plugin.inputs, params) is not signal
    finally:
        owner.dispose()


def test_invalid_twotone_finish_keeps_context_editable(twotone_controller):
    owner = twotone_controller.interactive
    context = owner.begin_twotone_pick("two")
    context.session.commit(
        lambda state: replace(state, mask=np.ones((1, 1), dtype=bool))
    )
    with pytest.raises(ValueError, match="mask"):
        owner.finish_twotone_pick()
    assert owner.current_twotone_pick() is context
    assert not twotone_controller.state.spectrums["two"].points_completed
    context.session.undo()
    context.plugin.erase_all.execute(context.session, None)
    assert owner.finish_twotone_pick().result.dev_values.size == 0


def test_line_begin_closes_previous_twotone_input(twotone_controller):
    owner = twotone_controller.interactive
    old = owner.begin_twotone_pick("two")
    line = owner.begin_line_pick("two")
    assert owner.current_line_pick() is line
    assert owner.current_twotone_pick() is None
    with pytest.raises(FailedPreconditionError):
        old.plugin.erase_all.execute(old.session, None)


@pytest.mark.parametrize("condition", ["missing", "type", "disposed"])
def test_twotone_begin_prerequisites(twotone_controller, condition):
    ctrl = twotone_controller
    name = "two"
    error = FailedPreconditionError
    if condition == "missing":
        name = "missing"
        error = InvalidInputError
    elif condition == "type":
        entry = ctrl.state.get_spectrum(name)
        ctrl.remove_spectrum(name)
        ctrl.state.put_spectrum(replace(entry, spec_type="OneTone"))
    else:
        ctrl.interactive.dispose()
    with pytest.raises(error):
        ctrl.interactive.begin_twotone_pick(name)


@pytest.mark.parametrize("change", ["remove", "alignment", "dispose"])
def test_twotone_invalidation_closes_input_without_points(twotone_controller, change):
    ctrl = twotone_controller
    owner = ctrl.interactive
    context = owner.begin_twotone_pick("two")
    if change == "remove":
        ctrl.remove_spectrum("two")
    elif change == "alignment":
        ctrl.set_alignment("two", 0.1, 0.6)
    else:
        owner.dispose()
    assert owner.current_twotone_pick() is None
    with pytest.raises(FailedPreconditionError):
        context.plugin.erase_all.execute(context.session, None)
    if "two" in ctrl.state.spectrums:
        assert not ctrl.state.spectrums["two"].points_completed


def test_twotone_publication_failure_does_not_reopen_input(twotone_controller):
    from zcu_tools.gui.app.fluxdep.interactive import (
        FluxDepInteractiveOwner,
        FluxDepInteractivePorts,
    )
    from zcu_tools.gui.session.adapters.manual_owner_scheduler import (
        ManualOwnerScheduler,
    )

    ctrl = twotone_controller

    def fail_points(name, devs, freqs, page_state):
        raise OSError("publication unavailable")

    owner = FluxDepInteractiveOwner(
        ctrl.state,
        ctrl.bus,
        ManualOwnerScheduler(),
        ports=FluxDepInteractivePorts(
            background=None,
            publish_alignment=ctrl.set_alignment,
            link_alignment=ctrl.link_alignment,
            publish_points=fail_points,
            cross_selection_inputs=ctrl.cross_selection_inputs,
            publish_selection=ctrl.set_selection,
        ),
    )
    try:
        context = owner.begin_twotone_pick("two")
        with pytest.raises(OSError, match="publication unavailable"):
            owner.finish_twotone_pick()
        assert owner.current_twotone_pick() is None
        with pytest.raises(FailedPreconditionError):
            context.plugin.erase_all.execute(context.session, None)
    finally:
        owner.dispose()


@pytest.mark.parametrize("condition", ["missing", "type", "disposed"])
def test_onetone_begin_prerequisites(onetone_controller, condition):
    ctrl = onetone_controller
    name = "one"
    error = FailedPreconditionError
    if condition == "missing":
        name = "missing"
        error = InvalidInputError
    elif condition == "type":
        entry = ctrl.state.get_spectrum(name)
        ctrl.remove_spectrum(name)
        ctrl.state.put_spectrum(replace(entry, spec_type="TwoTone"))
    else:
        ctrl.interactive.dispose()
    with pytest.raises(error):
        ctrl.interactive.begin_onetone_pick(name)
