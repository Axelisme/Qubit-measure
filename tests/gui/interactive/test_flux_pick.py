"""Shared line-picking behavior through actions, commands and owner delivery."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.alignment import FluxAlignment
from zcu_tools.analysis.fluxdep.line_state import (
    FluxPickInputs,
    FluxPickState,
    analyze_flux_pick,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.interactive.flux_pick import SharedFluxPickPlugin
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler


@pytest.fixture
def plugin():
    devs = np.linspace(-5.0, 5.0, 60)
    freqs = np.linspace(4.0, 5.0, 30)
    signals = np.asarray(
        np.exp(-(devs[:, None] ** 2)) * np.ones((1, 30)), dtype=np.complex128
    )
    inputs = FluxPickInputs(signals, devs, freqs)
    return SharedFluxPickPlugin(
        inputs,
        FluxPickState(flux_half=0.0, flux_int=2.0),
        build_result=lambda state: analyze_flux_pick(inputs, state),
    )


def test_actions_commands_and_undo_share_one_state(plugin):
    session = plugin.open(ManualOwnerScheduler())
    after_gui = plugin.actions.set_lines.execute(session, (0.5, 2.0))
    plugin.execute_command(session, "move_line", {"role": "integer", "position": 3.0})
    assert session.snapshot().flux_half == after_gui.flux_half
    assert session.snapshot().flux_int == 3.0
    assert session.undo() == after_gui
    assert session.undo() == plugin.seed
    assert session.redo() == after_gui
    plugin.execute_command(session, "set_conjugate", {"enabled": True})
    plugin.execute_command(session, "move_line", {"role": "half", "position": 1.0})
    assert session.snapshot().flux_int == 2.5
    plugin.execute_command(session, "swap_lines", {})
    result = plugin.build_result(session.snapshot())
    assert (result.flux_half, result.flux_int, result.flux_period) == (2.5, 1.0, 3.0)
    session.close_input()
    with pytest.raises(FailedPreconditionError):
        plugin.execute_command(session, "swap_lines", {})


def test_move_command_does_not_push_apart_and_swap_keeps_close_lines(plugin):
    session = plugin.open(ManualOwnerScheduler())
    plugin.execute_command(session, "move_line", {"role": "half", "position": 1.9375})
    assert session.snapshot().flux_half == 1.9375
    plugin.execute_command(session, "set_conjugate", {"enabled": True})
    plugin.execute_command(session, "move_line", {"role": "half", "position": 1.96875})
    plugin.execute_command(session, "swap_lines", {})
    result = plugin.build_result(session.snapshot())
    assert (result.flux_half, result.flux_int, result.flux_period) == (
        2.03125,
        1.96875,
        0.125,
    )


@pytest.mark.parametrize("invalid", [(2.0, 2.0), (2.0, float("inf"))])
def test_set_lines_accepts_close_pair_and_rejects_invalid_pair_without_undo_loss(
    plugin, invalid
):
    session = plugin.open(ManualOwnerScheduler())
    previous = session.snapshot()
    committed = plugin.actions.set_lines.execute(session, (0.0, 0.0625))
    assert (committed.flux_half, committed.flux_int) == (0.0, 0.0625)
    with pytest.raises(InvalidInputError):
        plugin.actions.set_lines.execute(session, invalid)
    assert session.snapshot() == committed
    assert session.undo() == previous


@pytest.mark.parametrize("magnitude_only", [False, True])
def test_auto_align_compares_complex_iq_in_either_display(magnitude_only: bool) -> None:
    # A strong phase is mirrored about 0.4, a weak dip in the magnitude about 0.6.
    devs = np.linspace(-5.0, 5.0, 51)
    freqs = np.linspace(4.0, 5.0, 41)
    line = 4.2 + 0.03 * (devs[:, None] - 0.6) ** 2
    dip = 0.02 / (1 + ((freqs - line) / 0.05) ** 2)
    phase = 0.2 * (devs[:, None] - 0.4) ** 2
    signals = np.asarray(np.exp(1j * phase) * (1 - dip), dtype=np.complex128)
    seed = FluxPickState(flux_half=0.6, flux_int=-4.0, magnitude_only=magnitude_only)
    picker = SharedFluxPickPlugin(
        FluxPickInputs(signals, devs, freqs),
        seed,
        build_result=lambda state: state,
    )

    found = picker.calculate_alignment(seed)

    assert found.half == pytest.approx(0.4, abs=0.06)


def _run_now(compute, on_done, on_error):
    on_done(compute())


def test_auto_align_moves_one_line_and_explains_the_other_until_the_next_edit(plugin):
    session = plugin.open(ManualOwnerScheduler())
    plugin.bind_background(_run_now)
    plugin.actions.set_lines.execute(session, (0.2, 3.0))

    plugin.start_alignment(session)

    aligned = session.snapshot()
    assert aligned.flux_half == pytest.approx(0.0, abs=0.1)
    assert aligned.flux_int == 3.0
    reason = plugin.info()["alignment_error"]
    assert reason is not None
    assert reason.startswith("no clear mirror symmetry for integer flux")
    plugin.actions.set_lines.execute(session, (0.0, 2.0))
    assert plugin.info()["alignment_error"] is None


def test_auto_align_without_any_symmetry_adds_no_undo_step(plugin):
    session = plugin.open(ManualOwnerScheduler())
    plugin.bind_background(_run_now)
    session.commit(
        lambda state: replace(state, flux_half=-3.0, flux_int=3.0), record_undo=False
    )

    plugin.start_alignment(session)

    assert len(plugin.info()["alignment_error"].splitlines()) == 2
    assert (session.snapshot().flux_half, session.snapshot().flux_int) == (-3.0, 3.0)
    assert not session.can_undo()


def test_auto_align_compares_the_signal_selected_by_align_on() -> None:
    # The phase drifts across the scan; the magnitude is mirrored about 0.
    devs = np.linspace(-5.0, 5.0, 61)
    freqs = np.linspace(4.0, 5.0, 30)
    dip = np.exp(-(devs[:, None] ** 2)) * np.ones((1, 30))
    signals = np.asarray((1 - 0.5 * dip) * np.exp(1j * devs[:, None]), np.complex128)
    picker = SharedFluxPickPlugin(
        FluxPickInputs(signals, devs, freqs),
        FluxPickState(flux_half=0.2, flux_int=3.0),
        onetone=True,
        build_result=lambda state: state,
    )

    iq = picker.calculate_alignment(picker.seed)
    magnitude = picker.calculate_alignment(
        replace(picker.seed, align_signal="magnitude")
    )

    assert iq.half is None
    assert magnitude.half == pytest.approx(0.0, abs=0.1)


@pytest.mark.parametrize("meets", [False, True])
def test_auto_align_commits_close_lines_but_keeps_lines_that_would_meet(plugin, meets):
    # The integer line stays at 2.0 when it does not align.
    found = (
        FluxAlignment(2.0, None, ("integer stayed",))
        if meets
        else FluxAlignment(0.0, 0.0625, ())
    )

    class CalculatedAlignment(SharedFluxPickPlugin[FluxPickState]):
        def calculate_alignment(self, state: FluxPickState) -> FluxAlignment:
            return found

    picker = CalculatedAlignment(plugin.inputs, plugin.seed, build_result=lambda s: s)
    session = picker.open(ManualOwnerScheduler())

    picker.bind_background(_run_now)
    picker.execute_command(session, "auto_align", {})
    assert not picker.alignment_busy
    if not meets:
        assert picker.info()["alignment_error"] is None
        assert (session.snapshot().flux_half, session.snapshot().flux_int) == (
            0.0,
            0.0625,
        )
        assert session.undo() == picker.seed
    else:
        assert picker.info()["alignment_error"] == (
            "integer stayed\naligning would put both lines on the same bias"
        )
        assert session.snapshot() == picker.seed
        assert not session.can_undo()


@pytest.mark.parametrize(
    "params",
    [
        {"role": "unknown", "position": 1.0},
        {"role": "half", "position": 2.0},
        {"role": "half", "position": float("nan")},
        {"role": "half", "position": True},
    ],
)
def test_invalid_move_preserves_state_and_undo(plugin, params):
    session = plugin.open(ManualOwnerScheduler())
    start = session.snapshot()
    committed = plugin.actions.set_lines.execute(session, (0.5, 2.0))
    with pytest.raises(InvalidInputError):
        plugin.execute_command(session, "move_line", params)
    assert session.snapshot() == committed
    assert session.undo() == start


def test_unbound_alignment_fails_without_leaving_busy(plugin):
    session = plugin.open(ManualOwnerScheduler())
    start = session.snapshot()
    with pytest.raises(FailedPreconditionError, match="background"):
        plugin.start_alignment(session)
    assert plugin.alignment_busy is False
    assert session.snapshot() == start


def test_single_flight_owner_delivery_and_terminal_late_result(plugin):
    owner = ManualOwnerScheduler()
    session = plugin.open(owner)
    session.commit(lambda state: replace(state, flux_half=0.2), record_undo=False)
    deliveries: list[Callable[[], None]] = []
    computed_values: list[object] = []

    def submit(compute, on_done, on_error):
        value = compute()
        computed_values.append(value)
        deliveries.append(lambda: on_done(value))

    plugin.bind_background(submit)
    plugin.start_alignment(session)
    assert plugin.alignment_busy
    with pytest.raises(FailedPreconditionError, match="already"):
        plugin.start_alignment(session)
    start = session.snapshot()
    assert start == replace(plugin.seed, flux_half=0.2)
    calculated = computed_values.pop()
    assert isinstance(calculated, FluxAlignment)
    assert calculated.half is not None
    assert calculated.integer is None

    plugin.actions.set_lines.execute(session, (1.0, 2.0))
    plugin.execute_command(session, "set_conjugate", {"enabled": True})
    session.commit(lambda state: replace(state, magnitude_only=True))
    latest = session.snapshot()
    assert latest == FluxPickState(
        flux_half=1.0, flux_int=2.0, conjugate=True, magnitude_only=True
    )
    assert plugin.alignment_busy
    owner.post(deliveries.pop())
    assert session.snapshot() == latest
    owner.pump_all()
    aligned = session.snapshot()
    # The line that did not align keeps its latest position, not the captured one.
    assert (aligned.flux_half, aligned.flux_int) == (calculated.half, 2.0)
    assert aligned.conjugate is latest.conjugate
    assert aligned.magnitude_only is latest.magnitude_only
    assert not plugin.alignment_busy
    assert session.undo() == latest
    plugin.start_alignment(session)
    session.close_input()
    committed = session.snapshot()
    owner.post(deliveries.pop())
    owner.pump_all()
    assert session.snapshot() == committed
    assert not plugin.alignment_busy


def test_submission_failure_recovers_input(plugin):
    session = plugin.open(ManualOwnerScheduler())

    def fail_submission(compute, on_done, on_error):
        raise RuntimeError("pool unavailable")

    plugin.bind_background(fail_submission)
    with pytest.raises(RuntimeError, match="pool unavailable"):
        plugin.start_alignment(session)
    assert not plugin.alignment_busy
    assert plugin.info()["alignment_error"] == "pool unavailable"
    plugin.actions.set_lines.execute(session, (1.0, 2.0))
    assert session.snapshot().flux_half == 1.0
