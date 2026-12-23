"""The plugin's typed action and declared command share one commit rule."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pytest
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.interactive import Action, Command, PluginDefinition, Session
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler


@dataclass(frozen=True)
class Pick:
    half: float
    integer: float


def _plugin() -> tuple[
    PluginDefinition[Pick, tuple[float, float]], Action[Pick, float]
]:
    def move(state: Pick, position: float) -> Pick:
        if position >= state.integer:
            raise ValueError("half must precede integer")
        return Pick(position, state.integer)

    action = Action[Pick, float](move)

    def move_half(session: Session[Pick], params: Mapping[str, object]) -> Pick:
        position = params["position"]
        assert isinstance(position, float)
        return action.execute(session, position)

    command = Command[Pick]("move_half", move_half)

    def can_finish(state: Pick) -> None:
        if state.half == 0:
            raise FailedPreconditionError("pick a half line")

    return (
        PluginDefinition(
            "flux-pick",
            Pick(0, 10),
            (command,),
            can_finish,
            lambda state: (state.half, state.integer),
        ),
        action,
    )


def test_gui_typed_action_and_command_use_one_state_transition() -> None:
    plugin, action = _plugin()
    session = plugin.open(ManualOwnerScheduler())
    notifications: list[Pick] = []
    session.subscribe(lambda: notifications.append(session.snapshot()))

    action.execute(session, 2.0)
    plugin.execute_command(session, "move_half", {"position": 3.0})
    assert notifications == [Pick(2.0, 10), Pick(3.0, 10)]
    assert plugin.finish(session) == (3.0, 10)
    with pytest.raises(FailedPreconditionError):
        action.execute(session, 4.0)


def test_invalid_action_and_unavailable_finish_do_not_close_or_partially_write() -> (
    None
):
    plugin, action = _plugin()
    session = plugin.open(ManualOwnerScheduler())
    with pytest.raises(FailedPreconditionError, match="pick a half"):
        plugin.finish(session)
    with pytest.raises(ValueError, match="half must precede"):
        plugin.execute_command(session, "move_half", {"position": 11.0})
    assert session.snapshot() == Pick(0, 10)
    assert action.execute(session, 2.0) == Pick(2.0, 10)
    with pytest.raises(InvalidInputError, match="unknown interactive command"):
        plugin.execute_command(session, "not_declared", {})


def test_result_failure_leaves_terminal_gate_closed() -> None:
    plugin, _ = _plugin()

    def fail_result(state: Pick) -> tuple[float, float]:
        raise RuntimeError("result failed")

    broken = PluginDefinition(
        plugin.plugin_id,
        Pick(2, 10),
        plugin.commands,
        plugin.can_finish,
        fail_result,
    )
    session = broken.open(ManualOwnerScheduler())
    with pytest.raises(RuntimeError, match="result failed"):
        broken.finish(session)
    with pytest.raises(FailedPreconditionError):
        plugin.execute_command(session, "move_half", {"position": 3.0})


def test_duplicate_commands_rejected_before_open() -> None:
    plugin, _ = _plugin()
    with pytest.raises(ValueError, match="duplicate"):
        PluginDefinition(
            "flux-pick",
            Pick(1, 10),
            plugin.commands * 2,
            plugin.can_finish,
            plugin.build_result,
        )
