"""Joint-cloud filter actions, undo and input closing through a Session."""

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    CrossSelectionSpectrum,
)
from zcu_tools.analysis.fluxdep.stroke import (
    BrushPoint,
    BrushStroke,
)
from zcu_tools.gui.app.fluxdep.cross_selection import CrossSelectionPlugin, RegionStroke
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler


@pytest.fixture
def plugin():
    spectrum = CrossSelectionSpectrum(
        "a",
        np.array([0.0, 0.5, 1.0]),
        np.array([4.0, 4.5, 5.0]),
        0.0,
        1.0,
        {
            "dev_values": np.array([0.0, 0.5, 1.0, 0.5]),
            "freqs": np.array([4.0, 4.5, 5.0, 4.5]),
        },
    )
    inputs = CrossSelectionInputs((spectrum,), (), (0.0, 1.0), (4.0, 5.0))
    return CrossSelectionPlugin(lambda: inputs)


def test_stroke_commits_once_and_replays_with_undo_and_redo(plugin):
    session = plugin.open(ManualOwnerScheduler())
    notifications = []
    session.subscribe(lambda: notifications.append(session.snapshot()))
    plugin.stroke.execute(
        session,
        RegionStroke(BrushStroke((BrushPoint(0.5, 4.5),), (0.1, 0.1), "erase"), ("a",)),
    )
    assert len(notifications) == 1
    state = session.snapshot()
    np.testing.assert_array_equal(
        plugin.build_result(state).point_mask, [True, False, True, False]
    )
    assert plugin.build_result(session.undo()).point_mask.all()
    with pytest.raises(FailedPreconditionError):
        session.undo()
    assert not plugin.build_result(session.redo()).point_mask[1]


def test_global_selection_actions_are_nonterminal(plugin):
    session = plugin.open(ManualOwnerScheduler())
    plugin.erase_all.execute(session, ("a",))
    assert not plugin.build_result(session.snapshot()).point_mask.any()
    plugin.restore_all.execute(session, ("a",))
    assert plugin.build_result(session.snapshot()).point_mask.all()


@pytest.mark.parametrize(
    "payload",
    [
        RegionStroke(BrushStroke((), (0.1, 0.1), "erase"), ("a",)),
        RegionStroke(
            BrushStroke((BrushPoint(0.5, 4.5),), (0.1, 0.1), "erase"), ("missing",)
        ),
    ],
)
def test_invalid_action_preserves_state_and_history(plugin, payload: RegionStroke):
    session = plugin.open(ManualOwnerScheduler())
    plugin.erase_all.execute(session, ("a",))
    before = session.snapshot()
    with pytest.raises(InvalidInputError):
        plugin.stroke.execute(session, payload)
    np.testing.assert_array_equal(session.snapshot().regions["a"], before.regions["a"])
    assert plugin.build_result(session.undo()).point_mask.all()


def test_closed_input_rejects_actions(plugin):
    session = plugin.open(ManualOwnerScheduler())
    session.close_input()
    with pytest.raises(FailedPreconditionError):
        plugin.erase_all.execute(session, ("a",))
