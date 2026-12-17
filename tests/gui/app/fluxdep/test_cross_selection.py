"""Joint-cloud filter actions, undo and input closing through a Session."""

from functools import partial

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    CrossSelectionSpectrum,
)
from zcu_tools.analysis.fluxdep.stroke import (
    BrushPoint,
    BrushTool,
    NormalizedBrushStroke,
)
from zcu_tools.gui.app.fluxdep.cross_selection import CrossSelectionPlugin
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


def test_stroke_commits_once_with_single_undo(plugin):
    session = plugin.open(ManualOwnerScheduler())
    notifications = []
    session.subscribe(lambda: notifications.append(session.snapshot()))
    plugin.stroke.execute(
        session, NormalizedBrushStroke((BrushPoint(0.5, 4.5),), 0.0, "erase")
    )
    assert len(notifications) == 1
    state = session.snapshot()
    np.testing.assert_array_equal(
        plugin.build_result(state).point_mask, [True, False, True, False]
    )
    assert (state.width, state.mode) == (0.0, "erase")
    assert plugin.build_result(session.undo()).point_mask.all()
    with pytest.raises(FailedPreconditionError):
        session.undo()


def test_tool_preserves_undo_and_reads_do_not_consume_it(plugin):
    session = plugin.open(ManualOwnerScheduler())
    plugin.set_tool.execute(session, BrushTool(0.02, "erase"))
    assert not session.can_undo()
    plugin.erase_all.execute(session, None)
    plugin.set_tool.execute(session, BrushTool(width=0.09, mode="select"))
    assert not plugin.build_result(session.snapshot()).point_mask.any()
    assert session.can_undo()
    restored = session.undo()
    assert plugin.build_result(restored).point_mask.all()
    assert (restored.width, restored.mode) == (0.02, "erase")
    assert not session.can_undo()


def test_distance_and_global_selection_are_nonterminal(plugin):
    session = plugin.open(ManualOwnerScheduler())
    plugin.set_min_distance.execute(session, 0.1)
    assert session.snapshot().min_distance == 0.1
    assert session.undo().min_distance == 0.0
    plugin.set_tool.execute(session, BrushTool(mode="select"))
    plugin.erase_all.execute(session, None)
    assert not plugin.build_result(session.snapshot()).point_mask.any()
    plugin.set_tool.execute(session, BrushTool(mode="erase"))
    plugin.restore_all.execute(session, None)
    assert plugin.build_result(session.snapshot()).point_mask.all()


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(-0.1, id="negative-distance"),
        pytest.param(float("nan"), id="nonfinite-distance"),
        pytest.param(BrushTool(), id="empty-tool-update"),
        pytest.param(BrushTool(width=float("inf")), id="nonfinite-width"),
        pytest.param(NormalizedBrushStroke((), 0.0, "erase"), id="empty-stroke"),
    ],
)
def test_invalid_action_preserves_state_and_history(
    plugin, payload: float | BrushTool | NormalizedBrushStroke
):
    session = plugin.open(ManualOwnerScheduler())
    plugin.erase_all.execute(session, None)
    before = session.snapshot()
    if isinstance(payload, BrushTool):
        apply_edit = partial(plugin.set_tool.execute, session, payload)
    elif isinstance(payload, NormalizedBrushStroke):
        apply_edit = partial(plugin.stroke.execute, session, payload)
    else:
        apply_edit = partial(plugin.set_min_distance.execute, session, payload)
    with pytest.raises(InvalidInputError):
        apply_edit()
    np.testing.assert_array_equal(session.snapshot().regions["a"], before.regions["a"])
    assert session.snapshot().min_distance == before.min_distance
    assert plugin.build_result(session.undo()).point_mask.all()


def test_closed_input_rejects_actions(plugin):
    session = plugin.open(ManualOwnerScheduler())
    session.close_input()
    with pytest.raises(FailedPreconditionError):
        plugin.erase_all.execute(session, None)
    with pytest.raises(FailedPreconditionError):
        plugin.set_min_distance.execute(session, 0.1)
