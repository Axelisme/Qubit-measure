"""Joint-cloud filter actions, undo and input closing through a Session."""

from functools import partial

import numpy as np
import pytest
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    analyze_cross_selection,
    project_cross_selection,
)
from zcu_tools.analysis.fluxdep.stroke import BrushPoint, BrushStroke, BrushTool
from zcu_tools.gui.app.fluxdep.cross_selection import CrossSelectionPlugin
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler


@pytest.fixture
def plugin():
    return CrossSelectionPlugin(
        CrossSelectionInputs(
            np.array([0.0, 0.5, 1.0, 0.5]),
            np.array([4.0, 4.5, 5.0, 4.5]),
            (),
            (0.0, 1.0),
            (4.0, 5.0),
        )
    )


def test_stroke_commits_once_with_single_undo(plugin):
    session = plugin.open(ManualOwnerScheduler())
    notifications = []
    session.subscribe(lambda: notifications.append(session.snapshot()))
    plugin.stroke.execute(session, BrushStroke((BrushPoint(0.5, 4.5),), 0.0, "erase"))
    assert len(notifications) == 1
    state = session.snapshot()
    np.testing.assert_array_equal(state.selected, [True, False, True, False])
    assert (state.width, state.mode) == (0.0, "erase")
    assert session.undo().selected.all()
    with pytest.raises(FailedPreconditionError):
        session.undo()


def test_tool_preserves_undo_and_reads_do_not_consume_it(plugin):
    session = plugin.open(ManualOwnerScheduler())
    plugin.set_tool.execute(session, BrushTool(0.02, "erase"))
    assert not session.can_undo()
    plugin.clear.execute(session, None)
    plugin.set_tool.execute(session, BrushTool(width=0.09, mode="select"))
    view = project_cross_selection(plugin.inputs, session.snapshot())
    assert view.removed_points.shape == (4, 2)
    assert session.can_undo()
    restored = session.undo()
    assert restored.selected.all()
    assert (restored.width, restored.mode) == (0.02, "erase")
    assert not session.can_undo()


def test_distance_perform_all_and_empty_are_nonterminal(plugin):
    session = plugin.open(ManualOwnerScheduler())
    plugin.set_min_distance.execute(session, 0.1)
    assert session.snapshot().min_distance == 0.1
    assert session.undo().min_distance == 0.0
    plugin.set_tool.execute(session, BrushTool(mode="erase"))
    plugin.perform_on_all.execute(session, None)
    assert not analyze_cross_selection(plugin.inputs, session.snapshot()).selected.any()
    plugin.set_tool.execute(session, BrushTool(mode="select"))
    plugin.perform_on_all.execute(session, None)
    assert session.snapshot().selected.all()


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(-0.1, id="negative-distance"),
        pytest.param(float("nan"), id="nonfinite-distance"),
        pytest.param(BrushTool(), id="empty-tool-update"),
        pytest.param(BrushTool(width=0.2), id="out-of-range-width"),
        pytest.param(
            BrushStroke((BrushPoint(0.0, 4.0), BrushPoint(1.0, 5.0)), 0.0, "erase"),
            id="moving-zero-width-stroke",
        ),
        pytest.param(
            BrushStroke((BrushPoint(0.0, 4.0), BrushPoint(1.0, 5.0)), 1e-6, "erase"),
            id="stroke-exceeds-sample-budget",
        ),
    ],
)
def test_invalid_action_preserves_state_and_history(
    plugin, payload: float | BrushTool | BrushStroke
):
    session = plugin.open(ManualOwnerScheduler())
    plugin.clear.execute(session, None)
    before = session.snapshot()
    if isinstance(payload, BrushTool):
        apply_edit = partial(plugin.set_tool.execute, session, payload)
    elif isinstance(payload, BrushStroke):
        apply_edit = partial(plugin.stroke.execute, session, payload)
    else:
        apply_edit = partial(plugin.set_min_distance.execute, session, payload)
    with pytest.raises(InvalidInputError):
        apply_edit()
    np.testing.assert_array_equal(session.snapshot().selected, before.selected)
    assert session.snapshot().min_distance == before.min_distance
    assert session.undo().selected.all()


def test_closed_input_rejects_actions(plugin):
    session = plugin.open(ManualOwnerScheduler())
    session.close_input()
    with pytest.raises(FailedPreconditionError):
        plugin.clear.execute(session, None)
    with pytest.raises(FailedPreconditionError):
        plugin.set_min_distance.execute(session, 0.1)
