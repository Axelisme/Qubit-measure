"""Brush and distance actions for a captured joint point cloud."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    CrossSelectionResult,
    CrossSelectionState,
    analyze_cross_selection,
    fill_cross_selection_state,
    make_cross_selection_state,
    set_cross_selection_distance,
    set_cross_selection_tool,
    stroke_cross_selection_state,
)
from zcu_tools.analysis.fluxdep.stroke import BrushStroke, BrushTool
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.interactive import Action, PluginDefinition


class CrossSelectionPlugin(PluginDefinition[CrossSelectionState, CrossSelectionResult]):
    """Commit brush and distance changes from the local joint-cloud filter.

    inputs owns read-only calibrated-flux/GHz numerical data. set_min_distance,
    stroke, perform_on_all and clear establish single Undo; set_tool preserves it.
    The app owner applies the selection without terminal finish.
    ValueError from numeric transitions becomes InvalidInputError without commit.
    Session owns off-owner/input-closed gates. Each action's payload is typed.
    """

    inputs: CrossSelectionInputs
    set_min_distance: Action[CrossSelectionState, float]
    set_tool: Action[CrossSelectionState, BrushTool]
    stroke: Action[CrossSelectionState, BrushStroke]
    perform_on_all: Action[CrossSelectionState, None]
    clear: Action[CrossSelectionState, None]

    def __init__(
        self,
        inputs: CrossSelectionInputs,
        *,
        selected: NDArray[np.bool_] | None = None,
        min_distance: float = 0.0,
        brush_width: float = 0.05,
    ) -> None:
        """Start with the supplied full-cloud mask in inputs' cloud order.

        selected=None starts all-selected. min_distance and brush_width are
        finite normalized values in [0, 0.1]; brush_width is a radius.
        Invalid seeds raise ValueError. Owner Apply synchronously analyzes
        the snapshot without calling finish.
        """
        seed = make_cross_selection_state(
            inputs, selected=selected, min_distance=min_distance, width=brush_width
        )

        distance: Action[CrossSelectionState, float] = Action(
            lambda state, value: _transition(
                lambda: set_cross_selection_distance(inputs, state, value)
            )
        )
        tool: Action[CrossSelectionState, BrushTool] = Action(
            lambda state, value: _transition(
                lambda: set_cross_selection_tool(inputs, state, value)
            ),
            record_undo=False,
        )
        stroke: Action[CrossSelectionState, BrushStroke] = Action(
            lambda state, value: _transition(
                lambda: stroke_cross_selection_state(inputs, state, value)
            )
        )
        perform: Action[CrossSelectionState, None] = Action(
            lambda state, _: _transition(
                lambda: fill_cross_selection_state(
                    inputs, state, select=state.mode == "select"
                )
            )
        )
        clear: Action[CrossSelectionState, None] = Action(
            lambda state, _: _transition(
                lambda: fill_cross_selection_state(inputs, state, select=False)
            )
        )

        def can_finish(state: CrossSelectionState) -> None:
            analyze_cross_selection(inputs, state)

        PluginDefinition.__init__(
            self,
            plugin_id="cross_selection",
            seed=seed,
            commands=(),
            can_finish=can_finish,
            build_result=lambda state: analyze_cross_selection(inputs, state),
        )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "set_min_distance", distance)
        object.__setattr__(self, "set_tool", tool)
        object.__setattr__(self, "stroke", stroke)
        object.__setattr__(self, "perform_on_all", perform)
        object.__setattr__(self, "clear", clear)


def _transition(compute: Callable[[], CrossSelectionState]) -> CrossSelectionState:
    try:
        return compute()
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from exc
