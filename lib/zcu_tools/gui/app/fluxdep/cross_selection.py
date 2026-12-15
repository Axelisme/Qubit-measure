"""Brush and distance actions on the current cross-spectrum grids."""

from __future__ import annotations

from collections.abc import Callable, Mapping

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
    """Commit brush and distance changes from the local region editor.

    set_min_distance, stroke, perform_on_all and clear establish single Undo;
    set_tool preserves it. The input query supplies fresh grids and points.
    The app owner publishes changed regions and distance without closing input.
    ValueError from numeric transitions becomes InvalidInputError without commit.
    Session owns off-owner/input-closed gates. Each action's payload is typed.
    """

    set_min_distance: Action[CrossSelectionState, float]
    set_tool: Action[CrossSelectionState, BrushTool]
    stroke: Action[CrossSelectionState, BrushStroke]
    perform_on_all: Action[CrossSelectionState, None]
    clear: Action[CrossSelectionState, None]

    def __init__(
        self,
        read_inputs: Callable[[], CrossSelectionInputs],
        *,
        regions: Mapping[str, NDArray[np.bool_]] | None = None,
        min_distance: float = 0.0,
        brush_width: float = 0.05,
    ) -> None:
        """Seed with raw-grid regions and query current inputs for each action.

        Missing masks start all selected. min_distance and brush_width are
        finite nonnegative normalized values; brush_width is the radius.
        Invalid seeds raise ValueError. read_inputs runs on the Session owner
        and returns a detached numerical snapshot without plot backgrounds.
        """
        seed = make_cross_selection_state(
            read_inputs(), regions=regions, min_distance=min_distance, width=brush_width
        )

        distance: Action[CrossSelectionState, float] = Action(
            lambda state, value: _transition(
                lambda: set_cross_selection_distance(read_inputs(), state, value)
            )
        )
        tool: Action[CrossSelectionState, BrushTool] = Action(
            lambda state, value: _transition(
                lambda: set_cross_selection_tool(read_inputs(), state, value)
            ),
            record_undo=False,
        )
        stroke: Action[CrossSelectionState, BrushStroke] = Action(
            lambda state, value: _transition(
                lambda: stroke_cross_selection_state(read_inputs(), state, value)
            )
        )
        perform: Action[CrossSelectionState, None] = Action(
            lambda state, _: _transition(
                lambda: fill_cross_selection_state(
                    read_inputs(), state, select=state.mode == "select"
                )
            )
        )
        clear: Action[CrossSelectionState, None] = Action(
            lambda state, _: _transition(
                lambda: fill_cross_selection_state(read_inputs(), state, select=False)
            )
        )

        def can_finish(state: CrossSelectionState) -> None:
            analyze_cross_selection(read_inputs(), state)

        PluginDefinition.__init__(
            self,
            plugin_id="cross_selection",
            seed=seed,
            commands=(),
            can_finish=can_finish,
            build_result=lambda state: analyze_cross_selection(read_inputs(), state),
        )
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
