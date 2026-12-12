"""Two-tone detector and brush actions for a captured spectrum."""

from __future__ import annotations

from collections.abc import Callable

from zcu_tools.analysis.fluxdep.stroke import BrushStroke, BrushTool
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickResult,
    TwoTonePickState,
    TwoToneSettings,
    analyze_twotone_pick,
    fill_twotone_state,
    make_twotone_state,
    set_twotone_settings,
    set_twotone_tool,
    stroke_twotone_state,
)
from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneInputs
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.interactive import Action, PluginDefinition


class TwoTonePickPlugin(PluginDefinition[TwoTonePickState, TwoTonePickResult]):
    """Commit brush and detector transitions from the local picker.

    inputs is the captured numerical input. set_settings, stroke,
    perform_on_all and clear establish undo; set_tool preserves its history.
    Actions translate numerical ValueError to InvalidInputError without commit.
    Session owns the input gate.
    """

    inputs: TwoToneInputs
    set_settings: Action[TwoTonePickState, TwoToneSettings]
    set_tool: Action[TwoTonePickState, BrushTool]
    stroke: Action[TwoTonePickState, BrushStroke]
    perform_on_all: Action[TwoTonePickState, None]
    clear: Action[TwoTonePickState, None]

    def __init__(
        self, inputs: TwoToneInputs, threshold: float = 1.0, brush_width: float = 0.05
    ) -> None:
        """Start with an empty selection at the supplied detector threshold and brush width.

        The threshold is dimensionless and the width is a normalized radius.
        Invalid seeds raise ValueError. perform_on_all uses the current mode;
        clear always erases. Finish computes sorted native points and closes
        input, including for a successful empty selection.
        """
        seed = make_twotone_state(inputs, threshold=threshold, width=brush_width)
        # GUI sampling starts fresh; the numerical/Notebook seed remains all-selected.
        seed.mask.fill(False)

        settings: Action[TwoTonePickState, TwoToneSettings] = Action(
            lambda state, params: _transition(
                lambda: set_twotone_settings(inputs, state, params)
            )
        )
        tool: Action[TwoTonePickState, BrushTool] = Action(
            lambda state, params: _transition(
                lambda: set_twotone_tool(inputs, state, params)
            ),
            record_undo=False,
        )
        stroke: Action[TwoTonePickState, BrushStroke] = Action(
            lambda state, params: _transition(
                lambda: stroke_twotone_state(inputs, state, params)
            )
        )
        perform: Action[TwoTonePickState, None] = Action(
            lambda state, _: _transition(
                lambda: fill_twotone_state(inputs, state, select=state.mode == "select")
            )
        )
        clear: Action[TwoTonePickState, None] = Action(
            lambda state, _: _transition(
                lambda: fill_twotone_state(inputs, state, select=False)
            )
        )

        def can_finish(state: TwoTonePickState) -> None:
            analyze_twotone_pick(inputs, state)

        PluginDefinition.__init__(
            self,
            plugin_id="twotone_pick",
            seed=seed,
            commands=(),
            can_finish=can_finish,
            build_result=lambda state: analyze_twotone_pick(inputs, state),
        )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "set_settings", settings)
        object.__setattr__(self, "set_tool", tool)
        object.__setattr__(self, "stroke", stroke)
        object.__setattr__(self, "perform_on_all", perform)
        object.__setattr__(self, "clear", clear)


def _transition(compute: Callable[[], TwoTonePickState]) -> TwoTonePickState:
    try:
        return compute()
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from exc
