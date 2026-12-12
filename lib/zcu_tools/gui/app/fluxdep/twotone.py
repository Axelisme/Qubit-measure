"""Two-tone detector and brush actions for a captured spectrum."""

from __future__ import annotations

from collections.abc import Callable

from zcu_tools.analysis.fluxdep.stroke import BrushStroke, BrushTool
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickResult,
    TwoTonePickState,
    analyze_twotone_pick,
    fill_twotone_state,
    make_twotone_state,
    set_twotone_settings,
    set_twotone_tool,
    stroke_twotone_state,
)
from zcu_tools.analysis.fluxdep.twotone_detect import (
    TwoToneDetectorParams,
    TwoToneInputs,
    default_twotone_params,
)
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.interactive import Action, PluginDefinition


class TwoTonePickPlugin(PluginDefinition[TwoTonePickState, TwoTonePickResult]):
    """Commit brush and detector transitions from the local picker.

    inputs is the captured numerical input. default_params contains the
    spectrum-specific starting settings, even when params overrides the seed.
    set_settings, stroke,
    perform_on_all and clear establish undo; set_tool preserves its history.
    Actions translate numerical ValueError to InvalidInputError without commit.
    Session owns the input gate.
    """

    inputs: TwoToneInputs
    default_params: TwoToneDetectorParams
    set_settings: Action[TwoTonePickState, TwoToneDetectorParams]
    set_tool: Action[TwoTonePickState, BrushTool]
    stroke: Action[TwoTonePickState, BrushStroke]
    perform_on_all: Action[TwoTonePickState, None]
    clear: Action[TwoTonePickState, None]

    def __init__(
        self,
        inputs: TwoToneInputs,
        params: TwoToneDetectorParams | None = None,
        brush_width: float = 0.05,
    ) -> None:
        """Capture one spectrum and seed the picker with params and brush radius.

        Pass params to override the spectrum's default detector settings.
        The width is a normalized radius. An invalid width or detector setting
        raises ValueError. Perform on all uses the current mode; clear always
        erases. Finish uses the input's detector cache and closes input after
        returning sorted native points.
        """
        defaults = default_twotone_params(inputs)
        seed = make_twotone_state(
            inputs, params=defaults if params is None else params, width=brush_width
        )

        settings: Action[TwoTonePickState, TwoToneDetectorParams] = Action(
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
        object.__setattr__(self, "default_params", defaults)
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
