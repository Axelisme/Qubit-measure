"""Two-tone detector and brush actions for a captured spectrum."""

from __future__ import annotations

from collections.abc import Callable

from zcu_tools.analysis.fluxdep.stroke import BrushStroke
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickResult,
    TwoTonePickState,
    analyze_twotone_pick,
    fill_twotone_state,
    make_twotone_state,
    set_twotone_settings,
    stroke_twotone_state,
)
from zcu_tools.analysis.fluxdep.twotone.detect import (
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
    set_settings, stroke, erase_all and restore_all each establish one Undo;
    Erase all
    deselects every cell and Restore all selects every cell, regardless of mode.
    Actions translate numerical ValueError to InvalidInputError without commit.
    Session owns the input gate.
    """

    inputs: TwoToneInputs
    default_params: TwoToneDetectorParams
    set_settings: Action[TwoTonePickState, TwoToneDetectorParams]
    stroke: Action[TwoTonePickState, BrushStroke]
    erase_all: Action[TwoTonePickState, None]
    restore_all: Action[TwoTonePickState, None]

    def __init__(
        self,
        inputs: TwoToneInputs,
        params: TwoToneDetectorParams | None = None,
        *,
        page_state: TwoTonePickState | None = None,
    ) -> None:
        """Capture one spectrum and seed its mask and detector settings.

        Pass page_state to reopen a published mask and settings. Otherwise
        params overrides the detector defaults. An invalid mask or detector
        setting raises ValueError.
        """
        defaults = default_twotone_params(inputs)
        seed = (
            make_twotone_state(inputs, params=defaults if params is None else params)
            if page_state is None
            else set_twotone_settings(inputs, page_state, page_state.params)
        )

        settings: Action[TwoTonePickState, TwoToneDetectorParams] = Action(
            lambda state, params: _transition(
                lambda: set_twotone_settings(inputs, state, params)
            )
        )
        stroke: Action[TwoTonePickState, BrushStroke] = Action(
            lambda state, params: _transition(
                lambda: stroke_twotone_state(inputs, state, params)
            )
        )
        restore_all: Action[TwoTonePickState, None] = Action(
            lambda state, _: _transition(
                lambda: fill_twotone_state(inputs, state, select=True)
            )
        )
        erase_all: Action[TwoTonePickState, None] = Action(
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
        object.__setattr__(self, "stroke", stroke)
        object.__setattr__(self, "erase_all", erase_all)
        object.__setattr__(self, "restore_all", restore_all)


def _transition(compute: Callable[[], TwoTonePickState]) -> TwoTonePickState:
    try:
        return compute()
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from exc
