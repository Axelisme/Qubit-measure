"""One-tone selection actions for a captured-input interactive session."""

from __future__ import annotations

from zcu_tools.analysis.fluxdep.onetone import (
    OneToneInputs,
    OneTonePickResult,
    OneTonePickState,
    analyze_onetone_pick,
    pick_onetone_state,
)
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.interactive.plugin import Action, PluginDefinition


class OneTonePickPlugin(PluginDefinition[OneTonePickState, OneTonePickResult]):
    """Commit threshold changes from the local picker.

    inputs contains read-only captured spectrum and preprocessing.
    set_threshold computes a complete state at finite nonnegative prominence,
    translating ValueError to InvalidInputError without committing on failure.
    Inherited Session input closure rejects all terminal mutations.
    """

    inputs: OneToneInputs
    set_threshold: Action[OneTonePickState, float]

    def __init__(self, inputs: OneToneInputs, threshold: float = 1.0) -> None:
        """Seed the selection at a finite, non-boolean prominence in [0, 5].

        An invalid seed threshold raises ValueError. Finish builds native
        device/GHz points, including an empty selection.
        """
        seed = pick_onetone_state(inputs, threshold)

        def calculate(_state: OneTonePickState, value: float) -> OneTonePickState:
            try:
                return pick_onetone_state(inputs, value)
            except ValueError as exc:
                raise InvalidInputError(str(exc)) from exc

        action = Action(calculate)

        def can_finish(state: OneTonePickState) -> None:
            # Validate through the numerical owner before Session closes input.
            analyze_onetone_pick(inputs, state)

        PluginDefinition.__init__(
            self,
            plugin_id="onetone_pick",
            seed=seed,
            commands=(),
            can_finish=can_finish,
            build_result=lambda state: analyze_onetone_pick(inputs, state),
        )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "set_threshold", action)
