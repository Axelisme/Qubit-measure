"""Brush actions on the current cross-spectrum grids."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    CrossSelectionResult,
    CrossSelectionState,
    analyze_cross_selection,
    fill_cross_selection_state,
    make_cross_selection_state,
    stroke_cross_selection_state,
)
from zcu_tools.analysis.fluxdep.stroke import BrushStroke
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.interactive import Action, PluginDefinition


@dataclass(frozen=True, slots=True)
class RegionStroke:
    """One release payload: calibrated flux/GHz stroke and target spectrum names."""

    stroke: BrushStroke
    names: tuple[str, ...]


class CrossSelectionPlugin(PluginDefinition[CrossSelectionState, CrossSelectionResult]):
    """Commit one Undo step per stroke or fill on the named spectra.

    The input query supplies fresh grids and points. Unknown names, invalid
    masks or bad geometry become InvalidInputError without commit. Session owns
    the owner-thread and input-closed gates; the app owner publishes regions.
    """

    stroke: Action[CrossSelectionState, RegionStroke]
    erase_all: Action[CrossSelectionState, Sequence[str]]
    restore_all: Action[CrossSelectionState, Sequence[str]]

    def __init__(
        self,
        read_inputs: Callable[[], CrossSelectionInputs],
        *,
        regions: Mapping[str, NDArray[np.bool_]] | None = None,
    ) -> None:
        """Seed detached regions, all selected when missing; reject invalid masks.

        read_inputs runs on the Session owner and returns current grids and points.
        """
        seed = make_cross_selection_state(read_inputs(), regions=regions)
        stroke: Action[CrossSelectionState, RegionStroke] = Action(
            lambda state, value: _transition(
                lambda: stroke_cross_selection_state(
                    read_inputs(), state, value.stroke, value.names
                )
            )
        )
        erase = self._fill_action(read_inputs, select=False)
        restore = self._fill_action(read_inputs, select=True)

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
        object.__setattr__(self, "stroke", stroke)
        object.__setattr__(self, "erase_all", erase)
        object.__setattr__(self, "restore_all", restore)

    @staticmethod
    def _fill_action(
        read_inputs: Callable[[], CrossSelectionInputs], *, select: bool
    ) -> Action[CrossSelectionState, Sequence[str]]:
        return Action(
            lambda state, names: _transition(
                lambda: fill_cross_selection_state(
                    read_inputs(), state, names, select=select
                )
            )
        )


def _transition(compute: Callable[[], CrossSelectionState]) -> CrossSelectionState:
    try:
        return compute()
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from exc
