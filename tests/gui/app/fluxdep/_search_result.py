"""Complete synthetic numeric results for application lifecycle tests."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep.search import (
    DatabaseSearchResult,
    ExplainedPoints,
    ParamBounds,
    TransitionPoints,
)
from zcu_tools.gui.app.fluxdep.services.fit import SearchInput


def perfect_fit_for_capture(inputs: SearchInput) -> DatabaseSearchResult:
    """Build a successful synthetic result in the captured point order."""
    return perfect_fit_result(
        np.concatenate([group.fluxs for group in inputs.points]),
        np.concatenate([group.freqs for group in inputs.points]),
        inputs.bounds,
    )


def perfect_fit_result(
    fluxs: NDArray[np.float64],
    freqs: NDArray[np.float64],
    bounds: ParamBounds,
) -> DatabaseSearchResult:
    """Return one (5, 1, 0.5) candidate matching paired flux/GHz points exactly.

    All points are explained by transition 0-1.
    Arrays are detached from the caller. bounds retains the captured input.
    """
    return DatabaseSearchResult(
        params=(5.0, 1.0, 0.5),
        score=0.25,
        next_best=None,
        entry_scores=np.array([0.25]),
        entry_params=np.array([[5.0, 1.0, 0.5]]),
        fluxs=fluxs.copy(),
        freqs=freqs.copy(),
        predicted_freqs=freqs.copy(),
        bounds=bounds,
        transition_indices=np.zeros(freqs.size, dtype=np.intp),
        explained=ExplainedPoints(
            freqs.size, freqs.size, (TransitionPoints("transitions 0-1", freqs.size),)
        ),
    )
