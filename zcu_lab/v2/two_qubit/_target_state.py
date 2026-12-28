"""Target state of the two-line drive and the readout pair that shows its return."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from zcu_tools.experiment.v2.utils.populations import estimate_population

from ._readout import PairStats

QubitState = Literal["g", "e"]
TargetState = Literal["gg", "ge", "eg", "ee"]
"""State of Qubit1, then Qubit2, before the two-line drive."""


def return_outcome(target: TargetState) -> tuple[QubitState, QubitState]:
    """Return Qubit1 and Qubit2 labels after double Xπ exchanges g and e."""
    return ("e" if target[0] == "g" else "g", "e" if target[1] == "g" else "g")


def return_population(
    stats: PairStats, target: TargetState, *, correct: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate the unchanged target's terminal fraction and shot SEM on the scan grid."""
    first, second = return_outcome(target)
    return estimate_population(
        stats.q1.g if first == "g" else stats.q1.e,
        stats.q2.g if second == "g" else stats.q2.e,
        correct=correct,
    )


def return_fit_errors(
    stats: PairStats, target: TargetState, *, correct: bool = True
) -> NDArray[np.float64]:
    """Return positive fit errors, including points where all shots agree.

    Add half a count to the return outcome and split the other half among the
    remaining outcomes before propagating shot noise. Use return_population for
    unsmoothed values and plotted SEM. Zero shots give infinite fit error and
    unmeasured points remain NaN.
    """
    first, second = return_outcome(target)
    added = np.full(stats.shape[-2:], 0.5 / (np.prod(stats.shape[-2:]) - 1))
    added[stats.q1.labels.index(first), stats.q2.labels.index(second)] = 0.5
    smoothed = PairStats(stats.count + added, classes=stats.classes)
    _, sem = return_population(smoothed, target, correct=correct)
    shots = stats.count.sum(axis=(-2, -1))
    # The SEM divides by shots after adding one count; use shots + 1 for the fit.
    return np.where(shots == 0, np.inf, sem * np.sqrt(shots / (shots + 1)))
