"""Relabel one herald group's terminal counts for phase projections."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray


def align_terminal_counts(
    counts: NDArray[np.float64],
    target: Literal["qubit1", "qubit2"],
    herald: tuple[Literal["g", "e"], Literal["g", "e"]],
) -> NDArray[np.float64]:
    """Align selected (..., 3, 3) terminal counts without normalizing them.

    Terminal axes and herald labels are in Qubit1/Qubit2 order, with terminal
    g/e/other. For target herald e, exchange terminal target g/e (negate its
    projection with the same denominator).

    Return the same shape and dtype, possibly sharing memory. Preserve NaNs
    in their relabeled positions and never write to counts.
    """
    target_index = 0 if target == "qubit1" else 1
    if herald[target_index] == "e":
        counts = np.take(counts, [1, 0, 2], axis=target_index - 2)
    return counts
