"""Standard errors from additive statistics across acquisition rounds."""

import numpy as np
from numpy.typing import NDArray


def round_sem(
    totals: NDArray[np.float64],
    squares: NDArray[np.float64],
    counts: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the sample SEM of each round estimate from its sum and sum of squares.

    Pass totals and squares in the same shape, with valid round counts
    broadcastable to that shape. A count below two (or NaN for unmeasured
    cells) gives NaN. Incompatible array shapes raise ValueError.
    """
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    centered_squares = np.maximum(squares - totals * means, 0.0)
    variance = np.divide(
        centered_squares,
        counts * (counts - 1),
        out=np.full_like(totals, np.nan),
        where=counts > 1,
    )
    return np.sqrt(variance)
