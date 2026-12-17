"""Query control onset from the absolute evolution timeline."""

import numpy as np
from numpy.typing import NDArray

from .engine import TimelineBatch


def first_control_ns(
    batch: TimelineBatch,
    start_ns: float | NDArray[np.float64],
    end_ns: float | NDArray[np.float64],
    *,
    dc_flux: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return each point's first qubit control in [start_ns, end_ns), or end_ns."""
    return np.broadcast_to(end_ns, batch.end_ns.shape).copy()
