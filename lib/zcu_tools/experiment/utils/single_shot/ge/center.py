from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .base import GEFit, GEFitOptions, PreparedIQ, fit_ge


def get_rotate_angle(
    Ig: NDArray[np.float64],
    Qg: NDArray[np.float64],
    Ie: NDArray[np.float64],
    Qe: NDArray[np.float64],
) -> dict[str, Any]:
    xg, yg = np.median(Ig), np.median(Qg)
    xe, ye = np.median(Ie), np.median(Qe)
    theta = -np.arctan2((ye - yg), (xe - xg))
    return {"theta": theta}


def fit_ge_by_center(
    signals: PreparedIQ,
    *,
    options: GEFitOptions | None = None,
) -> GEFit:
    """Fit the g and e preparations projected on the line through the preparations' median IQ.

    options controls the shared histogram model. Numerical failures raise
    GENumericalError with their cause.
    """
    return fit_ge(signals, get_rotate_angle, options=options)
