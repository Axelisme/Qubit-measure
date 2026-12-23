from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from zcu_tools.utils.process import find_rotate_angle

from .base import GEFit, GEFitOptions, PreparedIQ, fit_ge


def get_rotate_angle(
    Ig: NDArray[np.float64],
    Qg: NDArray[np.float64],
    Ie: NDArray[np.float64],
    Qe: NDArray[np.float64],
) -> dict[str, float]:
    signals = np.concatenate([Ig + 1j * Qg, Ie + 1j * Qe])
    angle = find_rotate_angle(signals)
    return {"theta": -angle}


def fit_ge_by_pca(
    signals: PreparedIQ,
    *,
    options: GEFitOptions | None = None,
) -> GEFit:
    """Fit the g and e preparations projected on the principal axis of all shots.

    options controls the shared histogram model. Numerical failures raise
    GENumericalError with their cause.
    """
    return fit_ge(signals, get_rotate_angle, options=options)
