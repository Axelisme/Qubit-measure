from __future__ import annotations

import numpy as np

from .base import GEFit, GEFitOptions, PreparedIQ, fit_ge


def fit_ge_manual(
    signals: PreparedIQ,
    angle: float,
    *,
    options: GEFitOptions | None = None,
) -> GEFit:
    """Fit the g and e preparations projected on the axis rotated by angle.

    angle is in degrees and multiplies IQ by exp(1j * angle).
    options controls the shared histogram model. Numerical failures raise
    GENumericalError with their cause.
    """
    return fit_ge(signals, lambda *_: {"theta": np.pi * angle / 180}, options=options)
