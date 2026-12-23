from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from numpy.typing import NDArray

from .base import (
    GEFit,
    GEFitOptions,
    GEHistogram,
    GENumericalError,
    PreparationHistogram,
    PreparedIQ,
    RatioEstimate,
    fidelity_func,
)
from .center import fit_ge_by_center
from .density import plot_ge_iq_density
from .manual import fit_ge_manual
from .pca import fit_ge_by_pca

NUM_BINS = 201


def singleshot_ge_analysis(
    signals: PreparedIQ,
    angle: float | None = None,
    backend: Literal["center", "pca"] = "pca",
    *,
    options: GEFitOptions | None = None,
) -> GEFit:
    """
    Analyze ground and excited state signals to determine classification parameters.

    Performs analysis on IQ measurement data to determine optimal measurement axis,
    threshold for state discrimination, and calculates the resulting fidelity.

    Parameters
    ----------
    signals : PreparedIQ
        Finite complex shots of the ground, then the excited preparation: a (2, N)
        array, or two 1-D arrays that may hold different numbers of shots. Each
        preparation weighs the same in the fit. They are not necessarily pure
        states. The empirical equal-weight assignment score includes preparation
        mixing and is not latent pure-state readout fidelity.
    angle : float, default=None
        if given, use this angle for rotation, ignore backend
    backend : Literal["center", "pca"], default="pca"
        Method used for determining the rotation angle when angle is absent.
    options : GEFitOptions, optional
        Controls of the paired-histogram fit; omitted uses the defaults.

    Returns
    -------
    GEFit
        Calibration, errors, quality and the fitted histograms. Drawing them is
        up to the caller.

    Raises
    ------
    GENumericalError
        Rotation/classification, histogram fitting, population/center validation
        or fidelity calculation failed with ValueError, RuntimeError,
        ArithmeticError or numpy.linalg.LinAlgError; __cause__ retains it.
    ValueError
        backend is unknown and angle is absent.
    """
    if angle is not None:
        return fit_ge_manual(signals, angle, options=options)
    if backend == "center":
        return fit_ge_by_center(signals, options=options)
    if backend == "pca":
        return fit_ge_by_pca(signals, options=options)

    raise ValueError(f"Unknown backend: {backend}")


__all__ = [
    # base
    "GEFit",
    "GEFitOptions",
    "GEHistogram",
    "GENumericalError",
    "PreparationHistogram",
    "PreparedIQ",
    "RatioEstimate",
    "fidelity_func",
    # center
    "fit_ge_by_center",
    # manual
    "fit_ge_manual",
    # pca
    "fit_ge_by_pca",
    # density
    "plot_ge_iq_density",
    # singleshot
    "singleshot_ge_analysis",
]
