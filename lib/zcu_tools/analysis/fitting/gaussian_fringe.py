"""Zero-centered Gaussian-envelope cosine fitting on numeric delay traces."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .base import fit_func, fitdecaycos
from .base.cos import cosfunc_jacobian
from .quality import compute_fit_quality, decay_time_bounds
from .results import GaussDecayFringeFit


def gaussian_fringe(xs: NDArray[np.float64], *parameters: float) -> NDArray[np.float64]:
    """parameters = [offset, amplitude, frequency (1/x), phase (deg), lifetime]"""
    offset, amplitude, frequency, phase, lifetime = parameters
    return offset + amplitude * np.exp(-((xs / lifetime) ** 2)) * np.cos(
        2 * np.pi * (frequency * xs + phase / 360)
    )


def gaussian_fringe_jacobian(
    xs: NDArray[np.float64], *parameters: float
) -> NDArray[np.float64]:
    """Derivatives of gaussian_fringe, one column per parameter in its order."""
    _, amplitude, _, _, lifetime = parameters
    envelope = np.exp(-((xs / lifetime) ** 2))
    undamped = cosfunc_jacobian(xs, *parameters[:4])
    damped = undamped[:, 1:] * envelope[:, None]
    by_lifetime = amplitude * damped[:, 0] * 2 * xs**2 / lifetime**3
    return np.column_stack([undamped[:, 0], damped, by_lifetime])


def fit_gauss_decay_fringe(
    xs: NDArray[np.float64],
    real_signals: NDArray[np.float64],
    fit_params: Sequence[float | None] | None = None,
    fixedparams: Sequence[float | None] | None = None,
) -> GaussDecayFringeFit:
    """Fit baseline + A*exp(-(x/T)**2)*cos(2*pi*(f*x + phase/360)).

    Return a named GaussDecayFringeFit; six-value unpacking follows the existing
    transitional convention. Quality uses actual observations/curve, explicit
    fixed flags and the same decay_time_bounds as the optimizer.

    xs contains acquired nonnegative delays; real_signals is matching float64
    data. The envelope center is fixed at zero, and T is the 1/e time in x
    units, not sigma. Return T/stderr, frequency/stderr in inverse-x units,
    curve at the original xs and (parameters, covariance). Parameter order is
    offset, amplitude, frequency, phase in degrees, T. Optional fit_params
    overrides exponential-fringe seed values; non-None fixedparams fixes values.
    Free T uses decay_time_bounds(xs); fixed T is unchanged. Phase is unbounded
    during optimization and returned modulo 360. Automatic initialization uses
    the existing exponential-fringe fitter and expects regular delay spacing.
    Invalid grids or parameter lengths raise ValueError. Numeric fitting
    failures raise AnalysisFailed; no caller-specific acceptance occurs.
    """
    if fit_params is not None and len(fit_params) != 5:
        raise ValueError("fit_params must contain five fringe parameters")
    if fixedparams is not None and len(fixedparams) != 5:
        raise ValueError("fixedparams must contain five fringe parameters")
    lower, upper = decay_time_bounds(xs)
    seed, _ = fitdecaycos(xs, real_signals, decay_bounds=(lower, upper))
    initial = list(map(float, seed))
    if fit_params is not None:
        initial = [
            value if value is not None else guess
            for value, guess in zip(fit_params, initial, strict=True)
        ]
    initial[4] = min(max(initial[4], lower), upper)
    parameters, covariance = fit_func(
        xs,
        real_signals,
        gaussian_fringe,
        initial,
        (
            [-np.inf, -np.inf, 0.0, -np.inf, lower],
            [np.inf, np.inf, np.inf, np.inf, upper],
        ),
        fixedparams,
        jac=gaussian_fringe_jacobian,
    )
    parameters[3] %= 360
    curve = gaussian_fringe(xs, *parameters)
    names = ("y0", "yscale", "freq", "phase", "decay_time")
    quality = compute_fit_quality(
        real_signals,
        curve,
        dict(zip(names, parameters, strict=True)),
        covariance,
        decay_bounds=(lower, upper),
        fixed_parameters=(
            tuple(
                name
                for name, value in zip(names, fixedparams, strict=True)
                if value is not None
            )
            if fixedparams is not None
            else ()
        ),
    )
    return GaussDecayFringeFit(
        (
            float(parameters[4]),
            float(np.sqrt(covariance[4, 4])),
            float(parameters[2]),
            float(np.sqrt(covariance[2, 2])),
            curve,
            (parameters, covariance),
        ),
        quality=quality,
    )
