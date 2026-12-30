"""Least-squares solve shared by the T1 and T2 noise fits."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict, Unpack

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import least_squares

from zcu_tools.progress_bar import make_pbar

from .identifiability import FitCorrelation, calculate_fit_correlation
from .loss import least_squares_cost, reduced_chi2_from_cost
from .weights import FluxResidualWeighting, build_flux_residual_weights

type Bounds = Mapping[str, tuple[float, float]]
type RobustLoss = Literal["linear", "soft_l1", "huber", "cauchy", "arctan"]

TEMP_BOUNDS = (10e-3, 300e-3)  # K


class Resonator(TypedDict):
    """Readout resonator, for Purcell loss and photon dephasing. A plain dict will do."""

    bare_rf: float
    """Bare resonator frequency in GHz."""
    g: float
    """Qubit-resonator coupling in GHz."""
    kappa: float
    """Linewidth kappa/(2 pi) in GHz, not the decay rate: 0.001 is 1 MHz."""
    Temp: NotRequired[float]
    """Purcell bath temperature in K; the qubit temperature when left out."""


class FitOptions(TypedDict, total=False):
    """Solver keywords that every noise fit accepts."""

    bounds: Bounds | None
    """Range per parameter, replacing its default: init / 100 to init * 100, or
    10 to 300 mK for Temp."""
    fixed: Iterable[str]
    """Parameters to hold at init; none by default."""
    loss: RobustLoss
    """Loss of scipy.optimize.least_squares; "linear" by default."""
    weighting: FluxResidualWeighting | None
    """How crowded fluxes share weight; every sample counts fully by default."""
    max_nfev: int | None
    """Most model evaluations before giving up; scipy decides by default."""


@dataclass(frozen=True, slots=True)
class NoiseFit:
    """Fitted noise parameters and how well the samples constrain them."""

    values: dict[str, float]
    """Every parameter named in init, fitted or fixed."""
    stderr: dict[str, float | None]
    """Standard errors: 0 when fixed, None when the samples do not constrain it."""
    fixed: tuple[str, ...]
    """Parameters held at init."""
    at_bounds: tuple[str, ...]
    """Parameters that stopped at a bound: widen the bound or fix the parameter."""
    table: pd.DataFrame
    """One row per sample in input order: the measured columns, model and residual."""
    reduced_chi2: float
    """Sum of squared residuals per degree of freedom."""
    correlation: FitCorrelation | None
    """Geometry of the free parameters, or None when there are none."""
    success: bool
    """The optimizer's own verdict; it does not judge the fit."""
    message: str
    """Why the optimizer stopped."""


def _limits(
    start: Mapping[str, float],
    fixed: tuple[str, ...],
    given: Mapping[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """Return the range of every parameter; ValueError if a name or start does not fit."""
    unknown = (set(fixed) | set(given)) - set(start)
    if unknown:
        raise ValueError(
            f"{sorted(unknown)} not in init; init names the parameters to use"
        )
    limits = {
        name: TEMP_BOUNDS if name == "Temp" else (value / 100, value * 100)
        for name, value in start.items()
    } | dict(given)
    for name, (low, high) in limits.items():
        if not 0 < low <= start[name] <= high or low == high:
            raise ValueError(
                f"{name} = {start[name]:g} must be positive and within {low:g}..{high:g}"
            )
    return limits


def fit_noise(
    model: Callable[[Mapping[str, float]], NDArray[np.float64]],
    residual: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    observed: pd.DataFrame,
    init: Mapping[str, float],
    **options: Unpack[FitOptions],
) -> NoiseFit:
    """Minimize residual(model(values)) over the logarithm of every free parameter.

    init names every parameter with a positive start value. residual returns each
    sample's deviation in units of its error; weighting then scales it. observed
    supplies the measured columns of the result table, including flux. options are
    the FitOptions. A parameter missing from init, or a start value outside its
    range, raises ValueError, and so does a model that is not finite at the
    result; an unknown option raises TypeError.
    """
    # Python itself lets a misspelled name through **options.
    misspelled = options.keys() - FitOptions.__annotations__.keys()
    if misspelled:
        raise TypeError(f"unknown fit options {sorted(misspelled)}")
    start = {name: float(value) for name, value in init.items()}
    fixed = tuple(options.get("fixed", ()))
    limits = _limits(start, fixed, options.get("bounds") or {})
    max_nfev = options.get("max_nfev")
    weights = build_flux_residual_weights(
        observed["flux"].to_numpy(np.float64), options.get("weighting")
    )
    observation_count = weights.effective_observation_count

    def weigh(modelled: NDArray[np.float64]) -> NDArray[np.float64]:
        return residual(modelled) * weights.residual_weights

    free = tuple(name for name in start if name not in fixed)

    values = start
    stderr: dict[str, float | None] = dict.fromkeys(start, 0.0)
    correlation, at_bounds = None, ()
    success, message = True, "all parameters fixed"
    if free:

        def values_at(logs: NDArray[np.float64]) -> dict[str, float]:
            return start | dict(zip(free, map(float, np.exp(logs)), strict=True))

        def residual_at(logs: NDArray[np.float64]) -> NDArray[np.float64]:
            bar.update()
            weighted = weigh(model(values_at(logs)))
            # The optimizer rejects non-finite residuals; a huge one makes it step back.
            return np.where(np.isfinite(weighted).all(), weighted, 1e12)

        bar = make_pbar(desc="fit", total=max_nfev, leave=False)
        try:
            optimum = least_squares(
                residual_at,
                np.log([start[name] for name in free]),
                bounds=np.log([limits[name] for name in free]).T,
                loss=options.get("loss", "linear"),
                max_nfev=max_nfev,
            )
        finally:
            bar.close()
        values = values_at(optimum.x)
        success, message = bool(optimum.success), str(optimum.message)
        at_bounds = tuple(
            name
            for name, side in zip(free, optimum.active_mask, strict=True)
            if side != 0
        )
        correlation = calculate_fit_correlation(
            optimum.jac, float(optimum.cost), observation_count, free
        )
        for index, name in enumerate(free):
            log_std = (
                np.inf
                if correlation is None
                else float(np.sqrt(correlation.covariance[index, index]))
            )
            stderr[name] = values[name] * log_std if np.isfinite(log_std) else None

    modelled = model(values)
    residuals = weigh(modelled)
    if not np.isfinite(residuals).all():
        raise ValueError(f"the model or its residual is not finite at {values}")
    return NoiseFit(
        values=values,
        stderr=stderr,
        fixed=fixed,
        at_bounds=at_bounds,
        table=observed.assign(model=modelled, residual=residuals),
        reduced_chi2=reduced_chi2_from_cost(
            least_squares_cost(residuals), observation_count, len(free)
        ),
        correlation=correlation,
        success=success,
        message=message,
    )
