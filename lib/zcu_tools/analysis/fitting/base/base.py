from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import wraps
from typing import TypeVar

import numpy as np
import scipy as sp
from numpy.typing import NDArray

from zcu_tools.analysis.failure import AnalysisFailed

Y_DataType = TypeVar("Y_DataType", bound=np.generic)

type FitParameters = list[float] | NDArray[np.float64]
type FitResult = tuple[FitParameters, NDArray[np.float64]]


def with_fixed_params(
    fitfunc: Callable[..., NDArray[Y_DataType]],
    init_p: Sequence[float | None],
    bounds: tuple[Sequence[float], Sequence[float]] | None,
    fixedparams: Sequence[float | None],
) -> tuple[
    Callable[..., NDArray[Y_DataType]],
    Sequence[float | None],
    tuple[Sequence[float], Sequence[float]] | None,
]:
    fixedparams_array = np.asarray(fixedparams, dtype=np.float64)  # convert None to nan
    non_fixed_idxs = np.isnan(fixedparams_array)

    @wraps(fitfunc)
    def wrapped_func(xs: NDArray[np.generic], *args: float) -> NDArray[Y_DataType]:
        if len(args) != np.sum(non_fixed_idxs):
            raise ValueError(
                f"Expected {np.sum(non_fixed_idxs)} arguments, got {len(args)}."
            )
        # assign the arguments to the parameters
        params = fixedparams_array.copy()
        params[non_fixed_idxs] = args

        return fitfunc(xs, *params)

    init_p_array = np.array(init_p)[non_fixed_idxs]
    init_p = list(init_p_array)

    if bounds is not None:
        bounds_array = np.array(bounds)[:, non_fixed_idxs]
        bounds = (list(bounds_array[0]), list(bounds_array[1]))
    else:
        bounds = None

    return wrapped_func, init_p, bounds


def add_fixed_params_back(
    pOpt: FitParameters, pCov: NDArray[np.float64], fixedparams: Sequence[float | None]
) -> tuple[list[float], NDArray[np.float64]]:
    _fixedparams = np.asarray(fixedparams, dtype=float)
    non_fixed_idxs = np.isnan(_fixedparams)

    pOpt_full = _fixedparams.copy()
    pOpt_full[non_fixed_idxs] = pOpt

    pCov_full = np.zeros((_fixedparams.size, _fixedparams.size))
    idx = np.where(non_fixed_idxs)[0]
    for i, row in enumerate(idx):
        for j, col in enumerate(idx):
            pCov_full[row, col] = pCov[i, j]

    return list(pOpt_full), pCov_full


def _over_free_params(
    jac: Callable[..., NDArray[np.float64]],
    fixedparams: Sequence[float | None] | None,
) -> Callable[..., NDArray[np.float64]]:
    """Turn a full-parameter Jacobian into one over the free parameters."""
    if fixedparams is None:
        return jac
    fixed = np.asarray(fixedparams, dtype=np.float64)  # convert None to nan
    free = np.isnan(fixed)

    def free_jacobian(xs: NDArray[np.generic], *args: float) -> NDArray[np.float64]:
        params = fixed.copy()
        params[free] = args
        return jac(xs, *params)[:, free]

    return free_jacobian


def fit_func(
    xdata: NDArray[np.generic],
    ydata: NDArray[Y_DataType],
    fitfunc: Callable[..., NDArray[Y_DataType]],
    init_p: Sequence[float | None] | None = None,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    fixedparams: Sequence[float | None] | None = None,
    **kwargs,
) -> FitResult:
    """Fit observations with SciPy, restoring explicitly fixed parameters.

    init_p gives one initial value per model parameter; fixedparams marks fixed
    values with numbers and free values with None. kwargs goes to curve_fit,
    including its evaluation budget. A callable jac(xdata, *params) in kwargs
    takes every model parameter, fixed ones included, and returns one derivative
    column per parameter; without it SciPy uses finite differences.
    Return parameters and covariance, never a fallback seed. Known insufficient
    observations and optimizer nonconvergence raise AnalysisFailed. Model and
    callable Jacobian errors, as well as invalid configuration errors, keep their
    original exception and identity.
    """
    has_fixedparams = fixedparams is not None and any(
        p is not None for p in fixedparams
    )
    if has_fixedparams:
        assert fixedparams is not None
        if init_p is None:
            raise ValueError(
                "Initial parameters must be provided when fixed parameters are specified."
            )

        fitfunc, init_p, bounds = with_fixed_params(
            fitfunc, init_p, bounds, fixedparams
        )

    if ydata.size == 0 or (init_p is not None and ydata.size < len(init_p)):
        raise AnalysisFailed("Insufficient observations for the free fit parameters")

    callback_error: Exception | None = None

    def model(xs: NDArray[np.generic], *params: float) -> NDArray[Y_DataType]:
        nonlocal callback_error
        try:
            return fitfunc(xs, *params)
        except Exception as error:
            # SciPy also uses RuntimeError for nonconvergence; preserve model bugs.
            callback_error = error
            raise

    # SciPy infers parameter count from the original callable when no p0 is given.
    # In that case signature preservation keeps its public initialization contract.
    model = wraps(fitfunc)(model)
    if callable(kwargs.get("jac")):
        jac = _over_free_params(kwargs["jac"], fixedparams)

        def jacobian(xs: NDArray[np.generic], *params: float) -> NDArray[np.float64]:
            nonlocal callback_error
            try:
                return jac(xs, *params)
            except RuntimeError as error:
                # A user Jacobian failure is not optimizer nonconvergence either.
                callback_error = error
                raise

        kwargs["jac"] = jacobian
    try:
        pOpt, pCov = sp.optimize.curve_fit(
            model,
            xdata,
            ydata,
            p0=init_p,
            bounds=(-np.inf, np.inf) if bounds is None else bounds,
            **kwargs,
        )
    except RuntimeError as exc:
        if callback_error is not None:
            raise callback_error from None
        raise AnalysisFailed(str(exc)) from exc

    if has_fixedparams:
        assert fixedparams is not None
        pOpt, pCov = add_fixed_params_back(pOpt, pCov, fixedparams)

    return pOpt, pCov


def assign_init_p(
    fitparams: list[float | None], init_p: Sequence[float]
) -> list[float | None]:
    for i, p in enumerate(init_p):
        if fitparams[i] is None:
            fitparams[i] = p
    return fitparams


def fit_line(
    xdata: NDArray[np.float64], ydata: NDArray[np.float64]
) -> tuple[float, float]:
    """params: [a, b] -> y = a * x + b"""
    a, b, *_ = sp.stats.linregress(xdata, ydata)

    return a, b
