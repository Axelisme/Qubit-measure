from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from .base import encode_params, quadratic_fit, quadratic_fit_wo_a


# tolerated: fit_hyperbolic/fit_anticross unpack conic coefficients in public scalar order.
def get_predict_ys(  # noqa: PLR0913
    xs: NDArray[np.float64], a: float, b: float, c: float, d: float, e: float, f: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # 對每個 xs 求兩個 y，分別對應 ys1, ys2, 其中 ys1 > ys2

    # c y^2 + (d + e x) y + (a x^2 + b x + f) = 0
    A = c
    B = d + e * xs
    C = a * xs**2 + b * xs + f
    discrim = B**2 - 4 * A * C
    discrim[discrim < 0] = np.nan

    ys1 = (-B + np.sqrt(discrim)) / (2 * A)
    ys2 = (-B - np.sqrt(discrim)) / (2 * A)

    if A < 0:
        ys1, ys2 = ys2, ys1

    return ys1, ys2


def fit_hyperbolic(
    xs: NDArray[np.float64],
    ys1: NDArray[np.float64],
    ys2: NDArray[np.float64],
    *,
    horizontal_line: bool = False,
) -> tuple[float, float, float, float, float, float]:
    if np.sum(ys1 > ys2) < len(ys1) / 2:
        ys1, ys2 = ys2, ys1

    # ---------------------------------------------------------------------
    # 1. Build initial guess from a simple quadratic fit
    # ---------------------------------------------------------------------
    if horizontal_line:
        a = 0.0
        b, c, d, e, f = quadratic_fit_wo_a(
            np.concatenate((xs, xs)),  # x-values for both branches
            np.concatenate((ys1, ys2)),  # corresponding y-values
        )
    else:
        a, b, c, d, e, f = quadratic_fit(
            np.concatenate((xs, xs)),  # x-values for both branches
            np.concatenate((ys1, ys2)),  # corresponding y-values
        )

    if np.any(np.isnan([a, b, c, d, e, f])):
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    # ---------------------------------------------------------------------
    # 2. Define residuals for least-squares optimisation
    # ---------------------------------------------------------------------
    def _residual(params: NDArray[np.float64]) -> NDArray[np.float64]:
        if horizontal_line:
            a = 0.0
            b, c, d, e, f = params
        else:
            a, b, c, d, e, f = params

        # Predicted branches for all xs.
        y1_pred, y2_pred = get_predict_ys(xs, a, b, c, d, e, f)

        # Residuals for upper and lower branches.  Ignore NaN predictions or
        # measurements so that they do not contaminate the optimisation.
        res_upper = y1_pred - ys1
        res_lower = y2_pred - ys2

        res_upper[np.isnan(res_upper)] = np.inf
        res_lower[np.isnan(res_lower)] = np.inf

        return np.concatenate([res_upper, res_lower])

    # ---------------------------------------------------------------------
    # 3. Run optimisation.  Bounds are left unconstrained because the initial
    #    guess is usually close to the optimum; users can post-process if
    #    required.
    # ---------------------------------------------------------------------
    if horizontal_line:
        init_params = np.array([b, c, d, e, f])
    else:
        init_params = np.array([a, b, c, d, e, f])

    lsq_result = least_squares(_residual, init_params, method="lm")

    if not lsq_result.success:
        return a, b, c, d, e, f

    fit_params = np.array([0.0, *lsq_result.x]) if horizontal_line else lsq_result.x

    return tuple(fit_params / np.linalg.norm(fit_params))


def fit_anticross(
    xs: NDArray[np.float64],
    freqs1: NDArray[np.float64],
    freqs2: NDArray[np.float64],
    *,
    horizontal_line: bool = False,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[float, float, float, float, float, float],
]:
    """
    Fit a anticrossing pattern to the data.

    Args:
        xs: x coordinates of the data
        freqs1: freqs of the first line
        freqs2: freqs of the second line


    Returns:
        center_x, center_y, g, m1, m2, fit_freqs1, fit_freqs2, params:
    """

    # ax^2 + bx + cy^2 + dy + exy + f = 0
    params = fit_hyperbolic(xs, freqs1, freqs2, horizontal_line=horizontal_line)

    fit_freqs1, fit_freqs2 = get_predict_ys(xs, *params)

    return *encode_params(*params), fit_freqs1, fit_freqs2, params
