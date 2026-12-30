from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def quadratic_fit(
    xs: NDArray[np.float64], ys: NDArray[np.float64]
) -> tuple[float, float, float, float, float, float]:
    """
    Fit a quadratic function to the data.

    Use equation:
        ax^2 + bx + cy^2 + dy + exy + f = 0

    Args:
        xs: x coordinates of the data
        ys: y coordinates of the data

    Returns:
        a, b, c, d, e, f: coefficients of the quadratic function
    """
    mask = np.isfinite(xs) & np.isfinite(ys)
    if not mask.any():
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    xs = xs[mask]
    ys = ys[mask]

    A = np.column_stack([xs**2, xs, ys**2, ys, xs * ys, np.ones_like(xs)])
    _, _, Vh = np.linalg.svd(A)
    V = Vh[-1, :]
    a, b, c, d, e, f = V / np.linalg.norm(V)
    return a, b, c, d, e, f


def quadratic_fit_wo_a(
    xs: NDArray[np.float64], ys: NDArray[np.float64]
) -> tuple[float, float, float, float, float]:
    """
    Fit a modified quadratic function to the data.

    Use equation:
        bx + cy^2 + dy + exy + f = 0

    Args:
        xs: x coordinates of the data
        ys: y coordinates of the data

    Returns:
        b, c, d, e, f: coefficients of the quadratic function
    """
    mask = np.isfinite(xs) & np.isfinite(ys)
    if not mask.any():
        return np.nan, np.nan, np.nan, np.nan, np.nan

    xs = xs[mask]
    ys = ys[mask]

    A = np.column_stack([xs, ys**2, ys, xs * ys, np.ones_like(xs)])
    _, _, Vh = np.linalg.svd(A)
    V = Vh[-1, :]
    b, c, d, e, f = V / np.linalg.norm(V)
    return b, c, d, e, f


def encode_params(
    a: float, b: float, c: float, d: float, e: float, f: float
) -> tuple[float, float, float, float, float]:
    """
    Encode the parameters of the quadratic function into some anti-crossing properties

    Args:
        a, b, c, d, e, f: coefficients of the quadratic function

    Returns:
        cx: center x
        cy: center y
        width: width of the anticrossing
        m1: slope of the first asymptote
        m2: slope of the second asymptote
    """
    # 求中心點 (vertex of the conic)
    discrim = e**2 - 4 * a * c

    if discrim == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    cx = (2 * b * c - e * d) / discrim
    cy = (2 * a * d - e * b) / discrim

    # Solve c m^2 + e m + a = 0
    if c == 0:
        m1 = -a / e if e != 0 else np.nan
        m2 = m1
    else:
        m1 = (-e + np.sqrt(discrim)) / (2 * c)
        m2 = (-e - np.sqrt(discrim)) / (2 * c)

    A = c
    B = d + e * cx
    C = a * cx**2 + b * cx + f
    D = B**2 - 4 * A * C

    if D < 0:
        return cx, cy, np.nan, np.nan, np.nan

    width = 0.5 * np.sqrt(D) / np.abs(A)

    return cx, cy, width, m1, m2
