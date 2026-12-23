from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .base import FitResult, assign_init_p, fit_func


# sinc函數模型
def sincfunc(x: NDArray[np.float64], *p: float) -> NDArray[np.float64]:
    y0, slope, yscale, x0, gamma = p
    return y0 + slope * (x - x0) + yscale * np.sinc((x - x0) / gamma)


def sincfunc_jacobian(x: NDArray[np.float64], *p: float) -> NDArray[np.float64]:
    """Derivatives of sincfunc for p = [y0, slope, yscale, x0, gamma], one column each."""
    _, slope, yscale, x0, gamma = p
    t = (x - x0) / gamma
    sinc = np.sinc(t)
    # Both terms of (cos(pi t) - sinc(t)) / t tend to 1 at the centre, so rounding
    # swamps their difference there. Use the leading series term instead.
    near = np.abs(t) < 1e-4
    by_t = np.where(near, -(np.pi**2) * t / 3, 0.0)
    np.divide(np.cos(np.pi * t) - sinc, t, out=by_t, where=~near)
    by_center = -slope - yscale * by_t / gamma
    by_width = -yscale * by_t * t / gamma
    return np.column_stack([np.ones_like(x), x - x0, sinc, by_center, by_width])


# 擬合sinc函數
def fitsinc(
    xdata: NDArray[np.float64],
    ydata: NDArray[np.float64],
    fitparams: Sequence[float | None] | None = None,
) -> FitResult:
    if fitparams is None:
        fitparams = [None] * 5
    fitparams = list(fitparams)

    # 初始參數猜測
    if any(p is None for p in fitparams):
        y0 = (ydata[0] + ydata[-1]) / 2
        slope = (ydata[-1] - ydata[0]) / (xdata[-1] - xdata[0])
        curve_up = np.max(ydata) + np.min(ydata) < 2 * y0
        if curve_up:
            yscale = np.min(ydata) - y0
            x0 = xdata[np.argmin(ydata)]
        else:
            yscale = np.max(ydata) - y0
            x0 = xdata[np.argmax(ydata)]
        gamma = (xdata[-1] - xdata[0]) / 10

        assign_init_p(fitparams, [y0, slope, yscale, x0, gamma])
    # tolerated(cast): reportArgumentType: Baseline/slope/peak/width guesses fill unset slots and preserve supplied values; mutation cannot narrow the list type.
    fitparams = cast(list[float], fitparams)

    # 參數邊界
    yscale = fitparams[2]
    bounds = (
        [np.min(ydata), -np.inf, -2 * np.abs(yscale), -np.inf, 0],
        [np.max(ydata), np.inf, 2 * np.abs(yscale), np.inf, np.inf],
    )

    return fit_func(xdata, ydata, sincfunc, fitparams, bounds, jac=sincfunc_jacobian)
