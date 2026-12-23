from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .base import FitResult, assign_init_p, fit_func


# lorentzian function
def lorfunc(x: NDArray[np.float64], *p: float) -> NDArray[np.float64]:
    """p = [y0, slope, yscale, x0, gamma]"""
    y0, slope, yscale, x0, gamma = p
    return y0 + slope * (x - x0) + yscale / (1 + ((x - x0) / gamma) ** 2)


def lorfunc_jacobian(x: NDArray[np.float64], *p: float) -> NDArray[np.float64]:
    """Derivatives of lorfunc, one column per parameter in its order."""
    _, slope, yscale, x0, gamma = p
    u = (x - x0) / gamma
    peak = 1 / (1 + u**2)
    by_center = 2 * yscale * u * peak**2 / gamma - slope
    by_width = 2 * yscale * peak * (1 - peak) / gamma
    return np.column_stack([np.ones_like(x), x - x0, peak, by_center, by_width])


def _guess_lorentzian_params(
    xdata: NDArray[np.float64], ydata: NDArray[np.float64]
) -> tuple[float, float, float, float, float]:
    y0 = float(np.median(ydata))
    slope = float((ydata[-1] - ydata[0]) / (xdata[-1] - xdata[0]))
    max_prominence = float(np.max(ydata) - y0)
    min_prominence = float(y0 - np.min(ydata))
    # Use the median baseline so an edge peak/dip does not poison the endpoint
    # average and invert the initial peak-vs-dip decision.
    if max_prominence >= min_prominence:
        yscale = max_prominence
        x0 = float(xdata[np.argmax(ydata)])
    else:
        yscale = -min_prominence
        x0 = float(xdata[np.argmin(ydata)])
    past_half = (ydata - y0) * np.sign(yscale) > 0.5 * np.abs(yscale)
    # The sampled share of the scan past half height is the full width; at least
    # one sample, so a peak lost between samples still starts with a width.
    width = np.ptp(xdata) * max(np.count_nonzero(past_half), 1) / len(xdata)
    return y0, slope, yscale, x0, float(width / 2)


def fitlor(
    xdata: NDArray[np.float64],
    ydata: NDArray[np.float64],
    fitparams: Sequence[float | None] | None = None,
    fixedparams: Sequence[float | None] | None = None,
) -> FitResult:
    if fitparams is None:
        fitparams = [None] * 5
    fitparams = list(fitparams)

    # guess initial parameters
    if any([p is None for p in fitparams]):
        assign_init_p(fitparams, _guess_lorentzian_params(xdata, ydata))
    # tolerated(cast): reportArgumentType: Lorentzian guesses fill five unset slots and preserve supplied values; in-place filling cannot narrow the list type.
    fitparams = cast(list[float], fitparams)

    # bounds
    yscale = fitparams[2]
    max_slope = (np.max(ydata) - np.min(ydata)) / (xdata.max() - xdata.min())
    bounds = (
        [np.min(ydata), -max_slope, -2 * np.abs(yscale), xdata.min(), 0],
        [np.max(ydata), max_slope, 2 * np.abs(yscale), xdata.max(), np.inf],
    )

    return fit_func(
        xdata, ydata, lorfunc, fitparams, bounds, fixedparams, jac=lorfunc_jacobian
    )


# asymmtric lorentzian function
def asym_lorfunc(x: NDArray[np.float64], *p: float) -> NDArray[np.float64]:
    """p = [y0, slope, yscale, x0, gamma, alpha]"""
    y0, slope, yscale, x0, gamma, alpha = p
    return (
        y0
        + slope * (x - x0)
        + yscale / (1 + ((x - x0) / (gamma * (1 + alpha * (x - x0)))) ** 2)
    )


def fit_asym_lor(
    xdata: NDArray[np.float64],
    ydata: NDArray[np.float64],
    fitparams: Sequence[float | None] | None = None,
    fixedparams: Sequence[float | None] | None = None,
) -> FitResult:
    if fitparams is None:
        fitparams = [None] * 6
    fitparams = list(fitparams)

    # guess initial parameters
    if any([p is None for p in fitparams]):
        y0, slope, yscale, x0, gamma = _guess_lorentzian_params(xdata, ydata)
        alpha = 0

        assign_init_p(fitparams, [y0, slope, yscale, x0, gamma, alpha])
    # tolerated(cast): reportArgumentType: Lorentzian/zero-asymmetry guesses fill unset slots and preserve supplied values; mutation cannot narrow the list type.
    fitparams = cast(list[float], fitparams)

    # bounds
    yscale = fitparams[2]
    bounds = (
        [-np.inf, -np.inf, -2 * np.abs(yscale), -np.inf, 0, -np.inf],
        [np.inf, np.inf, 2 * np.abs(yscale), np.inf, np.inf, np.inf],
    )

    return fit_func(
        xdata, ydata, asym_lorfunc, fitparams, bounds, fixedparams=fixedparams
    )
