"""Analytic model derivatives: agreement with the models and use with fixed parameters."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fitting.base.base import fit_func
from zcu_tools.analysis.fitting.base.cos import (
    cosfunc,
    cosfunc_jacobian,
    decaycos,
    decaycos_jacobian,
)
from zcu_tools.analysis.fitting.base.exp import (
    dual_expfunc,
    dual_expfunc_jacobian,
    expfunc,
    expfunc_jacobian,
)
from zcu_tools.analysis.fitting.base.gauss import gauss_func, gauss_func_jacobian
from zcu_tools.analysis.fitting.base.lor import lorfunc, lorfunc_jacobian
from zcu_tools.analysis.fitting.base.sinc import sincfunc, sincfunc_jacobian
from zcu_tools.analysis.fitting.gaussian_fringe import (
    gaussian_fringe,
    gaussian_fringe_jacobian,
)
from zcu_tools.analysis.fitting.resonance.base import phase_func, phase_func_jacobian

type Curve = Callable[..., NDArray[np.float64]]


@pytest.mark.parametrize(
    ("model", "jacobian", "params"),
    [
        (cosfunc, cosfunc_jacobian, (0.1, 0.7, 0.21, 40.0)),
        (decaycos, decaycos_jacobian, (0.1, 0.7, 0.21, 40.0, 9.0)),
        (gaussian_fringe, gaussian_fringe_jacobian, (0.1, 0.7, 0.21, 40.0, 9.0)),
        (expfunc, expfunc_jacobian, (0.2, 0.7, 12.0)),
        (dual_expfunc, dual_expfunc_jacobian, (0.2, 0.5, 12.0, 0.3, 2.0)),
        # One centre lies between samples and one on a sample.
        (lorfunc, lorfunc_jacobian, (0.1, 0.02, 0.8, 11.2, 2.0)),
        (lorfunc, lorfunc_jacobian, (0.1, 0.02, -0.8, 11.0, 2.0)),
        (gauss_func, gauss_func_jacobian, (0.1, 0.8, 11.0, 3.0)),
        (sincfunc, sincfunc_jacobian, (0.1, 0.02, 0.8, 10.2, 2.0)),
        (sincfunc, sincfunc_jacobian, (0.1, 0.02, 0.8, 10.0, 2.0)),
        (phase_func, phase_func_jacobian, (11.0, 6.0, 0.3)),
    ],
)
def test_jacobian_matches_central_differences(
    model: Curve, jacobian: Curve, params: tuple[float, ...]
) -> None:
    x = np.linspace(0.0, 20.0, 41)
    exact = jacobian(x, *params)

    assert exact.shape == (x.size, len(params))
    for index, value in enumerate(params):
        step = 1e-5 * max(abs(value), 0.01)
        upper, lower = list(params), list(params)
        upper[index] += step
        lower[index] -= step
        numeric = (model(x, *upper) - model(x, *lower)) / (2 * step)
        scale = np.max(np.abs(exact[:, index]))
        np.testing.assert_allclose(exact[:, index], numeric, rtol=0, atol=1e-6 * scale)


@pytest.mark.parametrize("offset", [0.0, 1e-13, 1e-9, 1e-5])
def test_sinc_jacobian_is_accurate_close_to_the_centre(offset: float) -> None:
    centre, width = 10.0, 2.0
    jacobian = sincfunc_jacobian(
        np.array([centre + offset]), 0.0, 0.0, 1.0, centre, width
    )

    # d/dx0 sinc((x - x0) / width) = pi**2 * (x - x0) / (3 * width**2) near the centre.
    actual_offset = (centre + offset) - centre
    expected = np.pi**2 * actual_offset / (3 * width**2)
    np.testing.assert_allclose(jacobian[0, 3], expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("fixed", [(1,), (0, 3), (1, 2, 4)])
def test_fit_with_fixed_parameters_accepts_the_full_jacobian(
    fixed: tuple[int, ...],
) -> None:
    x = np.linspace(-10.0, 10.0, 81)
    truth = (0.1, 0.02, 0.8, 1.3, 2.0)
    observed = lorfunc(x, *truth) + 0.01 * np.random.default_rng(5).normal(size=x.size)
    initial = [0.0, 0.0, 1.0, 0.5, 1.5]
    fixedparams = [truth[i] if i in fixed else None for i in range(5)]

    params, covariance = fit_func(
        x, observed, lorfunc, initial, fixedparams=fixedparams, jac=lorfunc_jacobian
    )
    numeric_params, numeric_covariance = fit_func(
        x, observed, lorfunc, initial, fixedparams=fixedparams
    )

    np.testing.assert_allclose([params[i] for i in fixed], [truth[i] for i in fixed])
    np.testing.assert_allclose(params, numeric_params, atol=1e-5)
    np.testing.assert_allclose(covariance, numeric_covariance, atol=1e-8)
