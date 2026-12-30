"""Shared log-parameter least-squares solve, on a model with a known answer."""

from collections.abc import Mapping
from typing import Any, Unpack

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from zcu_tools.notebook.analysis.fit_tools import (
    FitOptions,
    FluxResidualWeighting,
    NoiseFit,
    fit_noise,
)

X = np.linspace(1.0, 5.0, 9)
FLUX = np.array([0.1] * 6 + [0.3, 0.5, 0.7])  # crowded in the first of four bins
SCATTER = np.array([0.1, -0.1, 0.05, 0.0, -0.05, 0.1, -0.1, 0.0, 0.05])


def fit_line(
    init: Mapping[str, float],
    *,
    slope: float = 3.0,
    **options: Unpack[FitOptions],
) -> NoiseFit:
    """Fit y = slope * x + offset with unit errors; "unused" never enters the model."""
    observed = slope * X + SCATTER

    def model(values: Mapping[str, float]) -> NDArray[np.float64]:
        return values["slope"] * X + values.get("offset", 0.0)

    return fit_noise(
        model,
        lambda y: y - observed,
        pd.DataFrame({"flux": FLUX, "y": observed}),
        init,
        **options,
    )


def test_single_parameter_matches_the_closed_form_estimate() -> None:
    fit = fit_line({"slope": 1.0})
    y = 3.0 * X + SCATTER
    slope = np.sum(X * y) / np.sum(X**2)
    chi2 = np.sum((slope * X - y) ** 2) / (X.size - 1)
    assert fit.values["slope"] == pytest.approx(slope, rel=1e-6)
    assert fit.reduced_chi2 == pytest.approx(chi2, rel=1e-6)
    assert fit.stderr["slope"] == pytest.approx(np.sqrt(chi2 / np.sum(X**2)), rel=1e-4)
    assert fit.success and fit.at_bounds == ()
    np.testing.assert_allclose(fit.table["model"], slope * X, rtol=1e-6)
    np.testing.assert_allclose(fit.table["residual"], fit.table["model"] - y)


def test_crowded_fluxes_share_the_weight_of_one_bin() -> None:
    weighting = FluxResidualWeighting(mode="equal_flux_bin", bin_count=4)
    fit = fit_line({"slope": 1.0}, weighting=weighting)
    y = 3.0 * X + SCATTER
    weight = np.where(FLUX == 0.1, 1 / 6, 1.0)
    slope = np.sum(weight * X * y) / np.sum(weight * X**2)
    assert fit.values["slope"] == pytest.approx(slope, rel=1e-6)
    residual = np.sqrt(weight) * (slope * X - y)
    np.testing.assert_allclose(fit.table["residual"], residual, atol=1e-6)
    assert fit.reduced_chi2 == pytest.approx(np.sum(residual**2) / (4 - 1), rel=1e-6)


def test_fixed_parameters_keep_their_value_and_have_no_uncertainty() -> None:
    fit = fit_line({"slope": 1.0, "offset": 0.5}, fixed=("offset",))
    assert fit.values["offset"] == 0.5
    assert fit.stderr["offset"] == 0.0
    assert fit.correlation is not None
    assert fit.correlation.parameter_names == ("slope",)


def test_fixing_everything_only_evaluates_the_model() -> None:
    fit = fit_line({"slope": 2.0}, fixed=("slope",))
    assert fit.values == {"slope": 2.0} and fit.stderr == {"slope": 0.0}
    assert fit.correlation is None
    residual = 2.0 * X - (3.0 * X + SCATTER)
    assert fit.reduced_chi2 == pytest.approx(np.sum(residual**2) / X.size)


def test_unconstrained_parameter_has_no_standard_error() -> None:
    fit = fit_line({"slope": 1.0, "unused": 1.0})
    assert fit.stderr["unused"] is None
    slope_error = fit.stderr["slope"]
    assert slope_error is not None and slope_error > 0


@pytest.mark.parametrize(
    ("init", "bounds", "expected"),
    [
        pytest.param({"slope": 1.0}, {"slope": (0.5, 2.0)}, 2.0, id="given"),
        pytest.param({"slope": 0.01}, None, 1.0, id="default is 100 times init"),
    ],
)
def test_parameter_stopped_by_its_range_is_named(
    init: dict[str, float],
    bounds: dict[str, tuple[float, float]] | None,
    expected: float,
) -> None:
    fit = fit_line(init, bounds=bounds)
    assert fit.at_bounds == ("slope",)
    assert fit.values["slope"] == pytest.approx(expected)


def test_temperature_range_defaults_to_10_to_300_mk() -> None:
    with pytest.raises(ValueError, match=r"Temp = 0.4 .*0.01..0.3"):
        fit_line({"slope": 1.0, "Temp": 0.4})


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fixed": ("offset",)}, "offset.*not in init"),
        ({"bounds": {"offset": (0.1, 1.0)}}, "offset.*not in init"),
        ({"bounds": {"slope": (2.0, 3.0)}}, "slope = 1 must be .* within 2..3"),
        ({"bounds": {"slope": (0.0, 3.0)}}, "slope = 1 must be positive"),
    ],
)
def test_unusable_settings_are_rejected(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fit_line({"slope": 1.0}, **options)


def test_misspelled_option_is_rejected() -> None:
    misspelled: dict[str, Any] = {"bound": {"slope": (0.5, 2.0)}}
    with pytest.raises(TypeError, match="unknown fit options"):
        fit_line({"slope": 1.0}, **misspelled)


@pytest.mark.parametrize("fixed", [(), ("slope",)])
def test_a_model_without_finite_values_is_refused(fixed: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="not finite at .*slope"):
        fit_noise(
            lambda values: np.full(X.size, np.nan),
            lambda y: y,
            pd.DataFrame({"flux": FLUX}),
            {"slope": 1.0},
            fixed=fixed,
        )
