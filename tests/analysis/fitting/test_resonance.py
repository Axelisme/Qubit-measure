from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.optimize as optimize
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from numpy.typing import NDArray
from zcu_tools.analysis.fitting.resonance import (
    HangerModel,
    TransmissionModel,
    calc_phase,
    fit_circle_params,
    get_proper_model,
    normalize_signal,
    phase_func,
)
from zcu_tools.analysis.fitting.resonance.base import run_complex_refinement

from ._resonance_truth import (
    hanger_truth,
    homophasal_like_grid,
    transmission_truth,
)


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
@pytest.mark.parametrize("descending", [False, True])
def test_model_fit_recovers_nonuniform_trace_in_either_direction(
    model: type[HangerModel] | type[TransmissionModel],
    descending: bool,
) -> None:
    freq, Ql = 6000.0, 700.0
    freqs = homophasal_like_grid(freq, Ql, 35.0, 301)
    if descending:
        freqs = freqs[::-1]
    common = dict(
        freq=freq,
        Ql=Ql,
        a0=1.7 * np.exp(0.2j),
        edelay=0.02,
        bg_amp_slope=0.0,
    )
    if model is HangerModel:
        signals = hanger_truth(freqs, Qc_abs=1100.0, phi=0.1, **common)
        params = HangerModel.fit(freqs, signals, edelay=0.02, fit_bg_amp_slope=True)
        fitted = HangerModel.calc_signals(freqs, **params)
    else:
        signals = transmission_truth(freqs, **common)
        params = TransmissionModel.fit(
            freqs, signals, edelay=0.02, fit_bg_amp_slope=True
        )
        fitted = TransmissionModel.calc_signals(freqs, **params)

    np.testing.assert_allclose(params["freq"], freq, atol=0.01)
    np.testing.assert_allclose(params["Ql"], Ql, rtol=1e-3)
    np.testing.assert_allclose(fitted, signals, atol=1e-8)


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
def test_fit_panels_propagate_correlated_iq_at_fixed_calibration(
    model: type[HangerModel] | type[TransmissionModel],
) -> None:
    freqs = np.linspace(6025.0, 5975.0, 51)
    common = dict(freq=6000.0, Ql=700.0, edelay=0.021, bg_amp_slope=0.008)
    cov = np.tile([[4e-4, -2e-4], [-2e-4, 3e-4]], (len(freqs), 1, 1))
    cov[0] = np.nan
    fig = Figure()
    if model is HangerModel:
        signals = hanger_truth(freqs, Qc_abs=980.0, phi=0.12, a0=1.2 + 0.4j, **common)
        params = HangerModel.fit(freqs, signals, edelay=0.021)
        HangerModel.visualize_fit(
            freqs, signals, params, figure=fig, mean_covariance=cov
        )
    else:
        signals = transmission_truth(freqs, a0=1.2 + 0.4j, **common)
        params = TransmissionModel.fit(freqs, signals, edelay=0.021)
        TransmissionModel.visualize_fit(
            freqs, signals, params, figure=fig, mean_covariance=cov
        )

    xc, yc, _ = params["circle_params"]
    factor = np.exp(
        2j * np.pi * freqs * params["edelay"]
        - params["bg_amp_slope"] * (freqs - params["freq"])
    )

    def panels(z: NDArray[np.complex128]) -> NDArray[np.float64]:
        return np.stack((np.angle(factor * z - complex(xc, yc)), np.abs(z)))

    eps = 1e-6
    gradients = np.stack(
        [
            (panels(signals + h) - panels(signals - h)) / (2 * eps)
            for h in (eps, 1j * eps)
        ],
        axis=-1,
    )
    iq, phase, magnitude = fig.axes
    assert not iq.containers
    for ax, gradient in zip((phase, magnitude), gradients, strict=True):
        bars = next(c for c in ax.collections if isinstance(c, LineCollection))
        segments = np.array([s for s in bars.get_segments() if len(s)])
        np.testing.assert_allclose(segments[:, 0, 0], freqs[1:])
        expected = np.sqrt(np.einsum("ij,ijk,ik->i", gradient, cov, gradient))
        np.testing.assert_allclose(
            (segments[:, 1, 1] - segments[:, 0, 1]) / 2, expected[1:], rtol=1e-6
        )


def test_hanger_fit_recovers_noisy_notch_when_rational_pole_is_outside_sweep() -> None:
    freq, fwhm = 7080.0, 1.4
    freqs = freq + np.linspace(-9.8, 9.8, 99)
    ql = freq / fwhm
    clean = hanger_truth(
        freqs,
        freq=freq,
        Ql=ql,
        Qc_abs=ql / 0.68,
        phi=-0.12,
        a0=1.0 + 0.2j,
        edelay=0.4,
        bg_amp_slope=0.001,
    )
    # This noise puts the rational pre-fit pole outside the sweep even though
    # its RMS is low enough to accept. Assert recovery through the public fit.
    rng = np.random.default_rng(44)
    noise_sigma = 0.065
    signals = clean + noise_sigma * (
        rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size)
    )

    result = HangerModel.fit(freqs, signals, fit_bg_amp_slope=True)

    # Local 1-sigma errors from noise_sigma * row norms of the pseudoinverse
    # of the analytic model's IQ Jacobian at truth, in MHz (rounded up).
    assert result["freq"] == pytest.approx(freq, rel=0, abs=3 * 0.046)
    assert result["fwhm"] == pytest.approx(fwhm, rel=0, abs=3 * 0.092)


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
def test_model_fit_rejects_zero_signal(
    model: type[HangerModel] | type[TransmissionModel],
) -> None:
    freqs = np.linspace(5990.0, 6010.0, 11)
    signals = np.zeros_like(freqs, dtype=np.complex128)

    with pytest.raises(ValueError, match="non-zero signal"):
        model.fit(freqs, signals, fit_bg_amp_slope=True)


def test_transmission_fit_recovers_freq_and_Ql():
    f0, Ql = 5000.0, 500.0
    a0 = 1.0 + 0j
    edelay = 0.0
    freqs = np.linspace(f0 - 50, f0 + 50, 801)
    signals = TransmissionModel.calc_signals(freqs, f0, Ql, a0, edelay)
    params = TransmissionModel.fit(freqs, signals, edelay=edelay)
    assert abs(params["freq"] - f0) / f0 < 1e-3
    assert abs(params["Ql"] - Ql) / Ql < 1e-1


def test_hanger_fit_recovers_freq_and_Ql():
    f0, Ql, Qc = 5000.0, 4000.0, 6000.0
    phi = 0.0
    a0 = 1.0 + 0j
    edelay = 0.0
    freqs = np.linspace(f0 - 20, f0 + 20, 801)
    signals = HangerModel.calc_signals(freqs, f0, Ql, Qc, phi, a0, edelay)
    params = HangerModel.fit(freqs, signals, edelay=edelay)
    assert abs(params["freq"] - f0) / f0 < 1e-3
    assert abs(params["Ql"] - Ql) / Ql < 2e-1


def test_circle_fit_recovers_nonuniform_exact_circle():
    center = 2.3 - 0.7j
    radius = 1.9
    angles = np.asarray(np.linspace(-2.8, 2.4, 301) ** 3 / 8.0, dtype=np.float64)
    signals = np.asarray(center + radius * np.exp(1j * angles), dtype=np.complex128)

    xc, yc, fitted_radius = fit_circle_params(signals.real, signals.imag)

    np.testing.assert_allclose(xc, center.real, atol=1e-9)
    np.testing.assert_allclose(yc, center.imag, atol=1e-9)
    np.testing.assert_allclose(fitted_radius, radius, atol=1e-9)


def test_hanger_fit_recovers_nonuniform_grid_with_edelay():
    f0, Ql, Qc = 6050.0, 4000.0, 6000.0
    phi = 0.1
    a0 = 35.0 * np.exp(0.2j)
    edelay = -1.117
    theta0 = -0.32

    def theta(freq: float) -> float:
        return theta0 + 2.0 * np.arctan(2.0 * Ql * (1.0 - freq / f0))

    thetas = np.linspace(theta(6000.0), theta(6100.0), 301)
    freqs = f0 * (1.0 - np.tan((thetas - theta0) / 2.0) / (2.0 * Ql))
    signals = HangerModel.calc_signals(freqs, f0, Ql, Qc, phi, a0, edelay)

    params = HangerModel.fit(freqs, signals)

    np.testing.assert_allclose(params["freq"], f0, atol=0.1)
    np.testing.assert_allclose(params["Ql"], Ql, rtol=0.1)
    np.testing.assert_allclose(params["edelay"], edelay, atol=1e-3)


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
def test_model_fit_recovers_large_delay_nonuniform_truth(
    model: type[HangerModel] | type[TransmissionModel],
) -> None:
    freq, Ql, edelay = 5549.0, 740.0, 11.299
    freqs = homophasal_like_grid(freq, Ql, 15.0, 301)
    common = dict(
        freq=freq,
        Ql=Ql,
        a0=1.25 * np.exp(0.31j),
        edelay=edelay,
        bg_amp_slope=0.004,
    )
    if model is HangerModel:
        signals = hanger_truth(freqs, Qc_abs=1100.0, phi=0.12, **common)
    else:
        signals = transmission_truth(freqs, **common)

    params = model.fit(freqs, signals, fit_bg_amp_slope=True)
    if model is HangerModel:
        assert "Qc" in params
        fitted = HangerModel.calc_signals(freqs, **params)
    else:
        assert "Qc" not in params
        fitted = TransmissionModel.calc_signals(freqs, **params)
    nrmse = np.sqrt(np.mean(np.abs(fitted - signals) ** 2)) / np.ptp(np.abs(signals))

    np.testing.assert_allclose(params["freq"], freq, atol=0.08)
    np.testing.assert_allclose(params["Ql"], Ql, rtol=0.03)
    np.testing.assert_allclose(params["edelay"], edelay, atol=2e-3)
    assert nrmse < 0.01


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
def test_explicit_edelay_bypasses_branch_search(
    model: type[HangerModel] | type[TransmissionModel],
) -> None:
    freqs = homophasal_like_grid(5549.0, 740.0, 15.0, 301)
    common = dict(
        freq=5549.0,
        Ql=740.0,
        a0=1.25 * np.exp(0.31j),
        edelay=11.299,
        bg_amp_slope=0.0,
    )
    if model is HangerModel:
        signals = hanger_truth(freqs, Qc_abs=1100.0, phi=0.12, **common)
    else:
        signals = transmission_truth(freqs, **common)

    params = model.fit(
        freqs,
        signals,
        edelay=11.299,
        edelay_search_radius=-1.0,
    )

    assert params["edelay"] == 11.299
    np.testing.assert_allclose(params["freq"], 5549.0, atol=0.08)
    np.testing.assert_allclose(params["Ql"], 740.0, rtol=0.03)


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
def test_model_fit_uses_edelay_branch_seed(
    model: type[HangerModel] | type[TransmissionModel],
) -> None:
    freq, Ql, edelay = 5549.0, 740.0, 11.299
    # The seed chooses a noncanonical alias that the uniform data cannot identify.
    freqs = np.linspace(freq - 15.0, freq + 15.0, 301)
    common = dict(
        freq=freq,
        Ql=Ql,
        a0=1.25 * np.exp(0.31j),
        edelay=edelay,
        bg_amp_slope=0.0,
    )
    if model is HangerModel:
        signals = hanger_truth(freqs, Qc_abs=1100.0, phi=0.12, **common)
    else:
        signals = transmission_truth(freqs, **common)

    params = model.fit(freqs, signals, edelay_branch_seed=edelay)

    np.testing.assert_allclose(params["edelay"], edelay, atol=3e-3)
    np.testing.assert_allclose(params["freq"], freq, atol=0.08)
    np.testing.assert_allclose(params["Ql"], Ql, rtol=0.04)


def test_get_proper_model_hanger_vs_transmission():
    freqs = np.linspace(4980, 5020, 801)
    hanger = HangerModel.calc_signals(freqs, 5000.0, 4000.0, 6000.0, 0.0, 1.0 + 0j, 0.0)
    tm = TransmissionModel.calc_signals(freqs, 5000.0, 4000.0, 1.0 + 0j, 0.0)
    assert isinstance(get_proper_model(freqs, hanger), HangerModel)
    assert isinstance(get_proper_model(freqs, tm), TransmissionModel)


@pytest.mark.parametrize(
    ("model", "truth", "grid", "bg_amp_slope", "explicit_edelay"),
    [
        (
            HangerModel,
            hanger_truth,
            lambda f, q: np.linspace(f - 35.0, f + 35.0, 501),
            0.012,
            True,
        ),
        (
            HangerModel,
            hanger_truth,
            lambda f, q: homophasal_like_grid(f, q, 35.0, 501),
            -0.009,
            False,
        ),
        (
            TransmissionModel,
            transmission_truth,
            lambda f, q: np.linspace(f - 35.0, f + 35.0, 501),
            -0.011,
            False,
        ),
        (
            TransmissionModel,
            transmission_truth,
            lambda f, q: homophasal_like_grid(f, q, 35.0, 501),
            0.010,
            True,
        ),
    ],
)
def test_bg_amp_fit_recovers_analytic_truth_across_models_and_grids(
    model: type[HangerModel] | type[TransmissionModel],
    truth: Callable[..., NDArray[np.complex128]],
    grid: Callable[[float, float], NDArray[np.float64]],
    bg_amp_slope: float,
    explicit_edelay: bool,
) -> None:
    freq, Ql = 6053.0, 820.0
    a0 = 1.4 * np.exp(0.37j)
    edelay = 0.031
    freqs = grid(freq, Ql)
    common = dict(
        freq=freq,
        Ql=Ql,
        a0=a0,
        edelay=edelay,
        bg_amp_slope=bg_amp_slope,
    )
    if model is HangerModel:
        signals = truth(freqs, Qc_abs=1150.0, phi=0.13, **common)
    else:
        signals = truth(freqs, **common)

    params = model.fit(
        freqs,
        signals,
        edelay=edelay if explicit_edelay else None,
        fit_bg_amp_slope=True,
    )

    np.testing.assert_allclose(params["freq"], freq, atol=0.08)
    np.testing.assert_allclose(params["Ql"], Ql, rtol=0.03)
    np.testing.assert_allclose(params["bg_amp_slope"], bg_amp_slope, atol=3e-4)
    np.testing.assert_allclose(params["edelay"], edelay, atol=5e-4)
    if model is HangerModel:
        hanger_params: Any = params
        np.testing.assert_allclose(abs(hanger_params["Qc"]), 1150.0, rtol=0.04)
        np.testing.assert_allclose(hanger_params["phi"], 0.13, atol=0.02)


def test_bg_amp_signal_is_global_positive_real_multiplier() -> None:
    freqs = np.asarray([5980.0, 6000.0, 6030.0], dtype=np.float64)
    g = 0.017
    zero = HangerModel.calc_signals(
        freqs, 6000.0, 700.0, 950.0, 0.21, 1.2 - 0.3j, 0.04, 0.0
    )
    tilted = HangerModel.calc_signals(
        freqs, 6000.0, 700.0, 950.0, 0.21, 1.2 - 0.3j, 0.04, g
    )

    np.testing.assert_array_equal(
        zero,
        HangerModel.calc_signals(freqs, 6000.0, 700.0, 950.0, 0.21, 1.2 - 0.3j, 0.04),
    )
    ratio = tilted / zero
    np.testing.assert_allclose(ratio.imag, 0.0, atol=1e-14)
    np.testing.assert_allclose(ratio.real, np.exp(g * (freqs - 6000.0)))


def test_disabled_fit_returns_zero_amplitude_slope() -> None:
    freqs = np.linspace(5970.0, 6030.0, 401)
    signals = transmission_truth(
        freqs,
        freq=6000.0,
        Ql=650.0,
        a0=0.8 + 0.2j,
        edelay=0.0,
        bg_amp_slope=0.0,
    )

    params = TransmissionModel.fit(freqs, signals, edelay=0.0)

    assert params["bg_amp_slope"] == 0.0
    assert params["bg_phase_curvature"] == 0.0
    assert set(params) == {
        "freq",
        "fwhm",
        "Ql",
        "a0",
        "edelay",
        "theta0",
        "bg_amp_slope",
        "bg_phase_curvature",
        "circle_params",
    }


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
@pytest.mark.parametrize(
    (
        "fit_bg_amp_slope",
        "fit_bg_phase_curvature",
        "bg_amp_slope",
        "bg_phase_curvature",
    ),
    [
        (True, False, 0.010, 0.0),
        (False, True, 0.0, -8.0e-4),
        (True, True, -0.008, 6.0e-4),
    ],
)
def test_background_options_recover_only_enabled_terms(
    model: type[HangerModel] | type[TransmissionModel],
    fit_bg_amp_slope: bool,
    fit_bg_phase_curvature: bool,
    bg_amp_slope: float,
    bg_phase_curvature: float,
) -> None:
    freq, Ql = 6053.0, 820.0
    freqs = homophasal_like_grid(freq, Ql, 35.0, 501)
    common = dict(
        freq=freq,
        Ql=Ql,
        a0=1.4 * np.exp(0.37j),
        edelay=0.031,
        bg_amp_slope=bg_amp_slope,
        bg_phase_curvature=bg_phase_curvature,
    )
    if model is HangerModel:
        signals = hanger_truth(freqs, Qc_abs=1150.0, phi=0.13, **common)
    else:
        signals = transmission_truth(freqs, **common)

    params = model.fit(
        freqs,
        signals,
        edelay=common["edelay"],
        fit_bg_amp_slope=fit_bg_amp_slope,
        fit_bg_phase_curvature=fit_bg_phase_curvature,
    )

    np.testing.assert_allclose(params["freq"], freq, atol=0.08)
    np.testing.assert_allclose(params["Ql"], Ql, rtol=0.03)
    np.testing.assert_allclose(params["edelay"], common["edelay"], atol=5e-4)
    np.testing.assert_allclose(
        params["bg_amp_slope"],
        bg_amp_slope if fit_bg_amp_slope else 0.0,
        atol=3e-4,
    )
    np.testing.assert_allclose(
        params["bg_phase_curvature"],
        bg_phase_curvature if fit_bg_phase_curvature else 0.0,
        atol=8e-5,
    )


@pytest.mark.parametrize(
    "count,slope,curvature,noise",
    [
        (301, 0.008, 7e-4, 0.0),
        (101, 0.0, 7e-4, 0.002),
        (101, 0.008, -7e-4, 0.002),
        (301, 0.0, 3e-4, 0.002),
    ],
)
def test_seeded_hanger_fit_recovers_resonance_with_phase_curvature(
    count: int, slope: float, curvature: float, noise: float
) -> None:
    freqs = np.linspace(5965.0, 6035.0, count)[1:-1]
    signals = hanger_truth(
        freqs,
        freq=6000.0,
        Ql=700.0,
        Qc_abs=980.0,
        phi=0.12,
        a0=1.2 * np.exp(0.3j),
        edelay=0.021,
        bg_amp_slope=slope,
        bg_phase_curvature=curvature,
    )
    rng = np.random.default_rng(17)
    signals += noise * (rng.normal(size=len(freqs)) + 1j * rng.normal(size=len(freqs)))

    params = HangerModel.fit(
        freqs,
        signals,
        edelay_branch_seed=0.021,
        fit_bg_amp_slope=True,
        fit_bg_phase_curvature=True,
    )

    np.testing.assert_allclose(params["freq"], 6000.0, rtol=0, atol=0.05)
    np.testing.assert_allclose(params["fwhm"], 6000.0 / 700.0, rtol=0.01)
    np.testing.assert_allclose(params["edelay"], 0.021, rtol=0, atol=2e-5)
    np.testing.assert_allclose(params["bg_amp_slope"], slope, rtol=0, atol=2e-4)
    np.testing.assert_allclose(
        params["bg_phase_curvature"], curvature, rtol=0, atol=2e-5
    )
    fitted = HangerModel.calc_signals(freqs, **params)
    assert np.sqrt(np.mean(np.abs(fitted - signals) ** 2)) < max(1e-6, 2 * noise)


def test_fixed_noise_refinement_reduces_complex_residual() -> None:
    freq, Ql, Qc_abs = 6053.0, 710.0, 1040.0
    freqs = homophasal_like_grid(freq, Ql, 45.0, 601)
    clean = hanger_truth(
        freqs,
        freq=freq,
        Ql=Ql,
        Qc_abs=Qc_abs,
        phi=-0.17,
        a0=1.1 + 0.28j,
        edelay=0.024,
        bg_amp_slope=0.013,
    )
    rng = np.random.default_rng(20260716)
    signals = clean + 0.0015 * (
        rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))
    )

    sequential = HangerModel.fit(freqs, signals, edelay=0.024)
    refined = HangerModel.fit(freqs, signals, edelay=0.024, fit_bg_amp_slope=True)
    sequential_fit = HangerModel.calc_signals(freqs, **sequential)
    refined_fit = HangerModel.calc_signals(freqs, **refined)

    sequential_rmse = np.sqrt(np.mean(np.abs(sequential_fit - signals) ** 2))
    refined_rmse = np.sqrt(np.mean(np.abs(refined_fit - signals) ** 2))
    assert refined_rmse < 0.35 * sequential_rmse


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("exception", "backend exploded"),
        ("exhausted", "maximum number of function evaluations"),
        ("nonfinite_x", "non-finite parameters"),
        ("nonfinite_fun", "non-finite residuals"),
        ("bound", "parameter.*0.*=0.0"),
    ],
)
def test_complex_refinement_rejects_failed_optimizer_results(
    monkeypatch: pytest.MonkeyPatch, failure: str, reason: str
) -> None:
    result = optimize.OptimizeResult(
        success=failure != "exhausted",
        message="The maximum number of function evaluations is exceeded.",
        nfev=10_000,
        x=np.array([0.0 if failure == "bound" else 1.0]),
        fun=np.array([0.0]),
        active_mask=np.array([-1 if failure == "bound" else 0]),
    )
    if failure == "nonfinite_x":
        result.x[0] = np.nan
    if failure == "nonfinite_fun":
        result.fun[0] = np.inf

    def optimizer(*args: Any, **kwargs: Any) -> optimize.OptimizeResult:
        if failure == "exception":
            raise RuntimeError("backend exploded")
        return result

    monkeypatch.setattr(optimize, "least_squares", optimizer)
    with pytest.raises(ValueError, match=f"synthetic.*{reason}") as exc_info:
        run_complex_refinement(
            lambda values: values - 1.0,
            [1.0],
            ([0.0], [2.0]),
            model_name="synthetic",
        )
    if failure == "exhausted":
        assert "nfev=10000" in str(exc_info.value)
    if failure == "exception":
        assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
def test_model_fit_does_not_substitute_initializer_on_refinement_failure(
    monkeypatch: pytest.MonkeyPatch,
    model: type[HangerModel] | type[TransmissionModel],
) -> None:
    freqs = np.linspace(5970.0, 6030.0, 101)
    signals = model.calc_signals(
        freqs,
        freq=6000.0,
        Ql=700.0,
        Qc=1100.0,
        phi=0.1,
        a0=1.0 + 0.2j,
        edelay=0.0,
    )

    def optimizer(*args: Any, **kwargs: Any) -> optimize.OptimizeResult:
        raise FloatingPointError("optimizer arithmetic failed")

    monkeypatch.setattr(optimize, "least_squares", optimizer)
    with pytest.raises(
        ValueError, match="complex refinement.*optimizer arithmetic failed"
    ):
        model.fit(freqs, signals, edelay=0.0, fit_bg_amp_slope=True)


@pytest.mark.parametrize("phase_fit_ql", [0.0, 1e-12, 1.0])
def test_hanger_fit_repairs_lower_bound_phase_initialization_and_converges(
    monkeypatch: pytest.MonkeyPatch, phase_fit_ql: float
) -> None:
    freqs = np.linspace(5970.0, 6030.0, 301)
    signals = hanger_truth(
        freqs,
        freq=6000.0,
        Ql=700.0,
        Qc_abs=1100.0,
        phi=0.1,
        a0=1.0 + 0.2j,
        edelay=0.0,
        bg_amp_slope=0.006,
    )
    curve_fit = optimize.curve_fit

    def phase_optimizer(*args: Any, **kwargs: Any) -> Any:
        values, covariance = curve_fit(*args, **kwargs)
        values[1] = phase_fit_ql
        return values, covariance

    # The external phase optimizer supplies a collapsed estimate. The joint fit
    # must still recover the resonance parameters and reconstruct the input signal.
    monkeypatch.setattr(optimize, "curve_fit", phase_optimizer)
    result = HangerModel.fit(freqs, signals, edelay=0.0, fit_bg_amp_slope=True)

    np.testing.assert_allclose(result["Ql"], 700.0, rtol=0.01)
    np.testing.assert_allclose(result["freq"], 6000.0, atol=0.01)
    np.testing.assert_allclose(
        HangerModel.calc_signals(freqs, **result), signals, atol=1e-6
    )
    sequential = HangerModel.fit(freqs, signals, edelay=0.0)
    assert sequential["Ql"] == phase_fit_ql


def test_bound_limited_refinement_raises_with_parameter_details() -> None:
    freqs = np.linspace(5970.0, 6030.0, 401)
    # A resonance outside the scan forces the bounded fit to its frequency limit.
    signals = transmission_truth(
        freqs,
        freq=6040.0,
        Ql=650.0,
        a0=0.8 + 0.2j,
        edelay=0.0,
        bg_amp_slope=0.006,
    )
    with pytest.raises(ValueError, match="transmission.*bound.*freq.*=.+"):
        TransmissionModel.fit(freqs, signals, edelay=0.0, fit_bg_amp_slope=True)


def test_refined_corrected_geometry_and_quality_factors_are_consistent() -> None:
    freq, Ql, Qc_abs, phi = 6053.0, 760.0, 1080.0, 0.18
    freqs = homophasal_like_grid(freq, Ql, 40.0, 551)[::-1]
    signals = hanger_truth(
        freqs,
        freq=freq,
        Ql=Ql,
        Qc_abs=Qc_abs,
        phi=phi,
        a0=1.3 * np.exp(-0.22j),
        edelay=-0.027,
        bg_amp_slope=-0.010,
    )

    params = HangerModel.fit(freqs, signals, fit_bg_amp_slope=True)
    corrected = signals * np.exp(1j * 2.0 * np.pi * freqs * params["edelay"])
    corrected *= np.exp(-params["bg_amp_slope"] * (freqs - params["freq"]))
    expected_circle = fit_circle_params(corrected.real, corrected.imag)

    np.testing.assert_allclose(params["circle_params"], expected_circle, atol=1e-10)
    np.testing.assert_allclose(abs(params["Qc"]), Qc_abs, rtol=0.04)
    expected_qi = 1.0 / (1.0 / params["Ql"] - np.real(1.0 / params["Qc"]))
    assert params["Qi"] is not None
    np.testing.assert_allclose(params["Qi"], expected_qi)
    assert params["qi_status"] == "physical"

    phase_data = calc_phase(corrected, expected_circle[0], expected_circle[1])
    order = np.argsort(freqs)
    phase_at_resonance = np.interp(params["freq"], freqs[order], phase_data[order])
    assert abs(params["theta0"] - phase_at_resonance) < 0.03


@pytest.mark.parametrize(
    ("model", "truth_kwargs"),
    [
        (
            HangerModel,
            {"Qc_abs": 980.0, "phi": 0.12},
        ),
        (TransmissionModel, {}),
    ],
)
def test_visualization_uses_corrected_domain_and_background_envelope(
    model: type[HangerModel] | type[TransmissionModel],
    truth_kwargs: dict[str, float],
) -> None:
    freq, Ql, g = 6000.0, 700.0, 0.008
    freqs = np.linspace(5965.0, 6035.0, 401)
    common = dict(
        freq=freq,
        Ql=Ql,
        a0=1.2 * np.exp(0.3j),
        edelay=0.021,
        bg_amp_slope=g,
    )
    truth_fn = hanger_truth if model is HangerModel else transmission_truth
    signals = truth_fn(freqs, **truth_kwargs, **common)
    params = model.fit(freqs, signals, edelay=common["edelay"], fit_bg_amp_slope=True)

    supplied = Figure(figsize=(9, 8))
    if model is HangerModel:
        assert "Qc" in params
        fig = HangerModel.visualize_fit(
            freqs,
            signals,
            params,
            figure=supplied,
            fit_bg_amp_slope=True,
            fit_bg_phase_curvature=False,
        )
    else:
        assert "Qc" not in params
        fig = TransmissionModel.visualize_fit(
            freqs,
            signals,
            params,
            figure=supplied,
            fit_bg_amp_slope=True,
            fit_bg_phase_curvature=False,
        )
    assert fig is supplied
    try:
        iq_ax, phase_ax, magnitude_ax = fig.axes
        iq_data = next(
            line for line in iq_ax.lines if line.get_label() == "corrected data"
        )
        phase_fit = next(
            line for line in phase_ax.lines if line.get_label() == "ideal phase fit"
        )
        raw_data = next(
            line for line in magnitude_ax.lines if line.get_label() == "raw data"
        )
        total_fit = next(
            line for line in magnitude_ax.lines if line.get_label() == "total fit"
        )
        envelope = next(
            line
            for line in magnitude_ax.lines
            if line.get_label() == "multiplicative background envelope"
        )

        corrected = signals * np.exp(1j * 2.0 * np.pi * freqs * params["edelay"])
        corrected *= np.exp(-params["bg_amp_slope"] * (freqs - params["freq"]))
        norm, _ = normalize_signal(corrected, params["circle_params"], params["a0"])
        np.testing.assert_allclose(
            np.asarray(iq_data.get_xdata(), dtype=np.float64), norm.real
        )
        np.testing.assert_allclose(
            np.asarray(iq_data.get_ydata(), dtype=np.float64), norm.imag
        )
        np.testing.assert_allclose(
            np.asarray(phase_fit.get_ydata(), dtype=np.float64),
            phase_func(freqs, params["freq"], params["Ql"], params["theta0"]),
        )
        np.testing.assert_allclose(
            np.asarray(raw_data.get_ydata(), dtype=np.float64), np.abs(signals)
        )
        np.testing.assert_allclose(
            np.asarray(total_fit.get_ydata(), dtype=np.float64),
            np.abs(
                HangerModel.calc_signals(freqs, **params)
                if "Qc" in params
                else TransmissionModel.calc_signals(freqs, **params)
            ),
        )
        np.testing.assert_allclose(
            np.asarray(envelope.get_ydata(), dtype=np.float64),
            abs(params["a0"])
            * np.exp(params["bg_amp_slope"] * (freqs - params["freq"])),
        )
        assert all("rad/MHz" not in text.get_text() for text in magnitude_ax.texts)
        fit_info = next(
            text for text in magnitude_ax.texts if "MHz$^{-1}$" in text.get_text()
        )
        assert fit_info.get_position()[0] == pytest.approx(0.98)
        assert fit_info.get_horizontalalignment() == "right"
        legend = magnitude_ax.get_legend()
        assert legend is not None
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ("model", "truth_kwargs"),
    [
        (HangerModel, {"Qc_abs": 980.0, "phi": 0.12}),
        (TransmissionModel, {}),
    ],
)
def test_visualization_omits_background_when_fit_is_disabled(
    model: type[HangerModel] | type[TransmissionModel],
    truth_kwargs: dict[str, float],
) -> None:
    freq, Ql = 6000.0, 700.0
    freqs = np.linspace(5965.0, 6035.0, 401)
    common = dict(
        freq=freq,
        Ql=Ql,
        a0=1.2 * np.exp(0.3j),
        edelay=0.021,
        bg_amp_slope=0.0,
    )
    truth_fn = hanger_truth if model is HangerModel else transmission_truth
    signals = truth_fn(freqs, **truth_kwargs, **common)
    params = model.fit(freqs, signals, edelay=common["edelay"], fit_bg_amp_slope=False)

    supplied = Figure(figsize=(9, 8))
    if model is HangerModel:
        assert "Qc" in params
        fig = HangerModel.visualize_fit(
            freqs,
            signals,
            params,
            figure=supplied,
            fit_bg_amp_slope=False,
            fit_bg_phase_curvature=False,
        )
    else:
        assert "Qc" not in params
        fig = TransmissionModel.visualize_fit(
            freqs,
            signals,
            params,
            figure=supplied,
            fit_bg_amp_slope=False,
            fit_bg_phase_curvature=False,
        )
    assert fig is supplied
    try:
        magnitude_ax = fig.axes[2]
        labels = [line.get_label() for line in magnitude_ax.lines]
        assert "multiplicative background envelope" not in labels
        legend = magnitude_ax.get_legend()
        assert legend is not None
        assert "multiplicative background envelope" not in {
            text.get_text() for text in legend.get_texts()
        }
        assert all("MHz$^{-1}$" not in text.get_text() for text in magnitude_ax.texts)
        assert all("rad/MHz" not in text.get_text() for text in magnitude_ax.texts)
    finally:
        plt.close(fig)


def test_hanger_model_incompatible_qi_keeps_complex_fit() -> None:
    freqs = np.linspace(5965.0, 6035.0, 401)
    signals = hanger_truth(
        freqs,
        freq=6000.0,
        Ql=700.0,
        Qc_abs=400.0,
        phi=0.0,
        a0=1.2 * np.exp(0.3j),
        edelay=0.0,
        bg_amp_slope=0.008,
        bg_phase_curvature=5.0e-4,
    )

    params = HangerModel.fit(
        freqs,
        signals,
        edelay=0.0,
        fit_bg_amp_slope=True,
        fit_bg_phase_curvature=True,
    )

    assert params["Qi"] is None
    assert params["qi_status"] == "model_incompatible"
    np.testing.assert_allclose(params["bg_amp_slope"], 0.008, atol=3e-4)
    np.testing.assert_allclose(params["bg_phase_curvature"], 5.0e-4, atol=8e-5)
    fitted = HangerModel.calc_signals(freqs, **params)
    assert np.sqrt(np.mean(np.abs(fitted - signals) ** 2)) < 1e-5


def test_visualization_shows_phase_curvature_only_when_enabled() -> None:
    freqs = np.linspace(5965.0, 6035.0, 401)
    signals = transmission_truth(
        freqs,
        freq=6000.0,
        Ql=700.0,
        a0=1.2 * np.exp(0.3j),
        edelay=0.021,
        bg_amp_slope=0.0,
        bg_phase_curvature=7.0e-4,
    )
    params = TransmissionModel.fit(
        freqs,
        signals,
        edelay=0.021,
        fit_bg_phase_curvature=True,
    )

    supplied = Figure(figsize=(9, 8))
    fig = TransmissionModel.visualize_fit(
        freqs,
        signals,
        params,
        figure=supplied,
        fit_bg_amp_slope=False,
        fit_bg_phase_curvature=True,
    )
    assert fig is supplied
    try:
        magnitude_ax = fig.axes[2]
        assert any("rad/MHz" in text.get_text() for text in magnitude_ax.texts)
        assert all(
            line.get_label() != "multiplicative background envelope"
            for line in magnitude_ax.lines
        )
    finally:
        plt.close(fig)
