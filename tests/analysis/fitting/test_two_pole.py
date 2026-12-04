from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fitting.resonance.two_pole import (
    TwoPoleModel,
    TwoPoleOptions,
    fit_two_pole,
)

_REFERENCE = 6000.0
_CENTERS = (5999.95, 6000.45)
_DELAY_US = 0.29
_SLOPE = 0.17
_MISMATCH = np.deg2rad(45.0)
_GAIN = 0.8 + 0.3j
_COUPLING = 0.5


def _mixture(freqs: NDArray[np.float64]) -> NDArray[np.complex128]:
    # Independently evaluate the weighted susceptibility at known physical coordinates.
    detuning = freqs[:, None] - np.array(_CENTERS)
    responses = (1 + 2j * detuning) ** -1
    return np.asarray(responses @ np.array([0.6, 0.4]), dtype=np.complex128)


def _noisy(
    iq: NDArray[np.complex128], resonance_amplitude: float
) -> NDArray[np.complex128]:
    rng = np.random.default_rng(20261204)
    noise = rng.normal(size=(2, iq.size))
    return iq + 0.002 * resonance_amplitude * (noise[0] + 1j * noise[1])


def test_hanger_recovers_complex_mixture_with_shared_mismatch_and_free_delay() -> None:
    freqs = np.linspace(_REFERENCE - 1.5, _REFERENCE + 1.5, 101)
    detuning = freqs - _REFERENCE
    envelope = np.exp((_SLOPE - 2j * np.pi * _DELAY_US) * detuning)
    iq = _GAIN * envelope * (1 - _COUPLING * np.exp(1j * _MISMATCH) * _mixture(freqs))

    fit = fit_two_pole(
        freqs,
        _noisy(iq, _COUPLING * abs(_GAIN)),
        TwoPoleOptions(
            model="hm", fit_bg_amp_slope=True, edelay_branch_seed=_DELAY_US - 0.12
        ),
    )

    assert fit.centers_mhz == pytest.approx(_CENTERS, abs=0.02)
    assert fit.weights == pytest.approx((0.6, 0.4), abs=0.05)
    assert fit.fwhm_mhz == pytest.approx(1.0, abs=0.02)
    assert fit.mismatch_rad == pytest.approx(_MISMATCH, abs=0.02)
    assert fit.edelay_us == pytest.approx(_DELAY_US, abs=0.005)
    assert fit.bg_amp_slope == pytest.approx(_SLOPE, abs=0.01)
    np.testing.assert_allclose(fit.predict(freqs), iq, atol=0.004, rtol=0)


def test_transmission_recovers_peak_with_curvature_and_no_direct_path() -> None:
    # Nonuniform and descending: the sampled phase can distinguish this delay
    # from neighboring aliases, and the search must not assume ascending RF.
    normalized = np.linspace(1.0, -1.0, 101)
    detuning = np.sign(normalized) * 1.5 * np.abs(normalized) ** 1.3
    freqs = _REFERENCE + detuning
    delay_us, curvature = 14.7, 0.22
    envelope = np.exp(1j * (-2 * np.pi * delay_us * detuning + curvature * detuning**2))
    iq = _GAIN * envelope * _mixture(freqs)

    fit = fit_two_pole(
        freqs,
        _noisy(iq, abs(_GAIN)),
        TwoPoleOptions(
            model="t", fit_bg_phase_curvature=True, edelay_max_search_radius=25.0
        ),
    )

    assert fit.centers_mhz == pytest.approx(_CENTERS, abs=0.02)
    assert fit.weights == pytest.approx((0.6, 0.4), abs=0.05)
    assert fit.fwhm_mhz == pytest.approx(1.0, abs=0.02)
    assert fit.direct_path is None
    assert fit.mismatch_rad is None
    assert fit.bg_amp_slope == 0.0
    assert fit.bg_phase_curvature == pytest.approx(curvature, abs=0.02)
    assert fit.edelay_us == pytest.approx(delay_us, abs=0.005)
    np.testing.assert_allclose(fit.predict(freqs), iq, atol=0.004, rtol=0)


@pytest.mark.parametrize("model", ["hm", "t"])
def test_decomposition_only_publishes_supported_poles(model: TwoPoleModel) -> None:
    freqs = np.linspace(_REFERENCE - 1.5, _REFERENCE + 1.5, 101)
    xs = freqs - _REFERENCE
    envelope = _GAIN * np.exp(-2j * np.pi * _DELAY_US * xs)
    coupling = -_COUPLING * np.exp(1j * _MISMATCH) if model == "hm" else 1.0
    direct = 1.0 if model == "hm" else 0.0
    rng = np.random.default_rng(20261204)
    noise_i, noise_q = rng.normal(size=(2, freqs.size))
    noise = abs(coupling * _GAIN) * (noise_i + 1j * noise_q)
    # Same observation design for all controls; no noise or ground truth passed to the fitter.
    cases = {
        "resolved": (0.50, 0.4, 0.002),
        "coincident": (0.0, 0.4, 0.002),
        "single effective pole": (0.50, 0.0, 0.002),
        "weak split": (0.10, 0.4, 0.01),
    }
    # Reverse both the order of cases and samples. The uniform grid cannot identify
    # an absolute delay, so also try an equivalent delay prior one alias away.
    for names, sample_order, seed in (
        (tuple(cases), slice(None), _DELAY_US),
        (tuple(reversed(cases)), slice(None, None, -1), _DELAY_US + 1 / 0.03),
    ):
        for name in names:
            separation, high_weight, sigma = cases[name]
            centers = (0.2 - separation / 2, 0.2 + separation / 2)
            low, high = (1 / (1 + 2j * (xs - center)) for center in centers)
            clean = envelope * (
                direct + coupling * ((1 - high_weight) * low + high_weight * high)
            )
            observed = clean + sigma * noise
            fit = fit_two_pole(
                freqs[sample_order],
                observed[sample_order],
                TwoPoleOptions(model=model, edelay_branch_seed=seed),
            )
            assert np.isfinite(fit.fwhm_mhz) and fit.fwhm_mhz > 0
            assert np.sqrt(np.mean(abs(fit.predict(freqs) - clean) ** 2)) < (
                1.5 * sigma * abs(coupling * _GAIN)
            ), name
            if name == "resolved":
                assert fit.centers_mhz == pytest.approx(_CENTERS, abs=0.02)
                assert fit.weights == pytest.approx((0.6, 0.4), abs=0.05)
                assert fit.fwhm_mhz == pytest.approx(1.0, abs=0.02)
            else:
                assert fit.centers_mhz is None, name
                assert fit.weights is None, name


@pytest.mark.parametrize("model", ["hm", "t"])
@pytest.mark.parametrize(("delay", "canonical"), [(0.29, 0.29), (16.0, -16.0)])
def test_equivalent_delay_seeds_share_the_canonical_prediction(
    model: TwoPoleModel, delay: float, canonical: float
) -> None:
    # An even point count puts the reference between samples. An odd alias
    # shift changes the phase at that reference, so coefficients must rotate.
    xs = (np.arange(102) - 50.5) / 32
    freqs = _REFERENCE + xs
    susceptibility = _mixture(freqs)
    if model == "hm":
        susceptibility = 1 - _COUPLING * np.exp(1j * _MISMATCH) * susceptibility
    iq = _GAIN * np.exp(-2j * np.pi * delay * xs) * susceptibility
    for seed in (delay + 32, delay, delay - 32):
        fit = fit_two_pole(
            freqs, iq, TwoPoleOptions(model=model, edelay_branch_seed=seed)
        )
        assert fit.edelay_us == pytest.approx(canonical, abs=2e-6)
        assert fit.resolved
        assert fit.centers_mhz == pytest.approx(_CENTERS, abs=2e-6)
        assert fit.weights == pytest.approx((0.6, 0.4), abs=2e-6)
        np.testing.assert_allclose(fit.predict(freqs), iq, atol=2e-6, rtol=0)
        if model == "hm":
            assert fit.mismatch_rad == pytest.approx(_MISMATCH, abs=2e-6)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model": "auto"}, "model"),
        ({"edelay_branch_seed": np.inf}, "seed.*finite"),
        ({"edelay_branch_seed": True}, "seed.*finite"),
        ({"edelay_max_search_radius": -1.0}, "radius.*positive"),
        ({"edelay_branch_seed": 0.0, "edelay_max_search_radius": 10.0}, "seed.*radius"),
    ],
)
def test_rejects_invalid_controls(overrides: dict[str, object], message: str) -> None:
    freqs = np.linspace(_REFERENCE - 1.5, _REFERENCE + 1.5, 101)
    iq = _mixture(freqs)
    with pytest.raises(ValueError, match=message):
        fit_two_pole(freqs, iq, replace(TwoPoleOptions(model="t"), **overrides))


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("short", "nine samples"),
        ("duplicates", "monotonic"),
        ("nonfinite", "finite"),
        ("flat", "no usable"),
    ],
)
def test_rejects_unusable_samples(case: str, message: str) -> None:
    freqs = np.linspace(_REFERENCE - 1.5, _REFERENCE + 1.5, 101)
    iq = _mixture(freqs)
    if case == "short":
        freqs, iq = freqs[:8], iq[:8]
    elif case == "duplicates":
        freqs[2] = freqs[1]
    elif case == "nonfinite":
        iq[0] = complex(np.nan)
    else:
        iq.fill(1.0 + 1j)
    with pytest.raises(ValueError, match=message):
        fit_two_pole(freqs, iq, TwoPoleOptions(model="t"))
