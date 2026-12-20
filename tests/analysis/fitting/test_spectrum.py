"""Candidate selection and isolated numerical spectrum fitting contracts."""

import json
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fitting import detect_peaks
from zcu_tools.analysis.fitting.spectrum import (
    NoPeakCandidate,
    SpectrumFitOptions,
    fit_spectrum,
)


@pytest.mark.parametrize(
    "expected, center, width, interval",
    [(5040.0, 5040.0, 6.0, (5010.0, 5100.0)), (None, 4980.0, 8.0, (4900.0, 5010.0))],
)
def test_selected_peak_excludes_its_neighbour(
    expected: float | None, center: float, width: float, interval: tuple[float, float]
) -> None:
    freqs = np.linspace(4900.0, 5100.0, 801)
    # Independent Lorentzian truths: centers 4980/5040, FWHM 8/6 MHz.
    observed = 1 / (1 + ((freqs - 4980) / 4) ** 2)
    observed += 0.6 / (1 + ((freqs - 5040) / 3) ** 2)
    original = observed.copy()

    fit = fit_spectrum(
        freqs, observed, SpectrumFitOptions(expected_center_mhz=expected)
    )

    assert fit.freq == pytest.approx(center, abs=0.02)
    assert fit.fwhm == pytest.approx(width, rel=0.03)
    assert fit.selected_peak is not None
    assert fit.selected_peak.center == pytest.approx(center, abs=0.25)
    assert [peak.center for peak in fit.peaks] == pytest.approx(
        [4980.0, 5040.0], abs=0.25
    )
    assert fit.freqs.min() == interval[0]
    assert fit.freqs.max() == interval[1]
    assert fit.freqs.shape == fit.observed.shape == fit.fitted.shape
    assert np.isfinite([fit.freq_err, fit.fwhm_err]).all()
    np.testing.assert_array_equal(observed, original)


def test_isolated_fit_rejects_unknown_model() -> None:
    freqs, observed = _signed_sinc()
    options = SpectrumFitOptions(**json.loads('{"model_type": "sincx"}'))

    with pytest.raises(ValueError, match="model_type"):
        fit_spectrum(freqs, observed, options)


def _signed_sinc() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    freqs = np.linspace(4900.0, 5100.0, 401)
    return freqs, 0.1 + 2 * np.sinc((freqs - 5000) / 5)


@pytest.mark.parametrize("descending, expected", [(False, None), (True, 5001.0)])
def test_isolated_sinc_recovers_linewidth_between_sidelobes(
    descending: bool, expected: float | None
) -> None:
    freqs, observed = _signed_sinc()
    if descending:
        freqs, observed = freqs[::-1], observed[::-1]
    options = SpectrumFitOptions(model_type="sinc", expected_center_mhz=expected)
    peaks = None
    if expected is not None:
        peaks = tuple(
            detect_peaks(freqs, observed, min_width_samples=options.min_width_samples)
        )

    fit = fit_spectrum(freqs, observed, options, peaks=peaks)

    assert len(fit.peaks) == 3
    assert fit.selected_peak is not None
    assert fit.selected_peak.center == 5000.0
    window = (freqs >= 4994) & (freqs <= 5006)
    np.testing.assert_array_equal(fit.freqs, freqs[window])
    assert fit.freq == pytest.approx(5000.0, abs=0.01)
    assert fit.fwhm == pytest.approx(6.0335, abs=0.01)
    assert np.sqrt(np.mean((fit.fitted - fit.observed) ** 2)) < 1e-6


@pytest.mark.parametrize("isolate", [True, False])
def test_signed_sinc_recovers_center_width_and_negative_sidelobes(
    isolate: bool,
) -> None:
    freqs, observed = _signed_sinc()

    fit = fit_spectrum(
        freqs,
        observed,
        SpectrumFitOptions(model_type="sinc", min_prominence=0.5),
        isolate_peaks=isolate,
    )

    assert fit.freq == pytest.approx(5000.0, abs=0.01)
    assert fit.fwhm == pytest.approx(6.0335, rel=0.01)
    np.testing.assert_allclose(fit.fitted, fit.observed, atol=1e-6)
    assert fit.fitted.min() < 0


@pytest.mark.parametrize("model_type", ["lor", "sinc"])
@pytest.mark.parametrize("local_peak", [True, False])
def test_evaluate_predicts_at_new_coordinates_in_caller_order(
    model_type: Literal["lor", "sinc"], local_peak: bool
) -> None:
    freqs = np.linspace(4960.0, 5040.0, 81)
    offset = freqs - 5000.0
    if model_type == "lor":
        observed = 0.1 + 2 / (1 + (offset / 1.25) ** 2)
    else:
        observed = 0.1 + 0.001 * offset + 2 * np.sinc(offset / 5.5)

    fit = fit_spectrum(
        freqs,
        observed,
        SpectrumFitOptions(model_type=model_type, min_prominence=0.5),
        isolate_peaks=local_peak or model_type == "sinc",
        local_peak=local_peak,
    )
    lo, hi = fit.freqs.min(), fit.freqs.max()
    query = np.array([5000.5, hi, 4999.5, lo, hi])

    actual = fit.evaluate(query)

    assert actual.dtype == np.float64
    np.testing.assert_array_equal(fit.evaluate(fit.freqs), fit.fitted)
    x = query - 5000.0
    if model_type == "lor":
        expected = 0.1 + 2 * 1.25**2 / (1.25**2 + x**2)
        # The legacy whole-window fit bounds the baseline by the sample minimum.
        tolerance = 0.004
    else:
        angle = np.pi * x / 5.5
        expected = 0.1 + 0.001 * x + 2 * np.sin(angle) / angle
        tolerance = 1e-6
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def test_evaluate_rejects_nonfinite_nonvector_and_outside_fit_window() -> None:
    freqs = np.linspace(4960.0, 5040.0, 81)
    observed = 0.1 + 2 / (1 + ((freqs - 5000.0) / 1.25) ** 2)
    fit = fit_spectrum(freqs, observed, SpectrumFitOptions(), local_peak=True)
    lo, hi = fit.freqs.min(), fit.freqs.max()
    assert freqs.min() < lo < hi < freqs.max()

    for query in (
        np.array([np.nextafter(lo, -np.inf)]),
        np.array([np.nextafter(hi, np.inf)]),
        np.array([lo, np.nan]),
        np.array([np.inf]),
        np.array(5000.0),
        np.array([[5000.0]]),
    ):
        with pytest.raises(ValueError, match="MHz"):
            fit.evaluate(query)


def test_supplied_empty_candidates_allow_legacy_whole_window_fit() -> None:
    freqs = np.linspace(4900.0, 5100.0, 401)
    observed = 0.1 + 1 / (1 + ((freqs - 5000) / 4) ** 2)

    fit = fit_spectrum(
        freqs, observed, SpectrumFitOptions(), peaks=(), isolate_peaks=False
    )

    assert fit.freq == pytest.approx(5000.0, abs=0.01)
    assert fit.fwhm == pytest.approx(8.0, rel=0.01)
    assert fit.peaks == ()
    assert fit.selected_peak is None
    np.testing.assert_array_equal(fit.freqs, freqs)


def test_no_candidate_distinguishes_flat_signal_from_narrow_peak() -> None:
    freqs = np.linspace(4900.0, 5100.0, 401)
    with pytest.raises(NoPeakCandidate, match="No candidate.*prominence and SNR"):
        fit_spectrum(freqs, np.zeros_like(freqs), SpectrumFitOptions())

    spike = np.zeros_like(freqs)
    spike[200] = 1.0
    with pytest.raises(
        NoPeakCandidate,
        match=r"min_width_samples=3 samples: 5000 MHz .*observable width 1 samples",
    ):
        fit_spectrum(freqs, spike, SpectrumFitOptions(min_width_samples=3.0))


def test_local_peak_fits_weak_transition_in_wide_scan() -> None:
    freqs = np.linspace(4000.0, 6000.0, 8001)
    observed = 1 / (1 + ((freqs - 4500) / 6) ** 2)
    observed += 0.08 / (1 + ((freqs - 5500) / 2) ** 2)

    fit = fit_spectrum(
        freqs,
        observed,
        SpectrumFitOptions(expected_center_mhz=5500.0),
        local_peak=True,
    )

    assert fit.freq == pytest.approx(5500.0, abs=0.02)
    assert fit.fwhm == pytest.approx(4.0, rel=0.03)
    # Six HWHM on each side: 12 MHz for this 4 MHz FWHM line.
    assert fit.freqs.min() == pytest.approx(5488.0, abs=0.25)
    assert fit.freqs.max() == pytest.approx(5512.0, abs=0.25)


@pytest.mark.parametrize("descending", [False, True])
def test_local_peak_keeps_six_samples_despite_close_neighbours(
    descending: bool,
) -> None:
    freqs = np.arange(11.0)
    observed = np.array([0.0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0])
    if descending:
        freqs, observed = freqs[::-1], observed[::-1]

    fit = fit_spectrum(freqs, observed, SpectrumFitOptions(min_snr=0), local_peak=True)

    assert fit.freqs.size >= 6
    assert fit.selected_peak is not None
    assert fit.selected_peak.center == 5.0
    assert np.isfinite([fit.freq, fit.fwhm]).all()


@pytest.mark.parametrize("expected", [None, 5003.1])
def test_local_peak_selects_most_prominent_or_highest_nearby(
    expected: float | None,
) -> None:
    freqs = np.arange(5000.0, 5011.0)
    observed = np.array([0.0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0])

    fit = fit_spectrum(
        freqs,
        observed,
        SpectrumFitOptions(expected_center_mhz=expected, min_snr=0),
        local_peak=True,
    )

    assert fit.selected_peak is not None
    # With expected=5003.1, the lower peak at 5002 is nearer than the tallest.
    assert fit.selected_peak.center == 5005.0


def test_local_sinc_recovers_width_with_detected_sidelobe_neighbours() -> None:
    freqs, observed = _signed_sinc()

    fit = fit_spectrum(
        freqs,
        observed,
        SpectrumFitOptions(model_type="sinc", expected_center_mhz=5000.0),
        local_peak=True,
    )

    assert fit.freq == pytest.approx(5000.0, abs=0.01)
    assert fit.fwhm == pytest.approx(6.0335, rel=0.01)
    np.testing.assert_allclose(fit.fitted, fit.observed, atol=1e-6)


def test_local_peak_reports_snr_rejection_without_fitting_distant_peak() -> None:
    freqs = np.linspace(4000.0, 6000.0, 8001)
    observed = 1 / (1 + ((freqs - 4500) / 6) ** 2)
    observed += 0.08 / (1 + ((freqs - 5500) / 2) ** 2)
    observed += np.random.default_rng(42).normal(0, 0.001, freqs.size)

    with pytest.raises(
        NoPeakCandidate,
        match=r"Selected candidates=0 .*min_snr=100.*SNR thresholds",
    ):
        fit_spectrum(
            freqs,
            observed,
            SpectrumFitOptions(expected_center_mhz=5500.0, min_snr=100),
            local_peak=True,
        )


@pytest.mark.parametrize("expected", [None, 4995.0])
def test_local_peak_without_candidate_differs_from_other_failures(
    expected: float | None,
) -> None:
    options = SpectrumFitOptions(expected_center_mhz=expected)
    with pytest.raises(NoPeakCandidate):
        fit_spectrum(np.arange(5000.0, 5011.0), np.zeros(11), options, local_peak=True)

    # A peak exists here, but five samples cannot support the fit.
    with pytest.raises(AnalysisFailed, match="Fewer than six") as failure:
        fit_spectrum(
            np.arange(4993.0, 4998.0),
            np.array([0.0, 0, 1, 0, 0]),
            SpectrumFitOptions(expected_center_mhz=expected, min_snr=0),
            local_peak=True,
        )
    assert not isinstance(failure.value, NoPeakCandidate)


def test_supplied_neighbours_with_too_few_isolated_samples_fail() -> None:
    freqs = np.arange(11.0)
    observed = np.array([0.0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0])
    peaks = tuple(detect_peaks(freqs, observed, min_snr=0, min_width_samples=0))

    with pytest.raises(AnalysisFailed, match="Fewer than six samples"):
        fit_spectrum(freqs, observed, SpectrumFitOptions(), peaks=peaks)
