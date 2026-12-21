from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.twotone import detect as twotone_detect
from zcu_tools.analysis.fluxdep.twotone.detect import (
    SignalProcessingParams,
    Source2Params,
    TwoToneDetection,
    TwoToneDetectorParams,
    TwoToneInputs,
    detect_twotone,
)


def _detect_iq(
    signals: NDArray[np.complex128],
    signal: SignalProcessingParams | None = None,
) -> TwoToneDetection:
    # A narrow scan is sufficient for noise-only spectra with no coherent line.
    params = TwoToneDetectorParams(
        signal=signal if signal is not None else SignalProcessingParams(),
        source2=Source2Params(max_slope_mhz_per_trace=0.5),
    )
    return detect_twotone(_inputs(signals), params)


def _inputs(signals: NDArray[np.complex128]) -> TwoToneInputs:
    rows, bins = signals.shape
    return TwoToneInputs(
        FluxPickInputs(
            signals, np.arange(rows, dtype=float), 4 + np.arange(bins) / 1000
        )
    )


def _interior(result: twotone_detect.TwoToneSignal) -> NDArray[np.float32]:
    edge = result.edge_points
    return result.z_magnitude[:, edge:-edge]


def _lag_correlation(magnitude: NDArray[np.float32], lag: int) -> float:
    return float(
        np.corrcoef(magnitude[:, :-lag].ravel(), magnitude[:, lag:].ravel())[0, 1]
    )


def test_correlated_noise_has_white_noise_lag_correlations_after_processing() -> None:
    rng = np.random.default_rng(582)
    draws = rng.normal(size=(2, 48, 701))
    white = draws[0] + 1j * draws[1]
    correlated = white.copy()
    for k in range(2, white.shape[1]):
        correlated[:, k] += 0.85 * correlated[:, k - 1] - 0.2 * correlated[:, k - 2]

    params = TwoToneDetectorParams(
        source2=Source2Params(smoothing_sigma_mhz=0.0),
    )
    white_magnitude = _interior(twotone_detect.twotone_signal(_inputs(white), params))
    correlated_magnitude = _interior(
        twotone_detect.twotone_signal(_inputs(correlated), params)
    )
    # Compare the same public score and SG settings, so SG's own correlation cancels.
    for lag in (1, 2):
        expected = _lag_correlation(white_magnitude, lag)
        assert _lag_correlation(correlated_magnitude, lag) == pytest.approx(
            expected, abs=0.05
        ), f"lag {lag}"


def test_short_periodic_trace_keeps_a_zero_at_the_local_median() -> None:
    # At lag five three residual pairs match exactly, so AR whitening has no
    # scale. A three-bin quadratic SG leaves the samples unchanged.
    periodic = np.tile(np.array([0, 3, 1, 0, 3], dtype=np.complex128), 2)
    signals = np.vstack((periodic, np.full((4, 10), 2 + 3j)))

    result = twotone_detect.twotone_signal(
        _inputs(signals),
        TwoToneDetectorParams(signal=SignalProcessingParams(sg_window_mhz=3.0)),
    )

    assert np.isfinite(result.z_magnitude).all()
    # Bins 2 and 7 are already at their local median. IQ whitening must
    # preserve those zeros even when the residual has a nonzero IQ center.
    np.testing.assert_allclose(result.z_magnitude[0, [2, 7]], 0.0, atol=1e-6)
    assert result.z_magnitude[0, 4] > 0
    assert not result.z_magnitude[1:].any()


@pytest.fixture
def white_noise() -> NDArray[np.complex128]:
    rng = np.random.default_rng(582)
    draws = rng.normal(size=(2, 301, 1001))
    return draws[0] + 1j * draws[1]


@pytest.mark.parametrize("iq_coupling", [0.0, 0.9])
def test_white_noise_magnitude_matches_unit_power_rayleigh(
    white_noise: NDArray[np.complex128], iq_coupling: float
) -> None:
    # Nonzero coupling produces unequal, correlated I/Q axes without
    # adding any along-frequency correlation.
    signals = white_noise
    if iq_coupling:
        signals = white_noise.real + 1j * (
            0.4 * white_noise.imag + iq_coupling * white_noise.real
        )

    magnitude = _interior(
        twotone_detect.twotone_signal(_inputs(signals), TwoToneDetectorParams())
    )

    assert np.median(magnitude) == pytest.approx(math.sqrt(math.log(2.0)), rel=0.02)
    assert np.quantile(magnitude, 0.9) == pytest.approx(
        math.sqrt(math.log(10.0)), rel=0.03
    )


@pytest.mark.parametrize("axis", [1.0, 1.0j], ids=["I-only", "Q-only"])
def test_single_axis_noise_keeps_its_half_normal_magnitude(
    white_noise: NDArray[np.complex128], axis: complex
) -> None:
    signals = (axis * white_noise.real).astype(np.complex128)
    magnitude = _interior(
        twotone_detect.twotone_signal(_inputs(signals), TwoToneDetectorParams())
    )

    # A4 leaves the silent axis unscaled. The active axis has variance 1/2.
    assert np.median(magnitude) == pytest.approx(0.4769, rel=0.03)


def test_one_trace_with_twice_the_noise_does_not_gain_extra_merged_points(
    white_noise: NDArray[np.complex128],
) -> None:
    noisy_trace = white_noise.shape[0] // 2
    louder = white_noise.copy()
    louder[noisy_trace] *= 2

    baseline = _detect_iq(white_noise)
    result = _detect_iq(louder)

    # A per-trace noise estimate makes the score invariant to amplitude scaling.
    edge = result.signal.edge_points
    np.testing.assert_allclose(
        result.signal.z_magnitude[:, edge:-edge],
        baseline.signal.z_magnitude[:, edge:-edge],
        atol=1e-6,
    )
    # The fixture uses row indices as native device values.
    counts = np.bincount(result.points[0].astype(np.int64), minlength=louder.shape[0])
    assert counts[noisy_trace] <= np.median(np.delete(counts, noisy_trace))
