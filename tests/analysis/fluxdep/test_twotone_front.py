from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.signal import savgol_filter
from zcu_tools.analysis.fluxdep._twotone_front import whiten_twotone


def _reference_transform(iq: NDArray[np.float32], lag: int) -> NDArray[np.float64]:
    delta = iq[:, lag:] - iq[:, :-lag]
    radius = np.hypot(delta[0], delta[1])
    keep = radius <= 3 * (np.median(radius) / np.float32(0.8326))
    samples = delta[:, keep].astype(np.float64)
    _, axes = np.linalg.eigh(np.cov(samples))
    projected = axes.T @ samples
    mad = np.median(
        np.abs(projected - np.median(projected, axis=1, keepdims=True)), axis=1
    )
    return (axes / np.where(mad > 0, 1.4826 * mad, 1.0)) @ axes.T


@pytest.mark.parametrize(
    "geometry", ["correlated", "isotropic", "real-only", "imag-only"]
)
def test_whitening_matches_covariance_eigenvectors(geometry: str) -> None:
    rng = np.random.default_rng(582)
    draws = rng.normal(size=(2, 6, 241))
    if geometry == "real-only":
        signals = draws[0].astype(np.complex128)
    elif geometry == "imag-only":
        signals = 1j * draws[1]
    else:
        coupling = 0.6 if geometry == "correlated" else 0.0
        signals = draws[0] + 1j * (coupling * draws[0] + draws[1])
    sg_window, median_window = 5, 31
    actual = whiten_twotone(signals, sg_window, median_window)

    raw = signals.astype(np.complex64)
    smoothed = np.stack(
        [
            np.asarray(savgol_filter(part, sg_window, 2, axis=-1), dtype=np.float32)
            for part in (raw.real, raw.imag)
        ]
    )
    half = median_window // 2
    baseline = np.stack(
        [
            np.median(smoothed[..., max(0, i - half) : i + half + 1], axis=-1)
            for i in range(smoothed.shape[-1])
        ],
        axis=-1,
    )
    filtered = smoothed - baseline
    for i, row in enumerate(actual):
        iq = filtered[:, i]
        # Differences remove the fitted background center from both outputs.
        expected = _reference_transform(iq, median_window) @ np.diff(iq)
        np.testing.assert_allclose(
            np.stack((np.diff(row.real), np.diff(row.imag))),
            expected,
            rtol=2e-6,
            atol=2e-6,
        )
