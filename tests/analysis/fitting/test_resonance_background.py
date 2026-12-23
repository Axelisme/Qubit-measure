"""Joint background fits on scans where the circle fit is a poor starting point."""

import numpy as np
import pytest
from zcu_tools.analysis.fitting.resonance import HangerModel, TransmissionModel

from ._resonance_truth import hanger_truth, transmission_truth


@pytest.mark.parametrize("model", [HangerModel, TransmissionModel])
@pytest.mark.parametrize("fit_bg_phase_curvature", [False, True])
def test_background_fit_recovers_resonance_on_narrow_scan(
    model: type[HangerModel] | type[TransmissionModel], fit_bg_phase_curvature: bool
) -> None:
    freq, Ql, span = 6000.1, 30_000.0, 1.5
    freqs = np.linspace(6000.0 - span / 2, 6000.0 + span / 2, 201)
    curvature = 0.4 if fit_bg_phase_curvature else 0.0
    if model is HangerModel:
        signals = hanger_truth(
            freqs,
            freq=freq,
            Ql=Ql,
            Qc_abs=54_000.0,
            phi=0.2,
            a0=1.0 + 0.3j,
            edelay=0.05,
            bg_amp_slope=0.1,
            bg_phase_curvature=curvature,
        )
    else:
        signals = transmission_truth(
            freqs,
            freq=freq,
            Ql=Ql,
            a0=1.0 + 0.3j,
            edelay=0.05,
            bg_amp_slope=0.1,
            bg_phase_curvature=curvature,
        )
    rng = np.random.default_rng(3)
    signals = signals + 0.002 * (rng.normal(size=201) + 1j * rng.normal(size=201))

    params = model.fit(
        freqs,
        signals,
        fit_bg_amp_slope=True,
        fit_bg_phase_curvature=fit_bg_phase_curvature,
    )

    linewidth = freq / Ql
    np.testing.assert_allclose(params["freq"], freq, rtol=0, atol=0.1 * linewidth)
    np.testing.assert_allclose(params["fwhm"], linewidth, rtol=0.05)


@pytest.mark.parametrize(
    ("freq", "phi", "background", "descending", "edelay"),
    [
        (5997.0, -0.4, (0.01, 0.0), True, None),
        (6003.0, 0.0, (0.01, 0.0), False, 0.05),
        (6003.0, 0.0, (-0.01, 0.001), False, None),
    ],
)
def test_background_fit_recovers_notch_that_the_circle_fit_misplaces(
    freq: float,
    phi: float,
    background: tuple[float, float],
    descending: bool,
    edelay: float | None,
) -> None:
    slope, curvature = background
    # A 1 MHz notch in a sloped 40 MHz scan leaves few points on the circle, and
    # its phase fit starts the joint fit at the far end of the scan.
    freqs = np.linspace(5980.0, 6020.0, 201)
    if descending:
        freqs = freqs[::-1]
    signals = hanger_truth(
        freqs,
        freq=freq,
        Ql=freq,
        Qc_abs=1.5 * freq,
        phi=phi,
        a0=1.0,
        edelay=0.05,
        bg_amp_slope=slope,
        bg_phase_curvature=curvature,
    )
    rng = np.random.default_rng(0)
    signals += 0.005 * (rng.normal(size=201) + 1j * rng.normal(size=201))

    params = HangerModel.fit(
        freqs,
        signals,
        edelay=edelay,
        fit_bg_amp_slope=True,
        fit_bg_phase_curvature=curvature != 0.0,
    )

    np.testing.assert_allclose(params["freq"], freq, rtol=0, atol=0.02)
    np.testing.assert_allclose(params["fwhm"], 1.0, rtol=0.05)


def test_background_fit_recovers_shallow_notch_on_a_steep_amplitude_slope() -> None:
    # The background falls by 47% over the scan, so its low end lies below the notch.
    freqs = np.linspace(5997.17, 6002.83, 201)
    freq, linewidth, span = 5998.274, 0.4, 5.66
    signals = hanger_truth(
        freqs,
        freq=freq,
        Ql=freq / linewidth,
        Qc_abs=3.85 * freq / linewidth,
        phi=0.16,
        a0=1.0 + 0.3j,
        edelay=0.03,
        bg_amp_slope=-0.47 / span,
        bg_phase_curvature=2.74 / span**2,
    )
    rng = np.random.default_rng(1)
    signals += 0.0088 * (rng.normal(size=201) + 1j * rng.normal(size=201))

    params = HangerModel.fit(
        freqs, signals, edelay=0.03, fit_bg_amp_slope=True, fit_bg_phase_curvature=True
    )

    np.testing.assert_allclose(params["freq"], freq, rtol=0, atol=0.04)
    np.testing.assert_allclose(params["fwhm"], linewidth, rtol=0.15)
