"""Public hanger fitting and raw-IQ reconstruction for the projected method."""

import numpy as np
import pytest
from zcu_tools.analysis.fitting.resonance import HangerModel

from ._resonance_truth import hanger_truth, homophasal_like_grid


def test_uniform_alias_reanchor_preserves_the_raw_iq_model() -> None:
    # Neither an integer grid origin nor an integer number of steps to its midpoint.
    freqs = np.linspace(5571.127, 5595.127, 144)
    center, width, delay = 5584.185, 1.75, 0.247
    prior = 18.1
    observed = hanger_truth(
        freqs,
        freq=center,
        Ql=center / width,
        Qc_abs=6000.0,
        phi=-0.28,
        a0=0.9 - 0.63j,
        edelay=delay,
        bg_amp_slope=0.015,
    )

    fit = HangerModel.fit_projected(freqs, observed, edelay_prior=prior)

    assert fit.params["freq"] == pytest.approx(center, abs=1e-6)
    assert fit.params["fwhm"] == pytest.approx(width, abs=1e-6)
    alias_period = 143 / 24
    assert fit.params["edelay"] == pytest.approx(delay + 3 * alias_period, abs=1e-8)
    assert fit.delay.status == "uniform_alias"
    assert fit.delay.alias_period == pytest.approx(alias_period)
    assert not fit.delay.identifiable
    np.testing.assert_allclose(
        HangerModel.calc_signals(freqs, **fit.params), observed, rtol=1e-8, atol=1e-9
    )


def test_wrong_delay_prior_does_not_pull_the_nonuniform_fit_off_the_pole() -> None:
    center, width, delay = 5549.31, 2.1, 8.13
    freqs = homophasal_like_grid(center, center / width, 13.0, 169)[::-1]
    observed = hanger_truth(
        freqs,
        freq=center,
        Ql=center / width,
        Qc_abs=5000.0,
        phi=0.17,
        a0=0.78 + 0.1j,
        edelay=delay,
        bg_amp_slope=-0.01,
    )

    baseline = HangerModel.fit_projected(freqs, observed)
    fit = HangerModel.fit_projected(freqs, observed, edelay_prior=-20.0)

    assert baseline.delay.identifiable
    assert fit.delay.status == "best_searched_branch"
    assert fit.delay.prior_conflict
    assert not fit.delay.identifiable
    assert fit.params["freq"] == pytest.approx(center, abs=1e-6)
    assert fit.params["fwhm"] == pytest.approx(width, abs=1e-6)
    assert fit.params["edelay"] == pytest.approx(delay, abs=1e-8)
    np.testing.assert_allclose(
        HangerModel.calc_signals(freqs, **fit.params), observed, rtol=1e-8, atol=1e-9
    )


def test_nearly_uniform_grid_retains_resonance_but_not_absolute_delay() -> None:
    rng = np.random.default_rng(781)
    center, width = 6150.03, 0.45
    freqs = np.linspace(6145, 6155, 161) + rng.uniform(-2e-6, 2e-6, 161)
    observed = hanger_truth(
        freqs,
        freq=center,
        Ql=center / width,
        Qc_abs=25000,
        phi=-0.18,
        a0=1.0 + 0.1j,
        edelay=12.2,
        bg_amp_slope=0.045,
    )
    observed += 0.004 * (rng.normal(size=len(freqs)) + 1j * rng.normal(size=len(freqs)))

    fit = HangerModel.fit_projected(freqs, observed, edelay_prior=12.2)

    assert fit.params["freq"] == pytest.approx(center, abs=0.02)
    assert fit.params["fwhm"] == pytest.approx(width, rel=0.08)
    assert fit.delay.status == "ambiguous_searched_branches"
    assert fit.delay.alias_period is None
    assert not fit.delay.identifiable
    predicted = HangerModel.calc_signals(freqs, **fit.params)
    assert np.sqrt(np.mean(np.abs(predicted - observed) ** 2)) < 0.008


def test_sparse_sweep_keeps_the_pole_when_delay_branches_are_close() -> None:
    rng = np.random.default_rng(7)
    center, width, delay = 6150.012, 0.65, 0.62
    freqs = 6150.125 + np.linspace(-0.9, 0.9, 10) + rng.uniform(-0.0005, 0.0005, 10)
    observed = hanger_truth(
        freqs,
        freq=center,
        Ql=center / width,
        Qc_abs=center / width / 0.62,
        phi=0.15,
        a0=1.0 + 0.1j,
        edelay=delay,
        bg_amp_slope=0.015,
    )
    observed += 0.008 * (rng.normal(size=10) + 1j * rng.normal(size=10))

    fit = HangerModel.fit_projected(freqs, observed, edelay_prior=delay)

    assert fit.params["freq"] == pytest.approx(center, abs=0.02)
    assert fit.params["fwhm"] == pytest.approx(width, rel=0.08)
    predicted = HangerModel.calc_signals(freqs, **fit.params)
    assert np.sqrt(np.mean(np.abs(predicted - observed) ** 2)) < 0.016
    assert fit.delay.status == "ambiguous_searched_branches"
    assert not fit.delay.identifiable


def test_missing_grid_points_do_not_identify_an_equivalent_delay() -> None:
    center, width, delay = 6150.126, 0.45, 0.6
    # Samples on a 1/32 MHz lattice, with different numbers of missing points.
    ticks = np.array(
        [-33, -31, -24, -21, -14, -11, -8, -4, -1, 2, 6, 9, 15, 20, 25, 30, 33]
    )
    freqs = 6150.125 + ticks / 32
    observed = hanger_truth(
        freqs,
        freq=center,
        Ql=center / width,
        Qc_abs=center / width / 0.62,
        phi=0.15,
        a0=1.0 + 0.1j,
        edelay=delay,
        bg_amp_slope=0.015,
    )

    fit = HangerModel.fit_projected(freqs, observed, edelay_prior=delay)

    assert fit.params["freq"] == pytest.approx(center, abs=1e-6)
    assert fit.params["fwhm"] == pytest.approx(width, abs=1e-6)
    np.testing.assert_allclose(
        HangerModel.calc_signals(freqs, **fit.params), observed, rtol=1e-8, atol=1e-9
    )
    assert fit.delay.status == "ambiguous_searched_branches"
    assert not fit.delay.identifiable


@pytest.mark.parametrize(
    ("center", "width", "reason"),
    [
        (6150.013, 0.12, "linewidth is undersampled"),
        (6154.9, 0.72, "linewidth extends beyond"),
    ],
)
def test_projected_hanger_rejects_an_unresolved_linewidth(
    center: float,
    width: float,
    reason: str,
) -> None:
    freqs = np.linspace(6145, 6155, 101)
    observed = hanger_truth(
        freqs,
        freq=center,
        Ql=center / width,
        Qc_abs=center / width / 0.6,
        phi=-0.15,
        a0=1.0 + 0.1j,
        edelay=0.87,
        bg_amp_slope=0.04,
    )

    with pytest.raises(ValueError, match=reason):
        HangerModel.fit_projected(freqs, observed)


def test_projected_fit_reports_when_the_background_comparison_does_not_converge() -> (
    None
):
    freqs = np.linspace(6149, 6151, 21)
    center, width = 6150.005, 0.743
    # Deep, rotated notch with a steep envelope: a pole can converge even
    # when the background-only model cannot establish its residual loss.
    observed = hanger_truth(
        freqs,
        freq=center,
        Ql=center / width,
        Qc_abs=center / width / 1.723,
        phi=0.941,
        a0=1.0 + 0.1j,
        edelay=0.6,
        bg_amp_slope=0.572,
    )

    with pytest.raises(ValueError, match="background fit did not converge"):
        HangerModel.fit_projected(freqs, observed, edelay_prior=0.6)


@pytest.mark.parametrize(
    ("overlapping_poles", "reason"),
    [
        (False, "not distinguished from background"),
        (True, "inconsistent with a single pole"),
    ],
)
def test_projected_fit_rejects_iq_without_a_supported_single_pole(
    overlapping_poles: bool,
    reason: str,
) -> None:
    rng = np.random.default_rng(73)
    freqs = np.linspace(6145, 6155, 241)
    x = freqs - 6150
    observed = np.exp((0.03 - 2j * np.pi * 1.1) * x)
    if overlapping_poles:
        observed *= (
            1 - 0.55 / (1 + 2j * (x + 2) / 0.47) - 0.47 / (1 + 2j * (x - 2) / 0.51)
        )
    observed += 0.003 * (rng.normal(size=len(freqs)) + 1j * rng.normal(size=len(freqs)))

    with pytest.raises(ValueError, match=reason):
        HangerModel.fit_projected(freqs, observed)
