"""Amplitude Rabi estimates from finite expected readout-chain sums."""

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.readout_chain import ReadoutChainStatus
from zcu_tools.analysis.readout_chain._model import (
    ReadoutParameters,
    ReadoutSchedule,
    finite_sums,
)
from zcu_tools.analysis.readout_chain.pulsed import fit_readout_chain_amp_rabi
from zcu_tools.analysis.readout_chain.stats import ReadoutChainSums


def _exact_rabi(
    gains: NDArray[np.float64],
    f_center: complex | None,
    *,
    mismatched: bool = False,
    imperfect: bool = False,
) -> ReadoutChainSums:
    centers = np.array([0, 1] if f_center is None else [0, 1, f_center], complex)
    states = centers.size
    rate = np.array([[0, 0.02, 0.004], [0.12, 0, 0.012], [0.017, 0.16, 0]])
    flip = np.array([[0, 0.006, 0.003], [0.007, 0, 0.007], [0.006, 0.02, 0]])
    rate, flip = rate[:states, :states], flip[:states, :states]
    readout = ReadoutParameters(
        centers, rate - np.diag(rate.sum(1)), flip + np.diag(1 - flip.sum(1)), 0.35
    )
    p = np.sin(np.pi * gains / (2 * 0.66)) ** 2
    if imperfect:
        p = 0.05 + 0.8 * p
    if mismatched:
        p = 0.1 + 0.8 * p**2
    d = np.broadcast_to(np.eye(states), (gains.size, states, states)).copy()
    d[:, 0, 1] = d[:, 1, 0] = p
    d[:, 0, 0] = d[:, 1, 1] = 1 - p
    initial = np.array([0.85, 0.15] if states == 2 else [0.80, 0.15, 0.05])
    blocks = np.full(gains.size, 160_000, dtype=np.int64)
    pairs = blocks - 10
    return ReadoutChainSums(
        finite_sums(readout, ReadoutSchedule(d, initial, blocks, pairs)), blocks, pairs
    )


@pytest.mark.parametrize("start", [0.0, -0.3])
def test_exact_two_state_sweep_returns_pi_gain_even_with_negative_gain(
    start: float,
) -> None:
    gains = np.linspace(start, 1, 25)
    fit = fit_readout_chain_amp_rabi(gains, _exact_rabi(gains, None))
    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert fit.f_visibility is None
    assert fit.pi_gain.estimate == pytest.approx(0.66, rel=1e-4)
    assert fit.pi2_gain.estimate == pytest.approx(0.33, rel=1e-4)
    assert fit.pi2_gain.stderr == pytest.approx(fit.pi_gain.stderr / 2)


@pytest.mark.parametrize("f_center", [1.55, 0.5 + 0.8j])
def test_exact_three_state_sweep_identifies_the_undriven_state(
    f_center: complex,
) -> None:
    gains = np.linspace(-0.3, 1, 25)
    fit = fit_readout_chain_amp_rabi(gains, _exact_rabi(gains, f_center))
    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert fit.readout.centers_iq["f"] == pytest.approx(
        (f_center.real, f_center.imag), abs=1e-4
    )
    assert fit.pi_gain.estimate == pytest.approx(0.66, rel=1e-4)
    assert fit.pi2_gain.estimate == pytest.approx(0.33, rel=1e-4)
    assert fit.plot.probabilities.shape == (gains.size, 3)
    assert fit.plot.curve.shape == (241, 3)
    np.testing.assert_allclose(fit.plot.curve[:, 2], 0)


def test_imperfect_pulse_recovers_pi_gain() -> None:
    gains = np.linspace(-0.3, 1, 25)
    fit = fit_readout_chain_amp_rabi(gains, _exact_rabi(gains, None, imperfect=True))
    assert fit.pi_gain.estimate == pytest.approx(0.66, rel=1e-4)
    assert fit.j_per_dof < 1


def test_mismatched_curve_returns_estimates_but_large_residual() -> None:
    gains = np.linspace(-0.3, 1, 25)
    fit = fit_readout_chain_amp_rabi(gains, _exact_rabi(gains, None, mismatched=True))
    assert fit.j_per_dof > 5
    assert np.isfinite(fit.pi_gain.estimate) and fit.pi_gain.estimate > 0


@pytest.mark.parametrize(
    "bad_gains",
    [[0, 1, 2], [0, 1, 1, 2], [0, 1, 3, 2], [0, 1, 2, np.nan], [0, 1, 2, 3, 4]],
)
def test_invalid_gain_sweep_is_rejected(bad_gains: list[float]) -> None:
    good = np.linspace(0, 1, 4)
    with pytest.raises(ValueError, match="sweep|sums"):
        fit_readout_chain_amp_rabi(np.array(bad_gains), _exact_rabi(good, None))
