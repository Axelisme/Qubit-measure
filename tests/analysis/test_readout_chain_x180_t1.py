"""X180 T1 recovery from finite expected readout-chain sums."""

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.linalg import expm
from zcu_tools.analysis.readout_chain import ReadoutChainStatus
from zcu_tools.analysis.readout_chain import pulsed as readout_chain_pulsed
from zcu_tools.analysis.readout_chain._model import (
    ReadoutParameters,
    ReadoutSchedule,
    finite_sums,
)
from zcu_tools.analysis.readout_chain.stats import ReadoutChainSums


def _exact_sums(
    waits: NDArray[np.float64],
    flip: float,
    *,
    f_center: complex | None = None,
    leakage: float = 0,
) -> ReadoutChainSums:
    centers = np.array([0, 1] if f_center is None else [0, 1, f_center], complex)
    states = centers.size
    p = np.array([0.85, 0.15, 0.05][:states])
    p /= p.sum()
    # Detailed balance with the same rate from g and e to f. X180 changes only
    # the g:e difference, which decays in 47 µs even though f decays more slowly.
    mixing = np.full((states, states), 1 / 120)
    mixing[0, 1] = mixing[1, 0] = (1 / 47 - p[2:].sum() / 120) / p[:2].sum()
    q = mixing * p
    relaxation = np.asarray(expm(waits[:, None, None] * (q - np.diag(q.sum(1)))))
    pulse = np.eye(states)
    pulse[:2, :2] = [[1 - flip, flip], [flip, 1 - flip]]
    if states == 3:
        pulse[0, 1:] = [flip - leakage, leakage]
    rate = np.array([[0, 0.02, 0.004], [0.12, 0, 0.012], [0.017, 0.16, 0]])
    read_flip = np.array([[0, 0.006, 0.003], [0.007, 0, 0.007], [0.006, 0.02, 0]])
    rate, read_flip = rate[:states, :states], read_flip[:states, :states]
    readout = ReadoutParameters(
        centers,
        rate - np.diag(rate.sum(1)),
        read_flip + np.diag(1 - read_flip.sum(1)),
        0.35,
    )
    blocks = np.full(waits.size, 160_000, dtype=np.int64)
    pairs = blocks - 10
    schedule = ReadoutSchedule(pulse @ relaxation, p, blocks, pairs)
    return ReadoutChainSums(finite_sums(readout, schedule), blocks, pairs)


@pytest.mark.parametrize("flip", [0.74, 1.0])
def test_two_state_lifetime_is_independent_of_flip_probability(flip: float) -> None:
    waits = np.linspace(0, 235, 25)
    fit = readout_chain_pulsed.fit_readout_chain_x180_t1(
        waits, _exact_sums(waits, flip)
    )
    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert fit.t1_us.estimate == pytest.approx(47, rel=1e-4)
    assert fit.flip_probability.estimate == pytest.approx(flip, abs=1e-4)
    assert fit.t1_us.stderr > 0
    assert fit.flip_probability.stderr > 0
    assert fit.leakage_to_f is None


@pytest.mark.parametrize(("f_center", "start"), [(1.55, 0.0), (0.5 + 0.8j, 0.08)])
def test_three_state_decay_sampling_reports_the_driven_mode(
    f_center: complex, start: float
) -> None:
    waits = -47 * np.log(np.linspace(np.exp(-start), np.exp(-5), 25))
    fit = readout_chain_pulsed.fit_readout_chain_x180_t1(
        waits, _exact_sums(waits, 0.74, f_center=f_center)
    )
    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert fit.readout.centers_iq["f"] == pytest.approx(
        (f_center.real, f_center.imag), abs=1e-4
    )
    assert fit.readout.centers_iq["g"] == pytest.approx((0, 0), abs=1e-4)
    assert fit.t1_us.estimate == pytest.approx(47, rel=1e-4)
    assert fit.flip_probability.estimate == pytest.approx(0.74, abs=1e-4)
    assert fit.t1_us.stderr > 0
    assert fit.flip_probability.stderr > 0
    if start == 0:
        assert fit.leakage_to_f is not None
        assert fit.leakage_to_f.estimate == pytest.approx(0, abs=1e-5)
        assert fit.leakage_to_f.stderr > 0
    else:
        assert fit.leakage_to_f is None


def test_zero_wait_leakage_reports_measured_value_and_marginal_error() -> None:
    waits = np.linspace(0, 235, 25)
    fit = readout_chain_pulsed.fit_readout_chain_x180_t1(
        waits, _exact_sums(waits, 0.74, f_center=0.5 + 0.8j, leakage=0.04)
    )
    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert fit.leakage_to_f is not None
    assert fit.leakage_to_f.estimate == pytest.approx(0.04, abs=1e-5)
    assert fit.leakage_to_f.stderr > fit.plot.stderr[0, 2]


def test_unresolved_decay_reports_finite_uncertainty_larger_than_t1() -> None:
    waits = np.linspace(0, 0.05, 17)
    fit = readout_chain_pulsed.fit_readout_chain_x180_t1(
        waits, _exact_sums(waits, 0.74)
    )
    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert np.isfinite(fit.t1_us.stderr)
    assert fit.t1_us.stderr > fit.t1_us.estimate > 0


def test_nonexponential_relaxation_reports_a_large_residual() -> None:
    waits = np.linspace(0, 235, 25)
    effective_waits = waits**2 / waits[-1]
    fit = readout_chain_pulsed.fit_readout_chain_x180_t1(
        waits, _exact_sums(effective_waits, 0.74)
    )
    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert fit.j_per_dof > 5
    assert np.isfinite(fit.t1_us.estimate) and fit.t1_us.estimate > 0


@pytest.mark.parametrize(
    ("waits", "message"),
    [
        ([0, 1, 2], "at least four"),
        ([-1, 0, 1, 2], "nonnegative"),
        ([0, 1, 1, 2], "strictly increasing"),
        ([0, 1, np.nan, 2], "finite"),
    ],
)
def test_invalid_delays_raise_value_error(waits: list[float], message: str) -> None:
    sums = _exact_sums(np.arange(4, dtype=float), 0.74)
    with pytest.raises(ValueError, match=message):
        readout_chain_pulsed.fit_readout_chain_x180_t1(
            np.array(waits, dtype=float), sums
        )
