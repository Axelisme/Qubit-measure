"""Ramsey estimates from finite expected readout-chain sums."""

import numpy as np
import pytest
from scipy.linalg import expm
from zcu_tools.analysis.readout_chain import ReadoutChainStatus
from zcu_tools.analysis.readout_chain import pulsed as readout_chain_pulsed

from tests.analysis._readout_chain_sums import exact_chain_sums, two_state_chain_sums


@pytest.mark.parametrize(
    "limits", [(0.0, 1.0), (0.05, 0.85)], ids=["ideal", "imperfect"]
)
def test_exact_two_state_ramsey_recovers_lifetime_and_positive_fringe(
    limits: tuple[float, float],
) -> None:
    delays = np.linspace(0, 50, 29)
    exchange = 0.5 + 0.5 * np.exp(-delays / 18) * np.cos(
        2 * np.pi * 0.083 * delays + 0.3
    )
    lower, upper = limits
    fit = readout_chain_pulsed.fit_readout_chain_ramsey(
        delays, two_state_chain_sums(lower + (upper - lower) * exchange)
    )
    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert fit.t2_star_us.estimate == pytest.approx(18, rel=1e-4)
    assert fit.fringe_mhz.estimate == pytest.approx(0.083, rel=1e-4)


@pytest.mark.parametrize(
    ("center", "phase"), [(1.65 + 0j, np.pi - 0.003), (0.5 + 0.85j, -np.pi + 0.003)]
)
@pytest.mark.parametrize(
    "limits", [(0.0, 1.0), (0.05, 0.85)], ids=["ideal", "imperfect"]
)
def test_three_state_wait_recovers_lifetime_and_fringe_across_phase_seam(
    center: complex,
    phase: float,
    limits: tuple[float, float],
) -> None:
    delays = np.linspace(0, 50, 29)
    # Each pair has the same relaxation rate; its balance ratio comes from p.
    p = np.array([0.72, 0.24, 0.04])
    q = 0.04 * p / (p[:, None] + p)
    q -= np.diag(q.sum(axis=1))
    mix = np.array([[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]])
    contrast = np.exp(-delays / 18) * np.cos(2 * np.pi * 0.083 * delays + phase)
    correction = np.array([[-1, 1, 0], [1, -1, 0], [0, 0, 0]])
    lower, upper = limits
    exchange = lower + (upper - lower) * (1 + contrast) / 2
    wait = np.asarray(expm(delays[:, None, None] * q), dtype=np.float64)
    d = mix @ wait @ mix
    d += (exchange - 0.5)[:, None, None] * correction
    fit = readout_chain_pulsed.fit_readout_chain_ramsey(
        delays, exact_chain_sums(d, [0j, 1 + 0j, center])
    )
    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert fit.t2_star_us.estimate == pytest.approx(18, rel=1e-4)
    assert fit.readout.centers_iq["f"] == pytest.approx(
        (center.real, center.imag), abs=1e-4
    )
    assert fit.fringe_mhz.estimate == pytest.approx(0.083, rel=1e-4)
    assert fit.plot.curve[-1, 2] == pytest.approx(d[-1, 0, 2], abs=1e-5)


def test_no_resolved_envelope_decay_returns_finite_error_above_lifetime() -> None:
    delays = np.linspace(0, 50, 29)
    exchange = 0.5 + 0.5 * np.cos(2 * np.pi * 0.083 * delays + 0.3)
    fit = readout_chain_pulsed.fit_readout_chain_ramsey(
        delays, two_state_chain_sums(exchange)
    )
    assert 0 < fit.t2_star_us.estimate < fit.t2_star_us.stderr < np.inf
    assert fit.fringe_mhz.estimate == pytest.approx(0.083, rel=1e-4)


def test_fringe_model_mismatch_still_returns_estimates_with_large_residual() -> None:
    delays = np.linspace(0, 50, 29)
    # Two resolved fringe frequencies cannot be absorbed by free limits.
    exchange = 0.5 + 0.2 * np.exp(-delays / 18) * (
        np.cos(2 * np.pi * 0.083 * delays + 0.3) + np.cos(2 * np.pi * 0.16 * delays)
    )
    fit = readout_chain_pulsed.fit_readout_chain_ramsey(
        delays, two_state_chain_sums(exchange)
    )
    assert fit.j_per_dof > 5
    assert 0 < fit.t2_star_us.estimate < np.inf
    assert 0 < fit.fringe_mhz.estimate < np.inf


@pytest.mark.parametrize("bad_delays", [[0, 1, 2], [0, 1, 1, 2], [-1, 0, 1, 2]])
def test_invalid_ramsey_sweep_is_rejected(bad_delays: list[float]) -> None:
    with pytest.raises(ValueError, match="Ramsey"):
        readout_chain_pulsed.fit_readout_chain_ramsey(
            np.array(bad_delays), two_state_chain_sums(np.full(4, 0.5))
        )
