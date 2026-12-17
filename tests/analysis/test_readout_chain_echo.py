"""Echo estimates from finite expected readout-chain sums."""

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.linalg import expm
from zcu_tools.analysis import readout_chain_pulsed
from zcu_tools.analysis._readout_chain_model import (
    ReadoutParameters,
    ReadoutSchedule,
    finite_sums,
)
from zcu_tools.analysis.readout_chain import ReadoutChainStatus
from zcu_tools.analysis.readout_chain_stats import ReadoutChainSums


def _exact_sums(
    transitions: NDArray[np.float64], centers: list[complex]
) -> ReadoutChainSums:
    states = len(centers)
    rates = np.array([[0, 0.02, 0.004], [0.12, 0, 0.012], [0.017, 0.16, 0]])
    flips = np.array([[0, 0.006, 0.003], [0.007, 0, 0.007], [0.006, 0.02, 0]])
    rates, flips = rates[:states, :states], flips[:states, :states]
    readout = ReadoutParameters(
        np.array(centers),
        rates - np.diag(rates.sum(1)),
        flips + np.diag(1 - flips.sum(1)),
        0.35,
    )
    initial = np.array([0.85, 0.15] if states == 2 else [0.80, 0.15, 0.05])
    blocks = np.full(len(transitions), 160_000, dtype=np.int64)
    pairs = blocks - 10
    schedule = ReadoutSchedule(transitions, initial, blocks, pairs)
    return ReadoutChainSums(finite_sums(readout, schedule), blocks, pairs)


def _two_state(exchange: NDArray[np.float64]) -> ReadoutChainSums:
    d = np.empty((len(exchange), 2, 2))
    d[:, 0, 1] = d[:, 1, 0] = exchange
    d[:, 0, 0] = d[:, 1, 1] = 1 - exchange
    return _exact_sums(d, [0j, 1 + 0j])


@pytest.mark.parametrize(
    "limits", [(0.0, 1.0), (0.05, 0.85)], ids=["ideal", "imperfect"]
)
def test_exact_two_state_echo_recovers_lifetime_with_saved_ramp(
    limits: tuple[float, float],
) -> None:
    delays = np.linspace(0, 55, 29)
    exchange = 0.5 - 0.5 * np.exp(-delays / 18) * np.cos(2 * np.pi * 0.083 * delays)
    lower, upper = limits
    fit = readout_chain_pulsed.fit_readout_chain_echo(
        delays, _two_state(lower + (upper - lower) * exchange), ramp_mhz=0.083
    )
    assert fit.status == ReadoutChainStatus.TWO_STATE
    assert fit.t2_echo_us.estimate == pytest.approx(18, rel=1e-4)


@pytest.mark.parametrize("center", [1.65 + 0j, 0.5 + 0.85j])
@pytest.mark.parametrize(
    "limits", [(0.0, 1.0), (0.05, 0.85)], ids=["ideal", "imperfect"]
)
def test_three_state_echo_recovers_total_lifetime_and_f(
    center: complex, limits: tuple[float, float]
) -> None:
    delays = np.linspace(0, 55, 29)
    # Each pair has the same relaxation rate; its balance ratio comes from p.
    p = np.array([0.72, 0.24, 0.04])
    q = 0.04 * p / (p[:, None] + p)
    q -= np.diag(q.sum(axis=1))
    mix = np.array([[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]])
    swap = np.eye(3)[[1, 0, 2]]
    half = expm(delays[:, None, None] * q / 2)
    contrast = np.exp(-delays / 18) * np.cos(2 * np.pi * 0.083 * delays)
    lower, upper = limits
    exchange = lower + (upper - lower) * (1 - contrast) / 2
    d = mix @ half @ swap @ half @ mix
    d += (exchange - 0.5)[:, None, None] * (swap - np.eye(3))
    fit = readout_chain_pulsed.fit_readout_chain_echo(
        delays, _exact_sums(d, [0j, 1 + 0j, center]), ramp_mhz=0.083
    )
    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert fit.t2_echo_us.estimate == pytest.approx(18, rel=1e-4)
    assert fit.readout.centers_iq["f"] == pytest.approx(
        (center.real, center.imag), abs=1e-4
    )
    assert fit.plot.curve[-1, 2] == pytest.approx(d[-1, 0, 2], abs=1e-5)


def test_missing_saved_ramp_is_an_input_error() -> None:
    delays = np.arange(4, dtype=float)
    with pytest.raises(ValueError, match="saved.*phase ramp"):
        readout_chain_pulsed.fit_readout_chain_echo(
            delays, _two_state(np.full(4, 0.5)), ramp_mhz=None
        )


@pytest.mark.parametrize("bad_delays", [[0, 1, 2], [0, 1, 1, 2], [-1, 0, 1, 2]])
def test_invalid_echo_sweep_is_rejected(bad_delays: list[float]) -> None:
    with pytest.raises(ValueError, match="echo"):
        readout_chain_pulsed.fit_readout_chain_echo(
            np.array(bad_delays, dtype=float), _two_state(np.full(4, 0.5)), ramp_mhz=0.0
        )


def test_unresolved_decay_returns_finite_error_above_lifetime() -> None:
    delays = np.linspace(0, 55, 29)
    exchange = 0.5 - 0.5 * np.cos(2 * np.pi * 0.083 * delays)
    fit = readout_chain_pulsed.fit_readout_chain_echo(
        delays, _two_state(exchange), ramp_mhz=0.083
    )
    assert 0 < fit.t2_echo_us.estimate < fit.t2_echo_us.stderr < np.inf


def test_wrong_fringe_still_returns_estimate_with_large_residual() -> None:
    delays = np.linspace(0, 55, 29)
    exchange = 0.5 - 0.5 * np.exp(-delays / 18) * np.cos(2 * np.pi * 0.09 * delays)
    fit = readout_chain_pulsed.fit_readout_chain_echo(
        delays, _two_state(exchange), ramp_mhz=0.083
    )
    assert fit.j_per_dof > 5
    assert 0 < fit.t2_echo_us.estimate < np.inf
