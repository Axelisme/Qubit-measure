"""Length Rabi estimates from finite expected readout-chain sums."""

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.readout_chain import ReadoutChainStatus
from zcu_tools.analysis.readout_chain._model import (
    ReadoutParameters,
    ReadoutSchedule,
    finite_sums,
)
from zcu_tools.analysis.readout_chain.pulsed import fit_readout_chain_len_rabi
from zcu_tools.analysis.readout_chain.stats import ReadoutChainSums


def _exact_sums(
    times: NDArray[np.float64],
    f_center: complex | None,
    *,
    ramp_loss_us: float,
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
    # A 4 MHz drive accumulates rotation over the effective pulse length.
    contrast = np.exp(-0.9 * times)
    rotation = np.sin(4 * np.pi * (times - ramp_loss_us)) ** 2
    p = (1 - contrast) / 2 + contrast * rotation
    if imperfect:
        p = 0.05 + 0.8 * p
    d = np.broadcast_to(np.eye(states), (times.size, states, states)).copy()
    d[:, 0, 1] = d[:, 1, 0] = p
    d[:, 0, 0] = d[:, 1, 1] = 1 - p
    initial = np.array([0.85, 0.15] if states == 2 else [0.80, 0.15, 0.05])
    blocks = np.full(times.size, 160_000, dtype=np.int64)
    pairs = blocks - 10
    return ReadoutChainSums(
        finite_sums(readout, ReadoutSchedule(d, initial, blocks, pairs)), blocks, pairs
    )


@pytest.mark.parametrize("f_center", [None, 1.55, 0.5 + 0.8j])
@pytest.mark.parametrize("ramp_loss_us", [0.0, 0.010], ids=["const", "flat_top"])
def test_exact_sweep_recovers_frequency_and_both_ramp_corrected_lengths(
    f_center: complex | None, ramp_loss_us: float
) -> None:
    times = np.linspace(0.03, 0.73, 25)
    fit = fit_readout_chain_len_rabi(
        times, _exact_sums(times, f_center, ramp_loss_us=ramp_loss_us)
    )
    if f_center is None:
        assert fit.status == ReadoutChainStatus.TWO_STATE
    else:
        assert fit.status == ReadoutChainStatus.THREE_STATE
        assert fit.readout.centers_iq["f"] == pytest.approx(
            (f_center.real, f_center.imag), abs=1e-4
        )
    assert fit.rabi_freq_mhz.estimate == pytest.approx(4.0, rel=1e-4)
    assert fit.pi_len_us.estimate == pytest.approx(0.125 + ramp_loss_us, rel=1e-4)
    assert fit.pi2_len_us.estimate == pytest.approx(0.0625 + ramp_loss_us, rel=1e-4)
    for result in (fit.rabi_freq_mhz, fit.pi_len_us, fit.pi2_len_us):
        assert np.isfinite(result.stderr) and result.stderr > 0


def test_imperfect_pulse_recovers_frequency_and_ramp_corrected_lengths() -> None:
    times = np.linspace(0.03, 0.73, 25)
    fit = fit_readout_chain_len_rabi(
        times, _exact_sums(times, None, ramp_loss_us=0.010, imperfect=True)
    )
    assert fit.rabi_freq_mhz.estimate == pytest.approx(4, rel=1e-4)
    assert fit.pi_len_us.estimate == pytest.approx(0.135, rel=1e-4)
    assert fit.pi2_len_us.estimate == pytest.approx(0.0725, rel=1e-4)
    assert fit.j_per_dof < 1


def test_phase_wrap_returns_nonnegative_half_pi_length() -> None:
    times = np.linspace(0.03, 0.73, 25)
    # The principal phase would report -2.5 ns for π/2. The same rotation
    # recurs at 247.5 ns, within the required phase period.
    fit = fit_readout_chain_len_rabi(
        times, _exact_sums(times, None, ramp_loss_us=-0.065)
    )
    assert fit.pi2_len_us.estimate == pytest.approx(0.2475, rel=1e-4)
    assert fit.pi_len_us.estimate == pytest.approx(0.310, rel=1e-4)


@pytest.mark.parametrize("bad_times", [[0, 1, 2], [0, 1, 1, 2], [-0.01, 0, 1, 2]])
def test_invalid_length_sweep_is_rejected(bad_times: list[float]) -> None:
    times = np.linspace(0.03, 0.73, 4)
    with pytest.raises(ValueError, match="length Rabi"):
        fit_readout_chain_len_rabi(
            np.array(bad_times), _exact_sums(times, None, ramp_loss_us=0)
        )
