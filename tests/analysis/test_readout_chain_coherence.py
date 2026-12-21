"""The public three-state coherence curves are transition probabilities."""

from typing import Literal

import numpy as np
import pytest
from scipy.linalg import expm
from zcu_tools.analysis.readout_chain import ReadoutChainStatus
from zcu_tools.analysis.readout_chain import pulsed as readout_chain_pulsed

from tests.analysis._readout_chain_sums import exact_chain_sums


@pytest.mark.parametrize("experiment", ["ramsey", "echo"])
def test_three_state_coherence_clips_and_normalizes_the_fitted_curve(
    experiment: Literal["ramsey", "echo"],
) -> None:
    delays = np.linspace(0, 26, 29)
    fringe_mhz = 0.083
    # Fast leakage into f with slow coherence decay makes the unbounded
    # probability of staying in g negative near a full flip.
    thermal = np.array([0.6375, 0.2125, 0.15])
    generator = 0.6 * thermal / (thermal[:, None] + thermal)
    generator -= np.diag(generator.sum(axis=1))
    swap = np.eye(3)[[1, 0, 2]]
    mix = (np.eye(3) + swap) / 2
    contrast = np.exp(-delays / 300) * np.cos(2 * np.pi * fringe_mhz * delays)
    if experiment == "ramsey":
        wait = expm(delays[:, None, None] * generator)
        raw = mix @ wait @ mix + (0.5 * contrast)[:, None, None] * (swap - np.eye(3))
    else:
        half = expm(delays[:, None, None] * generator / 2)
        raw = mix @ half @ swap @ half @ mix - (0.5 * contrast)[:, None, None] * (
            swap - np.eye(3)
        )
    probabilities = np.clip(raw, 0, None)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    sums = exact_chain_sums(probabilities, [0j, 1 + 0j, 0.5 + 0.85j])

    if experiment == "ramsey":
        fit = readout_chain_pulsed.fit_readout_chain_ramsey(delays, sums)
    else:
        fit = readout_chain_pulsed.fit_readout_chain_echo(
            delays, sums, ramp_mhz=fringe_mhz
        )

    assert fit.status == ReadoutChainStatus.THREE_STATE
    assert np.all(fit.plot.curve >= 0)
    np.testing.assert_allclose(fit.plot.curve.sum(axis=-1), 1, rtol=0, atol=2e-14)
