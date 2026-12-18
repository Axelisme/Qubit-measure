"""Synthetic readout-chain sums from prescribed transition probabilities."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis._readout_chain_model import (
    ReadoutParameters,
    ReadoutSchedule,
    finite_sums,
)
from zcu_tools.analysis.readout_chain_stats import ReadoutChainSums


def exact_chain_sums(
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


def two_state_chain_sums(exchange: NDArray[np.float64]) -> ReadoutChainSums:
    d = np.empty((len(exchange), 2, 2))
    d[:, 0, 1] = d[:, 1, 0] = exchange
    d[:, 0, 0] = d[:, 1, 1] = 1 - exchange
    return exact_chain_sums(d, [0j, 1 + 0j])
