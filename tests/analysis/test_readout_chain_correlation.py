import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis import readout_chain_t1
from zcu_tools.analysis.readout_chain_stats import (
    ReadoutChainSums,
    readout_chain_round_sums,
)


def _wait_reads(
    rng: np.random.Generator, cycles: int, angle: float
) -> NDArray[np.float64]:
    blocks = cycles * 8
    state = rng.normal(size=blocks + 2)
    state = state[2:] + 0.7 * state[1:-1] + 0.4 * state[:-2]
    iq = np.column_stack((state, np.zeros(blocks)))
    cos, sin = np.cos(angle), np.sin(angle)
    return (
        (iq @ np.array([[cos, sin], [-sin, cos]]))[:, None, :]
        + rng.normal(loc=0.8, scale=0.35, size=(blocks, 2, 2))
    ).reshape(1, cycles, 16, 2)


def _axis_from_reads(waits: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    pooled = np.zeros((2, 2))
    for reads in waits:
        a, b = reads.reshape(-1, 2, 2).transpose(1, 0, 2)
        covariance = (a - a.mean(axis=0)).T @ (b - b.mean(axis=0))
        pooled += (covariance + covariance.T) / 2
    return np.linalg.eigh(pooled).eigenvectors[:, -1]


def _direct_correlation(reads: NDArray[np.float64], axis: NDArray[np.float64]) -> float:
    averages = (reads.reshape(-1, 2, 2) @ axis).mean(axis=1)
    # Use the full-series mean for both lag-one samples, not two truncated means.
    covariance = np.mean(averages[:-1] * averages[1:]) - averages.mean() ** 2
    return float(covariance / averages.var())


@pytest.mark.parametrize("axis_angle", [None, -0.54])
def test_saved_sums_recover_direct_projected_correlation(
    axis_angle: float | None,
) -> None:
    rng = np.random.default_rng(42)
    waits = [_wait_reads(rng, 13, 0.24), _wait_reads(rng, 51, 0.96)]
    rounds = [readout_chain_round_sums(reads) for reads in waits]
    sums = ReadoutChainSums(
        np.concatenate([r.sums for r in rounds]),
        np.concatenate([r.block_counts for r in rounds]),
        np.concatenate([r.pair_counts for r in rounds]),
    )

    result = readout_chain_t1.readout_chain_correlation(sums, axis_angle=axis_angle)
    axis = (
        _axis_from_reads(waits)
        if axis_angle is None
        else np.array([np.cos(axis_angle), np.sin(axis_angle)])
    )
    projected = np.array([np.cos(result.axis_angle), np.sin(result.axis_angle)])
    assert abs(axis @ projected) == pytest.approx(1.0)
    np.testing.assert_allclose(
        result.r, [_direct_correlation(reads, axis) for reads in waits], atol=1e-13
    )


def test_independent_gaussian_reads_have_no_measurable_lag_correlation() -> None:
    reads = np.random.default_rng(184).normal(size=(3, 4000, 16, 2))
    result = readout_chain_t1.readout_chain_correlation(readout_chain_round_sums(reads))

    np.testing.assert_allclose(result.r, np.zeros(3), atol=0.025)


def test_correlation_is_nan_for_unmeasured_points_or_zero_variance() -> None:
    measured = readout_chain_round_sums(np.full((1, 3, 16, 2), 0.3))
    sums = ReadoutChainSums(
        np.concatenate((measured.sums, np.full_like(measured.sums, np.nan))),
        np.append(measured.block_counts, 0),
        np.append(measured.pair_counts, 0),
    )

    result = readout_chain_t1.readout_chain_correlation(sums)

    assert np.isnan(result.r).all()
