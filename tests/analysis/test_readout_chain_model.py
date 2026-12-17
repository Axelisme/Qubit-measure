from __future__ import annotations

import json
from itertools import product
from math import comb, factorial
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from zcu_tools.analysis import _readout_chain_model as model
from zcu_tools.analysis.readout_chain_stats import (
    READOUT_CHAIN_STATISTICS,
    readout_chain_round_sums,
)


@pytest.mark.parametrize(
    "transition",
    [
        np.array([[0.83, 0.17], [0.29, 0.71]]),
        np.array([[0.70, 0.25, 0.05], [0.15, 0.83, 0.02], [0.07, 0.4, 0.53]]),
    ],
)
def test_gth_stationary_matches_linear_solve(
    transition: NDArray[np.float64],
) -> None:
    n = len(transition)
    equations = (transition - np.eye(n)).T
    equations[-1] = 1
    rhs = np.zeros(n)
    rhs[-1] = 1
    expected = np.linalg.solve(equations, rhs)
    assert_allclose(model.gth_stationary(transition, np.full(n, 1 / n)), expected)


def test_gth_stationary_distinguishes_tiny_edges_from_absent_edges() -> None:
    transition = np.array([[0.8, 0.2, 0], [0.1, 0.9, 1e-18], [0, 1e-18, 1.0]])
    thermal = np.array([0.6, 0.1, 0.3])
    assert_allclose(model.gth_stationary(transition, thermal), [0.2, 0.4, 0.4])

    transition[1, 2] = transition[2, 1] = 0.0
    assert_allclose(model.gth_stationary(transition, thermal), thermal)


@pytest.mark.parametrize("epsilon", [0.4, 0.02, 0.001, 1e-4, 1e-6])
def test_finite_sums_match_a_block_by_block_oracle(epsilon: float) -> None:
    centers = np.array([0.4 + 0.2j, 1.3 - 0.7j])
    flip = np.array(
        [[1 - 0.25 * epsilon, 0.25 * epsilon], [0.75 * epsilon, 1 - 0.75 * epsilon]]
    )
    readout = model.ReadoutParameters(centers, np.zeros((2, 2)), flip, 0.0)
    transitions = np.array([np.eye(2), [[0.91, 0.09], [0.15, 0.85]], np.eye(2)])
    initial = np.array([0.2, 0.8])
    lengths = np.array([8000, 8000, 1], dtype=np.int64)
    rounds = 3
    schedule = model.ReadoutSchedule(
        transitions, initial, rounds * lengths, rounds * (lengths - 1)
    )

    # With no in-window transitions or noise, enumerate the pre-read states.
    # Score their deterministic IQ paths with the acquisition statistic.
    block_paths = _path_statistics(centers, 2)
    pair_paths = _path_statistics(centers, 4)
    pair_paths[..., :4] = pair_paths[..., 20:45] = 0
    block_rewards = np.einsum("ij,ijf->if", flip, block_paths)
    distribution = initial
    expected = np.zeros((len(lengths), READOUT_CHAIN_STATISTICS))
    for i, (drive, length) in enumerate(zip(transitions, lengths, strict=True)):
        next_read_pair = flip @ drive
        pair_rewards = np.einsum(
            "ij,jk,kl,ijklf->if", flip, next_read_pair, flip, pair_paths
        )
        block_transition = drive @ flip @ flip
        for block in range(length):
            before_read = distribution @ drive
            expected[i] += before_read @ block_rewards
            if block + 1 < length:
                expected[i] += before_read @ pair_rewards
            distribution = distribution @ block_transition

    # Compare all 49 columns at once, including antisymmetric I/Q components
    # that can be numerically near zero.
    expected *= rounds
    sums = model.finite_sums(readout, schedule)
    rel = np.linalg.norm(sums - expected, axis=1) / np.linalg.norm(expected, axis=1)
    assert np.max(rel) <= 1e-11


def _path_statistics(
    centers: NDArray[np.complex128], reads_per_path: int
) -> NDArray[np.float64]:
    states = len(centers)
    paths = np.array(list(product(range(states), repeat=reads_per_path)))
    values = centers[paths]
    # Zero padding contributes no block statistic or adjacent product.
    reads = np.zeros((len(paths), 1, 16, 2))
    reads[:, 0, :reads_per_path, 0] = values.real
    reads[:, 0, :reads_per_path, 1] = values.imag
    return readout_chain_round_sums(reads).sums.reshape(
        (*(states,) * reads_per_path, READOUT_CHAIN_STATISTICS)
    )


@pytest.mark.parametrize(
    ("blocks", "pairs", "message"),
    [
        ([6, 6], [6, 6], r"blocks > pairs"),
        ([6, 6], [3, 4], "same rounds"),
        ([6, 5], [4, 3], "whole blocks"),
    ],
)
def test_finite_sums_reject_inconsistent_counts(
    blocks: list[int], pairs: list[int], message: str
) -> None:
    readout = model.ReadoutParameters(
        np.array([0j, 1 + 0j]), np.zeros((2, 2)), np.eye(2), 0.0
    )
    schedule = model.ReadoutSchedule(
        np.stack((np.eye(2), np.eye(2))),
        np.array([0.6, 0.4]),
        np.array(blocks, dtype=np.int64),
        np.array(pairs, dtype=np.int64),
    )
    with pytest.raises(ValueError, match=message):
        model.finite_sums(readout, schedule)


class _ReferenceCase(TypedDict):
    centers: list[list[float]]
    generator: list[list[float]]
    flip: list[list[float]]
    noise_power: float
    between_pairs: list[list[list[float]]]
    initial: list[float]
    length: int
    rounds: int
    sums: list[list[float]]


@pytest.mark.parametrize(
    "case", ["two_mixing", "two_weak", "three_mixing", "three_weak"]
)
def test_finite_sums_match_all_prototype_statistics(case: str) -> None:
    fixture = Path(__file__).parent / "readout_chain_model_data" / "finite_sums.json"
    with fixture.open(encoding="utf-8") as stream:
        references: dict[str, _ReferenceCase] = json.load(stream)
    reference = references[case]
    centers = np.array(reference["centers"])
    readout = model.ReadoutParameters(
        centers[:, 0] + 1j * centers[:, 1],
        np.array(reference["generator"]),
        np.array(reference["flip"]),
        reference["noise_power"],
    )
    between_pairs = np.array(reference["between_pairs"])
    rounds, length = reference["rounds"], reference["length"]
    schedule = model.ReadoutSchedule(
        between_pairs,
        np.array(reference["initial"]),
        np.full(len(between_pairs), rounds * length, dtype=np.int64),
        np.full(len(between_pairs), rounds * (length - 1), dtype=np.int64),
    )
    assert_allclose(
        model.finite_sums(readout, schedule), reference["sums"], rtol=1e-10, atol=0
    )


@pytest.mark.parametrize("states", [2, 3])
def test_finite_sums_jacobian_matches_centered_differences(states: int) -> None:
    rng = np.random.default_rng(424 + states)
    uniform = np.full(states, 1 / states)
    rates = 0.11 * rng.random((states, states))
    generator = rates - np.diag(rates.sum(axis=1))
    flip = 0.83 * np.eye(states) + 0.17 * uniform
    readout = model.ReadoutParameters(
        rng.normal(size=states) + 1j * rng.normal(size=states), generator, flip, 0.15
    )
    initial = np.array([0.65, 0.25, 0.1])[:states]
    initial = initial / initial.sum()
    between_pairs = np.array([0.9, 0.7, 0.5])[:, None, None] * np.eye(states)
    between_pairs += np.array([0.1, 0.3, 0.5])[:, None, None] * uniform
    lengths = np.array([17, 32, 1])
    schedule = model.ReadoutSchedule(
        between_pairs, initial, 2 * lengths, 2 * (lengths - 1)
    )

    # Perturb each kind of input separately, including the middle point's
    # transition so that the last point observes propagation of its derivative.
    parameters = 6
    d_centers = np.zeros((parameters, states), dtype=complex)
    d_generator = np.zeros((parameters, states, states))
    d_flip = np.zeros_like(d_generator)
    d_noise = np.zeros(parameters)
    d_between_pairs = np.zeros((parameters, *between_pairs.shape))
    d_initial = np.zeros((parameters, states))
    d_centers[0] = rng.normal(size=states) + 1j * rng.normal(size=states)
    d_generator[1, 0, :2] = [-1, 1]
    d_flip[2, 1, :2] = [1, -1]
    d_noise[3] = 1
    d_between_pairs[4, 1, 1, :2] = [1, -1]
    d_initial[5, :2] = [-1, 1]
    directions = model.ReadoutChainDirections(
        d_centers, d_generator, d_flip, d_noise, d_between_pairs, d_initial
    )
    actual = model.finite_sums_jacobian(readout, schedule, directions)
    baseline = model.finite_sums(readout, schedule)

    assert_allclose(actual.sums, baseline, rtol=1e-13, atol=0)
    for column in range(parameters):
        # Extrapolate central differences to cancel the quadratic step error
        # without subtracting nearly identical sums at a much smaller step.
        wide = _centered_difference(readout, schedule, directions, column, 2e-4)
        narrow = _centered_difference(readout, schedule, directions, column, 1e-4)
        expected = (4 * narrow - wide) / 3
        observed = actual.jacobian[:, :, column]
        assert np.linalg.norm(observed - expected) <= 1e-6 * np.linalg.norm(expected)
        assert_allclose(observed, expected, rtol=1e-6, atol=2e-8)


def _centered_difference(
    readout: model.ReadoutParameters,
    schedule: model.ReadoutSchedule,
    directions: model.ReadoutChainDirections,
    column: int,
    step: float,
) -> NDArray[np.float64]:
    plus = _perturbed_sums(readout, schedule, directions, column, step)
    minus = _perturbed_sums(readout, schedule, directions, column, -step)
    return (plus - minus) / (2 * step)


@pytest.mark.parametrize(
    ("states", "blocks", "between_pairs"),
    [
        pytest.param(2, 2, np.eye(2), id="two-state-zero-wait-two-blocks"),
        pytest.param(2, 3, np.eye(2), id="two-state-zero-wait-three-blocks"),
        pytest.param(2, 5, np.eye(2), id="two-state-zero-wait-five-blocks"),
        pytest.param(
            2, 5, np.array([[0.66, 0.34], [0.05, 0.95]]), id="two-state-positive-wait"
        ),
        pytest.param(
            3,
            4,
            np.array([[0.66, 0.29, 0.05], [0.08, 0.91, 0.01], [0.15, 0.25, 0.60]]),
            id="three-state-positive-wait",
        ),
    ],
)
def test_finite_covariance_matches_enumerated_paths(
    states: int, blocks: int, between_pairs: NDArray[np.float64]
) -> None:
    if states == 2:
        centers = np.array([0.4 + 0.2j, 1.3 - 0.7j])
        flip = np.array([[0.86, 0.14], [0.22, 0.78]])
        initial = np.array([0.3, 0.7])
    else:
        centers = np.array([0.4 + 0.2j, 1.3 - 0.7j, -0.2 + 0.9j])
        flip = np.array([[0.86, 0.12, 0.02], [0.22, 0.71, 0.07], [0.09, 0.18, 0.73]])
        initial = np.array([0.3, 0.5, 0.2])
    readout = model.ReadoutParameters(centers, np.zeros((states, states)), flip, 0.0)

    # Enumerate the states at the IQ samples. The first wait precedes the
    # first read; subsequent waits follow the flip after each block.
    paths = np.array(list(product(range(states), repeat=2 * blocks)))
    first, second = paths[:, ::2], paths[:, 1::2]
    mass = (initial @ between_pairs)[first[:, 0]]
    mass *= np.prod(flip[first, second], axis=1)
    mass *= np.prod((flip @ between_pairs)[second[:, :-1], first[:, 1:]], axis=1)
    scores = _path_statistics(centers, 2 * blocks).reshape(len(paths), -1)
    centered = scores - mass @ scores
    expected = centered.T @ (mass[:, None] * centered)

    actual = model.finite_covariance(readout, between_pairs, initial, blocks)
    assert_allclose(actual, expected, rtol=1e-12, atol=2e-13)


def test_long_run_covariance_counts_both_ways_adjacent_pairs_overlap() -> None:
    # Identical centers leave independent read values even though the state mixes.
    center = 0.4 + 0.8j
    noise = 0.7
    readout = model.ReadoutParameters(
        np.full(2, center), np.zeros((2, 2)), np.eye(2), noise
    )
    cov = model.long_run_covariances(readout, np.full((1, 2, 2), 0.5))
    assert cov.shape == (1, 49, 49)
    assert_allclose(cov[0], cov[0].T, atol=1e-13)

    # Re(z1), Re(u conjugate(u_next)), Re(u^4), where u = (z1 + z2) / 2.
    # The paired statistic shares one block at lag one in either direction.
    v = noise / 4
    assert_allclose(cov[0, 4, 4], 2 * v**2 + 4 * v * abs(center) ** 2, rtol=1e-12)
    assert_allclose(cov[0, 36, 4], 2 * v * center.real, rtol=1e-12)
    assert_allclose(cov[0, 36, 36], noise / 2, rtol=1e-12)
    # Centered complex Gaussian powers are orthogonal; the real part takes
    # half of the resulting complex variance.
    fourth_power_variance = 0.5 * sum(
        comb(4, k) ** 2 * abs(center) ** (8 - 2 * k) * factorial(k) * (noise / 2) ** k
        for k in range(1, 5)
    )
    assert_allclose(cov[0, 2, 2], fourth_power_variance, rtol=1e-12)


def test_finite_covariance_includes_static_gaussian_noise_and_round_mixture() -> None:
    centers = np.array([0.4 + 0.2j, 1.3 - 0.7j], dtype=np.complex128)
    initial = np.array([0.7, 0.3])
    blocks, noise = 23, 0.5
    readout = model.ReadoutParameters(centers, np.zeros((2, 2)), np.eye(2), noise)
    actual = model.finite_covariance(readout, np.eye(2), initial, blocks)

    # The latent state stays fixed for the round. For Re(z1) and
    # Re(u_i conj(u_{i+1})), condition first on that state; u is the block mean.
    v = noise / 4  # per-axis variance of u given the state
    pairs = blocks - 1
    power = initial @ abs(centers) ** 2
    cross = 2 * pairs * v * (initial @ centers.real)
    within = np.array(
        [
            [blocks * noise / 2, cross],
            [cross, pairs * (2 * v**2 + 2 * v * power) + 2 * (pairs - 1) * v * power],
        ]
    )
    conditional_means = np.stack((blocks * centers.real, pairs * abs(centers) ** 2))
    difference = conditional_means[:, 1] - conditional_means[:, 0]
    between = np.prod(initial) * np.outer(difference, difference)
    first_and_pair = np.ix_([36, 4], [36, 4])
    assert_allclose(actual[first_and_pair], within + between, rtol=1e-12)

    # The fourth power of u uses Gaussian moments up to order eight.
    variance = 0.5 * sum(
        comb(4, k) ** 2 * abs(centers) ** (8 - 2 * k) * factorial(k) * (noise / 2) ** k
        for k in range(1, 5)
    )
    fourth = np.real(centers**4)
    expected = blocks * (initial @ variance) + (
        np.prod(initial) * (blocks * (fourth[1] - fourth[0])) ** 2
    )
    assert_allclose(actual[2, 2], expected, rtol=1e-12)


def test_finite_covariance_preserves_in_phase_noise_with_large_offset() -> None:
    readout = model.ReadoutParameters(
        np.array([complex(2**19, -1), complex(2**19, 1)], dtype=np.complex128),
        np.zeros((2, 2)),
        np.array([[0.75, 0.25], [0.25, 0.75]]),
        1.0,
    )
    blocks = 8000
    covariance = model.finite_covariance(
        readout, np.eye(2), np.array([0.5, 0.5]), blocks
    )

    # The two states have the same I center. The only I variance in the sum
    # of first reads is independent Gaussian noise, 1/2 per block.
    assert_allclose(covariance[36, 36], blocks / 2, rtol=1e-10, atol=0)


def test_finite_covariance_per_block_approaches_long_run_when_mixed() -> None:
    readout = model.ReadoutParameters(
        np.array([0.4 + 0.2j, 1.3 - 0.7j]),
        np.array([[-0.03, 0.03], [0.11, -0.11]]),
        np.array([[0.91, 0.09], [0.16, 0.84]]),
        0.5,
    )
    initial = np.array([0.2, 0.8])  # deliberately not stationary
    stationary = model.long_run_covariances(readout, np.eye(2)[None])[0]
    shorter, longer = (1024, 16384)
    early = model.finite_covariance(readout, np.eye(2), initial, shorter) / shorter
    late = model.finite_covariance(readout, np.eye(2), initial, longer) / longer

    scale = np.sqrt(np.diag(stationary))
    normalization = np.outer(scale, scale)
    early_error = np.max(np.abs(early - stationary) / normalization)
    late_error = np.max(np.abs(late - stationary) / normalization)
    assert late_error < early_error / 8
    assert late_error < 5e-4


def test_long_run_covariance_includes_the_slow_chain_tail() -> None:
    readout = model.ReadoutParameters(
        np.array([0j, 1 + 0j]), np.zeros((2, 2)), np.eye(2), 0.0
    )
    eps = np.array([0.32, 1e-12])
    p = 0.25
    up, down = p * eps, (1 - p) * eps
    transitions = np.array([[1 - up, up], [down, 1 - down]]).transpose(2, 0, 1)

    # Both reads show the latent state exactly. Cov(S_i, S_(i+h)) equals
    # p(1-p)(1-eps)^h; summing over both directions gives the inflation below.
    cov = model.long_run_covariances(readout, transitions)
    assert_allclose(cov[:, 36, 36], p * (1 - p) * (2 / eps - 1), rtol=1e-12)

    transitions[1] = np.eye(2)
    with pytest.raises(ValueError, match="point 1.*no unique stationary distribution"):
        model.long_run_covariances(readout, transitions)


def _perturbed_sums(
    readout: model.ReadoutParameters,
    schedule: model.ReadoutSchedule,
    directions: model.ReadoutChainDirections,
    column: int,
    step: float,
) -> NDArray[np.float64]:
    return model.finite_sums(
        model.ReadoutParameters(
            readout.centers + step * directions.centers[column],
            readout.generator + step * directions.generator[column],
            readout.flip + step * directions.flip[column],
            readout.noise_power + float(step * directions.noise_power[column]),
        ),
        model.ReadoutSchedule(
            schedule.between_pairs + step * directions.between_pairs[column],
            schedule.initial + step * directions.initial[column],
            schedule.block_counts,
            schedule.pair_counts,
        ),
    )
