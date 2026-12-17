"""Public contracts for five-read tuning sums, scores and sweep selection."""

from itertools import combinations
from math import log
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.readout_tuning import (
    analyze_readout_tuning,
    analyze_readout_tuning_map,
    readout_tuning_sums,
    score_readout_tuning,
)


def test_five_read_sums_preserve_layout_and_add_across_blocks() -> None:
    first_block = np.arange(1.0, 11.0).reshape(5, 2)
    iq = np.stack([first_block, 2 * first_block])
    total = readout_tuning_sums(iq)

    # The second block doubles the first block's IQ and quadruples its products.
    own_products = np.array(
        [[1, 2, 4], [9, 12, 16], [25, 30, 36], [49, 56, 64], [81, 90, 100]]
    )
    cross_products = np.array(
        [
            [3, 5, 8],
            [5, 8, 12],
            [7, 11, 16],
            [9, 14, 20],
            [15, 19, 24],
            [21, 26, 32],
            [27, 33, 40],
            [35, 41, 48],
            [45, 52, 60],
            [63, 71, 80],
        ]
    )
    expected = np.r_[
        2, 3 * first_block.ravel(), 5 * own_products.ravel(), 5 * cross_products.ravel()
    ]
    np.testing.assert_array_equal(total, expected)

    one_block_per_round = iq.reshape(2, 1, 5, 2)
    rounds = readout_tuning_sums(one_block_per_round)
    np.testing.assert_array_equal(rounds.sum(axis=0), total)


def _geometric_sums(amplitude: float, decay: float) -> NDArray[np.float64]:
    """Five shifted IQ means, with decay along I+Q and noise along I−Q."""
    means = np.array([[2, 1], [3, -1], [5, 2], [7, -3], [11, 0]], dtype=float)
    read_variances = np.arange(1.0, 6.0)
    i, q = means.T
    # Projected variances along I+Q range from 1 to 5 (mean 3).
    # The orthogonal variance is 10, so a variance PCA would select I−Q.
    own = np.array([i**2, i * q, q**2]).T
    own += (read_variances[:, None] + np.array([10, -10, 10])) / 2
    cross = [
        np.array([i[a] * i[b], (i[a] * q[b] + i[b] * q[a]) / 2, q[a] * q[b]])
        + amplitude / 2 * decay ** (b - a - 1)
        for a, b in combinations(range(5), 2)
    ]
    block_count = 100
    return block_count * np.r_[1, means.ravel(), own.ravel(), np.ravel(cross)]


def test_score_uses_separate_read_means_and_the_head_covariance_axis() -> None:
    scores = score_readout_tuning(_geometric_sums(0.75, 0.5))

    assert scores.valid.item()
    np.testing.assert_allclose(
        [scores.r2.item(), scores.lambda_.item(), scores.reliability.item()],
        [0.0625, 0.5, 0.5],
        rtol=1e-12,
    )


@pytest.mark.parametrize("axis", ["power", "length", "frequency"])
def test_sweep_replays_formal_thirty_thousand_block_scores_and_pick(axis: str) -> None:
    path = Path(__file__).with_name("readout_tuning_data") / "t26_scene_000.npz"
    with np.load(path, allow_pickle=False) as fixture:
        result = analyze_readout_tuning(fixture[f"{axis}_sums"])
        expected_r2 = fixture[f"{axis}_r2"]
        expected_pick = int(fixture[f"{axis}_pick"].item())

    np.testing.assert_array_less(np.abs(result.scores.r2 / expected_r2 - 1), 1e-6)
    assert result.selected_index == expected_pick


_LOG_LOW = log(0.0625)
_LOG_HIGH = log(0.25)


@pytest.mark.parametrize(
    ("amplitudes", "pick", "expected_curve"),
    [
        pytest.param(
            (1.5, 0.0, 0.75),
            0,
            (
                (10 * _LOG_HIGH + _LOG_LOW) / 11,
                -np.inf,
                (_LOG_HIGH + 10 * _LOG_LOW) / 11,
            ),
            id="hole-and-reflected-edge",
        ),
        pytest.param(
            (0.0, 0.75, 0.75),
            1,
            (-np.inf, _LOG_LOW, _LOG_LOW),
            id="first-valid-tie",
        ),
        pytest.param((0.0, 0.0), None, (-np.inf, -np.inf), id="no-valid-cells"),
    ],
)
def test_sweep_excludes_invalid_cells_from_smoothing_and_selection(
    amplitudes: tuple[float, ...],
    pick: int | None,
    expected_curve: tuple[float, ...],
) -> None:
    result = analyze_readout_tuning(
        np.stack([_geometric_sums(amplitude, 0.5) for amplitude in amplitudes])
    )

    invalid = np.asarray(amplitudes) == 0
    np.testing.assert_array_equal(result.scores.valid, ~invalid)
    np.testing.assert_array_equal(result.scores.r2[invalid], 0)
    assert result.selected_index == pick
    np.testing.assert_allclose(
        result.smoothed_log_r2, expected_curve, atol=1e-12, rtol=0
    )


def test_map_with_one_frequency_selects_like_a_gain_sweep() -> None:
    row = np.stack([_geometric_sums(a, 0.5) for a in (0.4, 0.8, 1.2, 1.5)])
    sweep = analyze_readout_tuning(row)
    result = analyze_readout_tuning_map(row[None])

    assert result.selected == (0, sweep.selected_index)
    np.testing.assert_array_equal(result.scores.r2[0], sweep.scores.r2)


def _map_sums(amplitudes: tuple[tuple[float, ...], ...]) -> NDArray[np.float64]:
    return np.stack(
        [np.stack([_geometric_sums(a, 0.5) for a in row]) for row in amplitudes]
    )


def test_map_picks_a_smooth_peak_over_an_isolated_higher_score() -> None:
    sums = _map_sums(
        (
            (0.10, 0.10, 2.40, 0.10, 0.10, 0.10, 0.10),
            (0.20, 0.80, 1.50, 1.60, 1.50, 0.80, 0.20),
        )
    )

    assert analyze_readout_tuning_map(sums).selected == (1, 3)


def test_map_pick_in_a_row_is_independent_of_its_neighbor() -> None:
    peak = (0.2, 0.4, 1.5, 0.9, 0.2)
    left = (0.55, 0.55, 0.01, 0.01, 0.01)
    right = (0.01, 0.01, 0.01, 0.55, 0.55)

    assert analyze_readout_tuning_map(_map_sums((peak, left))).selected == (0, 2)
    assert analyze_readout_tuning_map(_map_sums((peak, right))).selected == (0, 2)


def test_map_breaks_ties_in_scan_order_and_never_picks_an_invalid_cell() -> None:
    tied = _map_sums(((0.0, 1.5, 1.5), (1.5, 1.5, 1.5)))
    invalid = _map_sums(((0.0, 0.0), (0.0, 0.0)))

    assert analyze_readout_tuning_map(tied).selected == (0, 1)
    assert analyze_readout_tuning_map(invalid).selected is None


@pytest.mark.parametrize("shape", [(56,), (3, 56), (2, 3, 55)])
def test_map_requires_frequency_gain_and_statistic_axes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"freqs, gains, 56"):
        analyze_readout_tuning_map(np.zeros(shape))


@pytest.mark.parametrize(("amplitude", "decay"), [(0.75, 0.0), (0.75, 1.0), (4.0, 0.5)])
def test_score_rejects_boundary_retention_and_correlation_above_one(
    amplitude: float, decay: float
) -> None:
    scores = score_readout_tuning(_geometric_sums(amplitude, decay))

    assert not scores.valid.item()
    assert scores.r2.item() == 0
    assert np.isnan(scores.lambda_.item())
    assert np.isnan(scores.reliability.item())
