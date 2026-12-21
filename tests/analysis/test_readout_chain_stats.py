import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.readout_chain import stats as readout_chain_stats


def _pair_terms(left: complex, right: complex) -> list[float]:
    x, y = left.real, left.imag
    u, v = right.real, right.imag
    return [x * u + y * v, y * u - x * v, x * u - y * v, x * v + y * u]


def _reference(reads: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scalar oracle for all dimensions, resetting adjacency at each point."""
    rows = []
    for point in reads:
        row = np.zeros(49)
        previous = None
        for cycle in point:
            for first, second in zip(cycle[::2], cycle[1::2], strict=True):
                a, b = complex(*first), complex(*second)
                mean = (a + b) / 2
                cube, fourth = mean**3, mean**4
                row[:4] += [cube.real, cube.imag, fourth.real, fourth.imag]
                for group, (j, k) in enumerate(((1, 1), (1, 2), (2, 1), (2, 2))):
                    i = 4 * group
                    row[20 + i : 24 + i] += _pair_terms(a**j, b**k)
                    if previous is not None:
                        row[4 + i : 8 + i] += _pair_terms(previous**j, mean**k)
                for i, value in enumerate((a, a**2, b, b**2)):
                    row[36 + 2 * i : 38 + 2 * i] += [value.real, value.imag]
                row[44] += abs(a - b) ** 2
                if previous is not None:
                    row[45:] += _pair_terms(previous, cube)
                previous = mean
        rows.append(row)
    return np.array(rows)


def test_round_sums_match_all_scalar_terms_in_time_order() -> None:
    reads = np.random.default_rng(13).normal(size=(2, 3, 16, 2))
    result = readout_chain_stats.readout_chain_round_sums(reads)

    assert result.sums.shape == (2, 49)
    assert result.sums.dtype == np.float64
    np.testing.assert_allclose(result.sums, _reference(reads), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(result.block_counts, [24, 24])
    np.testing.assert_array_equal(result.pair_counts, [23, 23])
    assert result.block_counts.dtype == result.pair_counts.dtype == np.int64


def test_adding_two_rounds_does_not_pair_the_boundary_between_them() -> None:
    rng = np.random.default_rng(77)
    first, second = (rng.normal(size=(2, 3, 16, 2)) for _ in range(2))
    a = readout_chain_stats.readout_chain_round_sums(first)
    b = readout_chain_stats.readout_chain_round_sums(second)

    blocks = a.block_counts + b.block_counts
    pairs = a.pair_counts + b.pair_counts
    np.testing.assert_array_equal(blocks, [48, 48])
    np.testing.assert_array_equal(pairs, blocks - 2)
    np.testing.assert_allclose(
        a.sums + b.sums, _reference(first) + _reference(second), atol=1e-13
    )


def test_rotation_leaves_hermitian_same_order_terms_and_difference_power_unchanged() -> (
    None
):
    reads = np.random.default_rng(17).normal(size=(2, 3, 16, 2))
    theta = 0.63
    cos, sin = np.cos(theta), np.sin(theta)
    rotated = reads @ np.array([[cos, sin], [-sin, cos]])
    invariant = [4, 5, 16, 17, 20, 21, 32, 33, 44]

    original = readout_chain_stats.readout_chain_round_sums(reads)
    turned = readout_chain_stats.readout_chain_round_sums(rotated)

    np.testing.assert_allclose(
        turned.sums[:, invariant], original.sums[:, invariant], atol=1e-13
    )


@pytest.mark.parametrize("shape", [(3, 16, 2), (2, 3, 8, 2, 2), (2, 0, 16, 2)])
def test_round_sums_reject_invalid_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="Expected reads"):
        readout_chain_stats.readout_chain_round_sums(np.zeros(shape))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_round_sums_reject_nonfinite_reads(invalid: float) -> None:
    reads = np.zeros((2, 3, 16, 2))
    reads[1, 2, 15, 1] = invalid

    with pytest.raises(ValueError, match="reads must be finite"):
        readout_chain_stats.readout_chain_round_sums(reads)
