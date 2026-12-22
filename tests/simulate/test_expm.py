"""stable_expm against closed-form ladders and SciPy's ordinary path."""

import numpy as np
import pytest
import scipy.linalg
from numpy.testing import assert_allclose, assert_array_equal
from zcu_tools.simulate._expm import stable_expm


def ladder(first: float, second: float) -> np.ndarray:
    """Return the column generator of an f -> e -> g cascade in 1/ns."""
    return np.array([[0, first, 0], [0, -first, second], [0, 0, -second]])


def ladder_transfer(first: float, second: float, time: float) -> np.ndarray:
    """Solve the cascade exactly without dividing by a cancelled difference."""
    gap = (second - first) * time
    middle = second * time * np.exp(-second * time) * np.expm1(gap) / gap
    e, f = np.exp(-first * time), np.exp(-second * time)
    return np.array([[1, 1 - e, 1 - f - middle], [0, e, middle], [0, 0, f]])


@pytest.mark.parametrize("gap", [1e-14, 1e-12, 1e-9, 1e-7])
@pytest.mark.parametrize("time", [20.0, 200.0, 2000.0])
def test_nearly_equal_decay_rates_keep_the_exact_transfer(gap: float, time: float):
    first, second = 0.05, 0.05 * (1 + gap)
    generator = time * ladder(first, second)
    exact = ladder_transfer(first, second, time)
    assert_allclose(stable_expm(generator), exact, rtol=0, atol=1e-13)
    assert_allclose(stable_expm(generator.T), exact.T, rtol=0, atol=1e-13)


def test_forbidden_transitions_stay_exactly_zero():
    # A fast middle level makes the linear solve reorder rows.
    rates = np.triu(np.random.default_rng(3).uniform(0, 0.02, (20, 4, 4)), 1)
    rates[:, 0, 1] *= 20
    rates[:, :, 2:] *= 0.02 / rates[:, :, 2:].sum(axis=1, keepdims=True)
    rates[:, :, 3] *= 1 + 1e-9
    generators = 2000.0 * (rates - rates.sum(axis=1)[:, None, :] * np.eye(4))
    assert not np.tril(stable_expm(generators), -1).any()
    assert not np.triu(stable_expm(generators.transpose(0, 2, 1)), 1).any()


def test_nearly_equal_complex_poles_keep_the_exact_coupling():
    first = -6.0 + 9.0j
    second = first * (1 + 1e-13)
    gap = second - first
    exact = 3j * np.exp(first) * np.expm1(gap) / gap
    result = stable_expm(np.array([[first, 3j], [0, second]]))
    assert_allclose(result[0, 1], exact, rtol=1e-12)
    assert_allclose(np.diag(result), np.exp([first, second]), rtol=1e-12)


def test_stack_replaces_only_the_nearly_tied_triangular_matrices():
    tied = 200.0 * ladder(0.05, 0.05 * (1 + 1e-13))
    # Exact ties, separated rates and a full matrix are accurate in SciPy.
    ordinary = [
        200.0 * ladder(0.05, 0.05),
        200.0 * ladder(0.05, 0.07),
        tied + 0.01 * np.ones((3, 3)),
        np.diag([-1.0, -1.0 - 1e-13, -2.0]),
    ]
    stack = np.array([ordinary[0], tied, *ordinary[1:]])
    before = stack.copy()

    result = stable_expm(stack)

    assert_array_equal(stack, before)
    assert result.dtype == np.float64
    expected = scipy.linalg.expm(stack)
    assert_array_equal(np.delete(result, 1, axis=0), np.delete(expected, 1, axis=0))
    assert_allclose(result[1], stable_expm(tied), rtol=0, atol=1e-15)
    assert_allclose(result[1].sum(axis=0), 1, atol=1e-13)


def test_ordinary_matrices_equal_scipy_exactly():
    rng = np.random.default_rng(7)
    for scale in (0.1, 3.0, 30.0):
        full = scale * rng.normal(size=(40, 5, 5))
        for matrix in (full, np.triu(full), np.tril(full)):
            assert_array_equal(stable_expm(matrix), scipy.linalg.expm(matrix))
            skewed = matrix * np.complex128(1 + 0.5j)
            assert_array_equal(stable_expm(skewed), scipy.linalg.expm(skewed))
