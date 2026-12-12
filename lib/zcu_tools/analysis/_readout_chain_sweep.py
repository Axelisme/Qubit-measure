"""Compiled contractions and finite-segment propagation for readout-chain sweeps."""

import numpy as np
from numba import njit
from numpy.typing import NDArray

type _Real = NDArray[np.float64]
type _Index = NDArray[np.intp]
type _Jet = tuple[_Real, _Real]


@njit(cache=True)
def collect_rewards(products: _Real, indices: _Index, weights: _Real) -> _Real:
    """Collect only the nonzero terms of each statistic's reward polynomial."""
    params, points, _, states = products.shape
    rewards = np.empty((params, points, len(indices), states))
    for d in range(params):
        for i in range(points):
            for f in range(len(indices)):
                for j in range(states):
                    total = 0.0
                    for t in range(indices.shape[1]):
                        k = indices[f, t]
                        if k >= 0:
                            total += weights[f, t] * products[d, i, k, j]
                    rewards[d, i, f, j] = total
    return rewards


@njit(cache=True, fastmath={"contract"})
def _matmul_small(left: _Real, right: _Real, out: _Real) -> None:
    """Multiply two state-size matrices, permitting FMA but not reassociation."""
    states = len(left)
    for i in range(states):
        for j in range(states):
            value = left[i, 0] * right[0, j]
            for k in range(1, states):
                value += left[i, k] * right[k, j]
            out[i, j] = value


@njit(cache=True)
def _multiply_jets(left: _Jet, right: _Jet, out: _Jet, scratch: _Real) -> None:
    a, da = left
    b, db = right
    value, grad = out
    _matmul_small(a, b, value)
    for p in range(len(grad)):
        _matmul_small(da[p], b, grad[p])
        _matmul_small(a, db[p], scratch)
        for i in range(len(a)):
            for j in range(len(a)):
                grad[p, i, j] += scratch[i, j]


@njit(cache=True)
def _geometric(
    transition: _Jet,
    length: int,
    total: _Jet,
    power: _Jet,
    product: _Jet,
    scratch: _Real,
) -> None:
    """Fill (A_length, M^length) by doubling, and differentiate the same products."""
    a, da = total
    m, dm = power
    a.fill(0.0)
    da.fill(0.0)
    if length == 0:
        m.fill(0.0)
        dm.fill(0.0)
        for i in range(len(a)):
            m[i, i] = 1.0
        return
    for i in range(len(a)):
        a[i, i] = 1.0
    m[:], dm[:] = transition
    bit = 1
    while bit <= (length >> 1):
        bit <<= 1
    bit >>= 1
    while bit:
        _multiply_jets(power, total, product, scratch)
        a += product[0]
        da += product[1]
        _multiply_jets(power, power, product, scratch)
        m[:], dm[:] = product
        if length & bit:
            a += m
            da += dm
            _multiply_jets(power, transition, product, scratch)
            m[:], dm[:] = product
        bit >>= 1


@njit(cache=True)
def _row_product(row: _Real, matrix: _Real, out: _Real) -> None:
    for j in range(len(row)):
        total = 0.0
        for k in range(len(row)):
            total += row[k] * matrix[k, j]
        out[j] = total


@njit(cache=True)
def _advance_rows(
    transition: _Real,
    d_transition: _Real,
    p: _Real,
    dp: _Real,
    out: _Real,
    d_out: _Real,
) -> None:
    _row_product(p, transition, out)
    for d in range(len(dp)):
        for j in range(len(p)):
            left, right = 0.0, 0.0
            for k in range(len(p)):
                left += dp[d, k] * transition[k, j]
                right += p[k] * d_transition[d, k, j]
            d_out[d, j] = left + right


@njit(cache=True)
def splice_segments(
    chain: _Jet,
    lengths: NDArray[np.int64],
    start: _Jet,
    reward: _Jet,
    paired: NDArray[np.bool_],
) -> tuple[_Real, _Real]:
    """Propagate populations across the sweep, contracting each finite segment's rewards."""
    transitions, d_transitions = chain
    initial, d_initial = start
    rewards, d_rewards = reward
    points, features, states = rewards.shape
    params = len(d_initial)
    sums = np.empty((points, features))
    derivative = np.empty((params, points, features))
    p, dp = initial.copy(), d_initial.copy()
    visits = np.empty((2, states))
    d_visits = np.empty((2, params, states))
    next_p, next_dp = np.empty_like(p), np.empty_like(dp)
    shape, d_shape = (states, states), (params, states, states)
    visits_sum = (np.empty(shape), np.empty(d_shape))
    power = (np.empty(shape), np.empty(d_shape))
    product = (np.empty(shape), np.empty(d_shape))
    scratch = np.empty(shape)
    for i in range(points):
        transition = (transitions[i], d_transitions[:, i])
        _geometric(transition, lengths[i] - 1, visits_sum, power, product, scratch)
        # Adjacent pairs have one fewer start than blocks. Add the last
        # block's state occupancy before collecting single-block rewards.
        a, da = visits_sum
        _advance_rows(a, da, p, dp, visits[1], d_visits[1])
        a += power[0]
        da += power[1]
        _advance_rows(a, da, p, dp, visits[0], d_visits[0])
        for f in range(features):
            kind = int(paired[f])
            total = 0.0
            for j in range(states):
                total += visits[kind, j] * rewards[i, f, j]
            sums[i, f] = total
            for d in range(params):
                total = 0.0
                for j in range(states):
                    total += (
                        d_visits[kind, d, j] * rewards[i, f, j]
                        + visits[kind, j] * d_rewards[d, i, f, j]
                    )
                derivative[d, i, f] = total
        _multiply_jets(power, transition, product, scratch)
        _advance_rows(product[0], product[1], p, dp, next_p, next_dp)
        p, next_p = next_p, p
        dp, next_dp = next_dp, dp
    return sums, derivative
