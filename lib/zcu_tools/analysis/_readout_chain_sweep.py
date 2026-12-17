"""Compiled contractions and finite-segment propagation for readout-chain sweeps."""

import numpy as np
from numba import njit
from numpy.typing import NDArray

type _Real = NDArray[np.float64]
type _Index = NDArray[np.intp]
type _Complex = NDArray[np.complex128]
type _Jet = tuple[_Real, _Real]


@njit(cache=True)
def collect_operators(products: _Complex, indices: _Index, weights: _Complex) -> _Real:
    """Collect the real part of each block polynomial in monomial order."""
    params, _, states, _ = products.shape
    operators = np.empty((params, len(indices), states, states))
    for d in range(params):
        for f in range(len(indices)):
            operators[d, f] = 0.0
            for t in range(indices.shape[1]):
                k = indices[f, t]
                if k < 0:
                    break
                w = weights[f, t]
                for i in range(states):
                    for j in range(states):
                        z = products[d, k, i, j]
                        operators[d, f, i, j] += w.real * z.real - w.imag * z.imag
    return operators


@njit(cache=True)
def gather_reward_rows(bank: _Real, left: _Index, right: _Index) -> tuple[_Real, _Real]:
    """Read operands and right-hand row sums straight from the packed wait bank."""
    params, points, states, _ = bank.shape
    rows = np.empty((params, points, len(left), states, states))
    sums = np.empty((params, points, len(right), states, 1))
    for d in range(params):
        for p in range(points):
            for t in range(len(left)):
                col = left[t] * states
                for i in range(states):
                    for j in range(states):
                        rows[d, p, t, i, j] = bank[d, p, i, col + j]
            for t in range(len(right)):
                col = right[t] * states
                for i in range(states):
                    total = 0.0
                    for j in range(states):
                        total += bank[d, p, i, col + j]
                    sums[d, p, t, i, 0] = total
    return rows, sums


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
def _add_jets(out: _Jet, term: _Jet) -> None:
    value, grad = out
    a, da = term
    for i in range(len(value)):
        for j in range(len(value)):
            value[i, j] += a[i, j]
    for d in range(len(grad)):
        for i in range(len(value)):
            for j in range(len(value)):
                grad[d, i, j] += da[d, i, j]


def power_and_prefix(matrix: _Real, count: int) -> tuple[_Real, _Real]:
    """Return M**n and the sum of powers 0 through n−1, including n=0.

    The final two axes are square state-matrix axes. Leading axes are batches;
    the two outputs both have the same shape as matrix.
    """
    power = np.broadcast_to(np.eye(matrix.shape[-1]), matrix.shape)
    prefix = np.zeros_like(matrix)
    term = matrix
    coverage = power
    while count > 0:
        if count & 1:
            prefix = prefix + power @ coverage
            power = power @ term
        count >>= 1
        if count > 0:
            coverage = coverage + term @ coverage
            term = term @ term
    return power, prefix


@njit(cache=True)
def _geometric(
    transition: _Jet,
    length: int,
    total: _Jet,
    power: _Jet,
    product: _Jet,
    scratch: _Real,
) -> tuple[_Jet, _Jet]:
    """Fill A_length by doubling, and return the power and the free buffer."""
    a, da = total
    m, dm = power
    a.fill(0.0)
    da.fill(0.0)
    if length == 0:
        m.fill(0.0)
        dm.fill(0.0)
        for i in range(len(a)):
            m[i, i] = 1.0
        return power, product
    for i in range(len(a)):
        a[i, i] = 1.0
    m[:], dm[:] = transition
    bit = 1
    while bit <= (length >> 1):
        bit <<= 1
    bit >>= 1
    while bit:
        _multiply_jets(power, total, product, scratch)
        _add_jets(total, product)
        _multiply_jets(power, power, product, scratch)
        power, product = product, power
        if length & bit:
            _add_jets(total, power)
            _multiply_jets(power, transition, product, scratch)
            power, product = product, power
        bit >>= 1
    return power, product


@njit(cache=True)
def _row_product(row: _Real, matrix: _Real, out: _Real) -> None:
    for j in range(len(row)):
        total = 0.0
        for k in range(len(row)):
            total += row[k] * matrix[k, j]
        out[j] = total


@njit(cache=True)
def _advance_rows(
    transform: _Jet, population: _Jet, out: _Jet, columns: _Index
) -> None:
    """Multiply a global population jet by a point-local matrix jet."""
    matrix, d_matrix = transform
    p, dp = population
    value, grad = out
    _row_product(p, matrix, value)
    for d in range(len(dp)):
        _row_product(dp[d], matrix, grad[d])
    for local, global_col in enumerate(columns):
        for j in range(len(p)):
            total = 0.0
            for k in range(len(p)):
                total += p[k] * d_matrix[local, k, j]
            grad[global_col, j] += total


@njit(cache=True)
def _contract_rewards(
    occupancy: _Jet, reward: _Jet, paired: NDArray[np.bool_], columns: _Index, out: _Jet
) -> None:
    """Contract occupancy and local rewards into sums and global derivatives.

    For each feature, paired=False uses single-block occupancy and paired=True
    uses adjacent-block-pair occupancy, excluding the segment's final block.
    """
    visits, d_visits = occupancy
    rewards, d_rewards = reward
    sums, derivative = out
    for f in range(len(rewards)):
        kind = int(paired[f])
        total = 0.0
        for j in range(visits.shape[-1]):
            total += visits[kind, j] * rewards[f, j]
        sums[f] = total
        for d in range(len(derivative)):
            total = 0.0
            for j in range(visits.shape[-1]):
                total += d_visits[kind, d, j] * rewards[f, j]
            derivative[d, f] = total
        for local, global_col in enumerate(columns):
            total = 0.0
            for j in range(visits.shape[-1]):
                total += visits[kind, j] * d_rewards[local, f, j]
            derivative[global_col, f] += total


@njit(cache=True)
def splice_segments(
    chain: _Jet,
    lengths: NDArray[np.int64],
    start: _Jet,
    reward: _Jet,
    paired: NDArray[np.bool_],
    global_columns: _Index,
) -> tuple[_Real, _Real]:
    """Propagate across segments and return sums and global derivatives.

    `lengths` counts two-read blocks in each segment of one round (at least one).
    `start` is the round-start law (state,) and its derivative (global column, state).
    `chain` derivatives have axes (point, local column, state, state);
    `reward` derivatives have axes (local column, point, feature, state).
    For each feature, paired=False selects single-block occupancy and
    paired=True selects adjacent-block-pair occupancy within that segment.
    `global_columns[i, k]` gives the global column for point i's local column k.
    Each row contains distinct indices into the global columns of `start`.
    For sums alone, pass zero derivative columns and a (points, 0) map.
    Return arrays of shape (points, features) and (global columns, points, features).
    """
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
    shape = (states, states)
    d_shape = (global_columns.shape[1], states, states)
    visits_sum = (np.empty(shape), np.empty(d_shape))
    power = (np.empty(shape), np.empty(d_shape))
    product = (np.empty(shape), np.empty(d_shape))
    scratch = np.empty(shape)
    for i in range(points):
        transition = (transitions[i], d_transitions[i])
        power, product = _geometric(
            transition, lengths[i] - 1, visits_sum, power, product, scratch
        )
        # Adjacent pairs have one fewer start than blocks. Add the last
        # block's state occupancy before collecting single-block rewards.
        columns = global_columns[i]
        _advance_rows(visits_sum, (p, dp), (visits[1], d_visits[1]), columns)
        _add_jets(visits_sum, power)
        _advance_rows(visits_sum, (p, dp), (visits[0], d_visits[0]), columns)
        _contract_rewards(
            (visits, d_visits),
            (rewards[i], d_rewards[:, i]),
            paired,
            columns,
            (sums[i], derivative[:, i]),
        )
        _multiply_jets(power, transition, product, scratch)
        _advance_rows(product, (p, dp), (next_p, next_dp), columns)
        p, next_p = next_p, p
        dp, next_dp = next_dp, dp
    return sums, derivative
