"""N90 polynomial evaluation over a stationary sequence of two-read blocks."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, hstack

from ._readout_chain_emission import (
    NumericArray,
    emission_moment_jacobian,
    emission_moments,
)
from .readout_chain_stats import N90_POLYNOMIALS

_BLOCKS = 8
# Encode the four powers in a block as base-9 digits. Adding two codes
# represents the product without digit carry (maximum degree 8).
_RADIX = 9
_PLACE = (_RADIX ** np.arange(4)).astype(np.intp)
_N90 = len(N90_POLYNOMIALS)
# I - P + 1π has eigenvalue 1 along the stationary mode. Below √eps,
# O(eps) rounding in its entries can cost over half the digits of the slow gap.
_SMALL_CYCLE_GAP = np.sqrt(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class _BlockTerms:
    """Unique local monomials and their coefficients in each N90 statistic."""

    left: NDArray[np.intp]
    right: NDArray[np.intp]
    coefficients: csr_matrix


def _compile_terms() -> tuple[_BlockTerms, ...]:
    rows: list[dict[tuple[int, int], dict[int, float]]] = [{} for _ in range(_BLOCKS)]
    for statistic, polynomial in enumerate(N90_POLYNOMIALS):
        for term, coefficient in polynomial:
            block = min(term, default=0) // 4
            local_codes = [0, 0]
            for coordinate in term:
                local_codes[coordinate // 4 - block] += int(_PLACE[coordinate % 4])
            pair = (local_codes[0], local_codes[1])
            coeffs = rows[block].setdefault(pair, {})
            coeffs[statistic] = coeffs.get(statistic, 0.0) + coefficient

    compiled: list[_BlockTerms] = []
    for block in rows:
        pairs = sorted(block)
        left, right = np.array(pairs, dtype=np.intp).T
        items = [
            (value, statistic, index)
            for index, pair in enumerate(pairs)
            for statistic, value in block[pair].items()
        ]
        values, rs, cs = zip(*items, strict=True)
        coefficients = csr_matrix((values, (rs, cs)), shape=(_N90, len(pairs)))
        compiled.append(_BlockTerms(left, right, coefficients))
    return tuple(compiled)


_TERMS = _compile_terms()
_MEAN_CODES = np.unique(
    np.concatenate(
        [np.array([0]), *(np.concatenate((term.left, term.right)) for term in _TERMS)]
    )
)


_MEAN_POSITIONS = tuple(
    (
        np.searchsorted(_MEAN_CODES, terms.left),
        np.searchsorted(_MEAN_CODES, terms.right),
    )
    for terms in _TERMS
)


def _moment_indices(i: NDArray[np.intp], q: NDArray[np.intp]) -> NDArray[np.intp]:
    degree = i + q
    return degree * (degree + 1) // 2 + q


def _block_moments(
    readout: NumericArray, degree: int, codes: NDArray[np.intp]
) -> NumericArray:
    """Map block codes to moment-weighted state transfers for two reads."""
    i0, q0, i1, q1 = (codes[:, None] // _PLACE % _RADIX).T
    read = emission_moments(readout, degree)
    blocks = np.empty((_RADIX**4, 3, 3), dtype=readout.dtype)
    blocks[codes] = read[_moment_indices(i0, q0)] @ read[_moment_indices(i1, q1)]
    return blocks


def _jump_probabilities(transition: NumericArray) -> NumericArray:
    """Copy the off-diagonal probabilities; row sums give escape probabilities."""
    jumps = transition.copy()
    states = np.arange(transition.shape[-1])
    jumps[..., states, states] = 0.0
    return jumps


def _tree_weights(jumps: NumericArray) -> NumericArray:
    """Three-state stationary weights from directed trees feeding each state."""
    return _tree_products(jumps, jumps)


def _tree_products(left: NumericArray, right: NumericArray) -> NumericArray:
    ge, gf = left[..., 0, 1], left[..., 0, 2]
    eg, ef = left[..., 1, 0], left[..., 1, 2]
    fg, fe = right[..., 2, 0], right[..., 2, 1]
    return np.stack(
        (
            eg * (fg + fe) + ef * fg,
            ge * (fg + fe) + gf * fe,
            gf * (right[..., 1, 0] + right[..., 1, 2]) + ge * right[..., 1, 2],
        ),
        axis=-1,
    )


def _stationary(transition: NumericArray) -> NumericArray:
    """Solve a batch of stationary rows, restricting to g/e where f is unreachable."""
    result = np.zeros((len(transition), 3), dtype=transition.dtype)
    two_state = np.all(transition[:, :2, 2] == 0, axis=1)
    if np.any(two_state):
        ge, eg = transition[two_state, 0, 1], transition[two_state, 1, 0]
        switch = ge + eg
        if np.any(switch == 0):
            raise np.linalg.LinAlgError(
                "The cycle has no unique stationary g/e distribution."
            )
        result[two_state, 0], result[two_state, 1] = eg / switch, ge / switch
    if not np.all(two_state):
        result[~two_state] = _stationary_three(transition[~two_state])
    return result


def _stationary_three(transition: NumericArray) -> NumericArray:
    """Use directed trees when subtracting from the diagonal loses the slow mode."""
    jumps = _jump_probabilities(transition)
    # Scale before multiplying probabilities so uniformly tiny jumps do not underflow.
    scale = np.max(np.abs(jumps), axis=(-2, -1))
    jumps /= scale[:, None, None]
    weights = _tree_weights(jumps)
    total = weights.sum(axis=-1)
    if np.any(total == 0.0):
        raise np.linalg.LinAlgError("The cycle has no unique stationary distribution.")
    # s/tr(L) estimates the magnitude of the slow mode when it is separated.
    small = np.abs(total) * scale < _SMALL_CYCLE_GAP * np.abs(jumps.sum(axis=(-2, -1)))
    stationary = np.empty_like(weights)
    stationary[small] = weights[small] / total[small, None]
    if not np.all(small):
        system = (transition[~small] - np.eye(3)).swapaxes(-1, -2)
        system[:, -1] = 1.0
        rhs = np.broadcast_to(np.array([[0.0], [0.0], [1.0]]), (*system.shape[:-1], 1))
        stationary[~small] = np.linalg.solve(system, rhs)[..., 0]
    return stationary


def means(readout: NumericArray, waiting: NumericArray) -> NumericArray:
    """Model means for wait transfer matrices of shape (points, 3, 3)."""
    blocks = _block_moments(readout, 4, _MEAN_CODES)
    cycle = np.linalg.matrix_power(waiting @ blocks[0], _BLOCKS)
    entry = _stationary(cycle)[:, None, :] @ waiting
    between_entries = blocks[0] @ waiting
    local_blocks = blocks[_MEAN_CODES]
    terminal = local_blocks.sum(axis=-1) @ waiting.swapaxes(-1, -2)
    result = np.zeros((len(waiting), _N90), dtype=blocks.dtype)
    # Contract distinct local monomials once. Keep the block-by-block entry
    # propagation and accumulation so the solver sees the same residuals.
    for terms, (left_idx, right_idx) in zip(_TERMS, _MEAN_POSITIONS, strict=True):
        start = (entry[:, None] @ local_blocks).squeeze(-2)
        products = np.einsum("pmi,pmi->pm", start[:, left_idx], terminal[:, right_idx])
        result += (terms.coefficients @ products.T).T
        entry = entry @ between_entries
    return result


def _stationary_three_jacobian(
    cycle: NDArray[np.float64],
    stationary: NDArray[np.float64],
    d_cycle: NDArray[np.float64],
) -> NDArray[np.float64]:
    jumps = _jump_probabilities(cycle).real
    scale = np.max(np.abs(jumps), axis=(-2, -1))
    jumps /= scale[:, None, None]
    total = _tree_weights(jumps).real.sum(axis=-1)
    small = np.abs(total) * scale < _SMALL_CYCLE_GAP * np.abs(jumps.sum(axis=(-2, -1)))
    result = np.empty(d_cycle.shape[:-1])
    if np.any(small):
        # The tree ratio is homogeneous of degree zero: scale may stay fixed.
        base = jumps[small]
        tangent = _jump_probabilities(d_cycle[:, small]).real / scale[small, None, None]
        trees = (_tree_products(base, tangent) + _tree_products(tangent, base)).real
        result[:, small] = (
            trees - stationary[small] * trees.sum(axis=-1, keepdims=True)
        ) / total[small, None]
    if not np.all(small):
        # Differentiate πP = π with sum(dπ) = 0.
        system = (cycle[~small] - np.eye(3)).swapaxes(-1, -2)
        system[:, -1] = 1.0
        rhs = -(stationary[~small, None, :] @ d_cycle[:, ~small]).squeeze(-2)
        rhs[..., -1] = 0.0
        result[:, ~small] = np.linalg.solve(system, rhs[..., None])[..., 0]
    return result


def _stationary_jacobian(
    cycle: NDArray[np.float64],
    stationary: NDArray[np.float64],
    d_cycle: NDArray[np.float64],
) -> NDArray[np.float64]:
    two = np.all(cycle[:, :2, 2] == 0.0, axis=1)
    result = np.zeros(d_cycle.shape[:-1])
    if np.any(two):
        ge, eg = cycle[two, 0, 1], cycle[two, 1, 0]
        switch = ge + eg
        d_ge, d_eg = d_cycle[:, two, 0, 1], d_cycle[:, two, 1, 0]
        # Differentiate e = ge / (ge + eg) without subtracting nearly equal
        # terms when either state dominates. Divide before multiplying so we
        # never square a tiny switch probability.
        d_e = ((eg / switch) * d_ge - (ge / switch) * d_eg) / switch
        result[:, two, 0], result[:, two, 1] = -d_e, d_e
    if not np.all(two):
        result[:, ~two] = _stationary_three_jacobian(
            cycle[~two], stationary[~two], d_cycle[:, ~two]
        )
    return result


def _block_moment_jacobian(
    readout: NDArray[np.float64], n_parameters: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    i0, q0, i1, q1 = (_MEAN_CODES[:, None] // _PLACE % _RADIX).T
    left, right = _moment_indices(i0, q0), _moment_indices(i1, q1)
    read = emission_moments(readout, 4).real
    d_read = emission_moment_jacobian(readout)
    tangent = np.zeros((n_parameters, len(_MEAN_CODES), 3, 3))
    tangent[: len(readout)] = (
        d_read[:, left] @ read[right] + read[left] @ d_read[:, right]
    )
    return read[left] @ read[right], tangent


def _cycle_power_jacobian(
    transition: NDArray[np.float64], tangent: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Three squares give the eight-block cycle, matching matrix_power.
    for _ in range(3):
        tangent = transition @ tangent + tangent @ transition
        transition = transition @ transition
    return transition, tangent


def _stationary_mean_terms() -> _BlockTerms:
    """Combine terms with equal local monomials, regardless of block offset."""
    pairs = np.concatenate([np.stack((t.left, t.right), axis=1) for t in _TERMS])
    local, mapping = np.unique(pairs, axis=0, return_inverse=True)
    merge = csr_matrix(
        (np.ones(len(pairs)), (np.arange(len(pairs)), mapping)),
        shape=(len(pairs), len(local)),
    )
    coefficients = hstack([t.coefficients for t in _TERMS], format="csr") @ merge
    return _BlockTerms(local[:, 0], local[:, 1], coefficients)


_STATIONARY_MEAN_TERMS = _stationary_mean_terms()


def mean_jacobian(
    readout: NDArray[np.float64],
    waiting: NDArray[np.float64],
    d_wait: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Differentiate N90 means, returning (parameter, wait, statistic) order.

    The first 20 parameter directions are the readout parameters; d_wait
    supplies the transfer derivatives for the remaining directions.
    """
    n_parameters = len(readout) + len(d_wait)
    blocks, d_blocks = _block_moment_jacobian(readout, n_parameters)
    d_wait_full = np.zeros((n_parameters, *waiting.shape))
    d_wait_full[len(readout) :] = d_wait
    cycle, d_cycle = _cycle_power_jacobian(
        waiting @ blocks[0], d_wait_full @ blocks[0] + waiting @ d_blocks[:, :1]
    )
    stationary = _stationary(cycle).real
    d_stationary = _stationary_jacobian(cycle, stationary, d_cycle)
    entry = stationary[:, None, :] @ waiting
    d_entry = (
        d_stationary[..., None, :] @ waiting + stationary[:, None, :] @ d_wait_full
    )
    # A unique stationary row for P⁸ is also stationary for P. Every
    # block therefore has the same entry row and the same derivative.
    terms = _STATIONARY_MEAN_TERMS
    left_idx = np.searchsorted(_MEAN_CODES, terms.left)
    right_idx = np.searchsorted(_MEAN_CODES, terms.right)
    # Differentiate the distinct monomial contractions before gathering pairs.
    left = (entry[:, None] @ blocks).squeeze(-2)[:, left_idx]
    d_left = (
        d_entry[:, :, None] @ blocks + entry[:, None] @ d_blocks[:, None]
    ).squeeze(-2)[:, :, left_idx]
    right_blocks = blocks.sum(axis=-1)
    wait_transposed = waiting.swapaxes(-1, -2)
    right = (right_blocks @ wait_transposed)[:, right_idx]
    d_right = (
        d_blocks.sum(axis=-1)[:, None] @ wait_transposed
        + right_blocks @ d_wait_full.swapaxes(-1, -2)
    )[:, :, right_idx]
    d_products = np.einsum("kpmi,pmi->kpm", d_left, right) + np.einsum(
        "pmi,kpmi->kpm", left, d_right
    )
    return (terms.coefficients @ d_products.reshape(-1, len(left_idx)).T).T.reshape(
        n_parameters, len(waiting), _N90
    )


def _product_codes() -> NDArray[np.intp]:
    codes = [_MEAN_CODES]
    for terms in _TERMS:
        codes.append(np.add.outer(terms.left, terms.left).ravel())
        codes.append(np.add.outer(terms.right, terms.right).ravel())
    for left, right in zip(_TERMS[:-1], _TERMS[1:], strict=True):
        codes.append(np.add.outer(left.right, right.left).ravel())
    return np.unique(np.concatenate(codes))


_PRODUCT_CODES = _product_codes()
_PRODUCT_INDEX = np.searchsorted(_PRODUCT_CODES, np.arange(_RADIX**4))


def _same_block_indices() -> tuple[tuple[NDArray[np.intp], NDArray[np.intp]], ...]:
    @cache
    def pair_indices(codes: tuple[int, ...]) -> NDArray[np.intp]:
        return _PRODUCT_INDEX[np.add.outer(codes, codes)]

    return tuple(
        (pair_indices(tuple(t.left)), pair_indices(tuple(t.right))) for t in _TERMS
    )


def _adjacent_block_indices() -> tuple[tuple[NDArray[np.intp], ...], tuple[int, ...]]:
    # Most blocks use the same local monomials; gather their matrices once.
    patterns: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    indices: list[NDArray[np.intp]] = []
    positions: list[int] = []
    for before, after in zip(_TERMS[:-1], _TERMS[1:], strict=True):
        key = (tuple(before.right), tuple(after.left))
        if key not in patterns:
            patterns[key] = len(indices)
            indices.append(np.add.outer(before.right, after.left))
        positions.append(patterns[key])
    return tuple(indices), tuple(positions)


_SAME_BLOCK = _same_block_indices()
_ADJACENT_CODES, _ADJACENT_POSITIONS = _adjacent_block_indices()


def _apply_coefficients(
    terms: _BlockTerms, products: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map the monomial axis (axis 1) to statistics at each wait."""
    points, monomials, *shape = products.shape
    columns = products.swapaxes(0, 1).reshape(monomials, -1)
    return (terms.coefficients @ columns).reshape(_N90, points, *shape).swapaxes(0, 1)


def _pair_statistics(
    before: _BlockTerms, after: _BlockTerms, products: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map batched monomial products to statistic cross moments."""
    left = _apply_coefficients(before, products)
    return _apply_coefficients(after, left.swapaxes(-1, -2)).swapaxes(-1, -2)


def _shared_block_products(
    entry: NDArray[np.float64],
    waits: NDArray[np.float64],
    blocks: NDArray[np.float64],
    block: int,
    shared: NDArray[np.float64],
    dh: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Cross moments of terms starting one block apart."""
    before, after = _TERMS[block : block + 2]
    start = (entry[:, None, None, :] @ blocks[before.left]).squeeze(-2) @ waits
    end = dh[:, _PRODUCT_INDEX[after.right]]
    products = np.einsum("pui,uvij,pvj->puv", start, shared, end)
    return _pair_statistics(before, after, products)


def _cycle_second_moment(
    waits: NDArray[np.float64],
    blocks: NDArray[np.float64],
    entries: NDArray[np.float64],
    markers: list[NDArray[np.float64]],
    shared_blocks: tuple[NDArray[np.float64], ...],
) -> NDArray[np.float64]:
    """Sum products of terms that start together, overlap, or are disjoint."""
    product_blocks = blocks[_PRODUCT_CODES]
    h = product_blocks.sum(axis=-1)
    dh = h @ waits.swapaxes(-1, -2)
    second = np.zeros((len(waits), _N90, _N90))
    earlier = np.zeros((len(waits), _N90, 3))
    transition = waits @ blocks[0]
    for k, (entry, terms) in enumerate(zip(entries, _TERMS, strict=True)):
        # Products starting together combine the exponents in each block.
        start = (entry[:, None, None, :] @ product_blocks).squeeze(-2)
        same = (start @ waits) @ h.T
        left, right = _SAME_BLOCK[k]
        second += _pair_statistics(terms, terms, same[:, left, right])
        if k < _BLOCKS - 1:
            shared = shared_blocks[_ADJACENT_POSITIONS[k]]
            adjacent = _shared_block_products(entry, waits, blocks, k, shared, dh)
            second += adjacent + adjacent.swapaxes(-1, -2)
        if k >= 2:
            # Earlier terms end at least one wait before the current term.
            delayed = (entries[k - 2, :, None, None, :] @ markers[k - 2]).squeeze(-2)
            earlier = earlier @ transition + delayed
            end = markers[k].sum(axis=-1).swapaxes(-1, -2)
            disjoint = (earlier @ waits) @ end
            second += disjoint + disjoint.swapaxes(-1, -2)
    return second


def _serial_transfer(
    cycle: NDArray[np.float64], stationary: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Sum positive cycle lags on stationary support, excluding the stationary mode."""
    size = len(stationary)
    identity = np.eye(size)
    if size == 2:
        # I - P = switch * (I - 1π). Adding 1π before inversion can round
        # away the slow mode, so read switch directly from the off-diagonals.
        switch = cycle[0, 1] + cycle[1, 0]
        if switch < _SMALL_CYCLE_GAP:
            return (identity - stationary) / switch
    elif size == 3:
        jumps = _jump_probabilities(cycle)
        scale = np.max(jumps)
        jumps /= scale
        exits = jumps.sum(axis=-1)
        trace = exits.sum()
        trees = _tree_weights(jumps).sum()
        if trees * scale < _SMALL_CYCLE_GAP * trace:
            laplacian = np.diag(exits) - jumps
            # Cayley–Hamilton gives L⁻¹ = (tr(L)I - L)/s on the centered
            # subspace. s is the sum of principal minors (rooted tree weights).
            return (trace * (identity - stationary) - laplacian) / trees / scale
    fundamental = np.linalg.solve(identity - cycle + stationary, identity)
    return fundamental - stationary


def _cycle_covariances(
    waits: NDArray[np.float64],
    blocks: NDArray[np.float64],
    shared_blocks: tuple[NDArray[np.float64], ...],
) -> NDArray[np.float64]:
    """Batch within-cycle moments, then sum serial lags on each wait's support."""
    transition = waits @ blocks[0]
    powers = np.stack(
        [np.linalg.matrix_power(transition, k) for k in range(_BLOCKS + 1)]
    )
    cycle = powers[-1]
    stationary = _stationary(cycle).real
    # Keep the eight block rows together in the final matmul. Multiplying
    # each row separately changes rounding when forming sensitive weights.
    before_wait = (stationary[:, None, None, :] @ powers[:-1].swapaxes(0, 1)).squeeze(
        -2
    )
    entries = (before_wait @ waits).swapaxes(0, 1)

    markers: list[NDArray[np.float64]] = []
    joint = np.zeros((len(waits), _N90, 3, 3))
    for k, terms in enumerate(_TERMS):
        # A marker transfers the state through one or two blocks carrying a
        # statistic factor, conditional on the state before the first read.
        transfers = blocks[terms.left][None]
        span = min(2, _BLOCKS - k)
        if span == 2:
            transfers = transfers @ waits[:, None] @ blocks[terms.right]
        marker = _apply_coefficients(terms, transfers)
        markers.append(marker)
        joint += (
            (powers[k] @ waits)[:, None] @ marker @ powers[_BLOCKS - k - span, :, None]
        )

    conditional = joint.sum(axis=-1)
    at_end = (stationary[:, None, None, :] @ joint).squeeze(-2)
    mean = at_end.sum(axis=-1)
    second = _cycle_second_moment(waits, blocks, entries, markers, shared_blocks)
    cov = second - mean[:, :, None] * mean[:, None, :]

    # The support and near-singular branch can differ across waits.
    for p, active in enumerate(stationary > 0.0):
        serial = _serial_transfer(
            cycle[p][np.ix_(active, active)], stationary[p, active]
        )
        lag = at_end[p][:, active] @ serial @ conditional[p][:, active].T
        cov[p] += lag + lag.T
    return cov


def long_run_covariances(
    readout: NDArray[np.float64], waiting: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Exact N90 covariance per wait, including all inter-cycle lags."""
    blocks = _block_moments(readout, 8, _PRODUCT_CODES).real
    shared_blocks = tuple(blocks[codes] for codes in _ADJACENT_CODES)
    # Six waits use about 5 MiB for the largest adjacent-monomial product.
    # Batching the full sweep uses roughly five times as much workspace.
    batch = 6
    return np.concatenate(
        [
            _cycle_covariances(waiting[i : i + batch], blocks, shared_blocks)
            for i in range(0, len(waiting), batch)
        ]
    )
