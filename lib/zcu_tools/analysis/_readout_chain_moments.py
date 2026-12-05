"""N90 polynomial evaluation over a stationary sequence of two-read blocks."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from ._readout_chain_emission import NumericArray, emission_moments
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
    ge, gf = jumps[..., 0, 1], jumps[..., 0, 2]
    eg, ef = jumps[..., 1, 0], jumps[..., 1, 2]
    fg, fe = jumps[..., 2, 0], jumps[..., 2, 1]
    return np.stack(
        (eg * (fg + fe) + ef * fg, ge * (fg + fe) + gf * fe, gf * (eg + ef) + ge * ef),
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
    result = np.zeros((len(waiting), _N90), dtype=blocks.dtype)
    for terms in _TERMS:
        left = (entry[:, None] @ blocks[terms.left]).squeeze(-2)
        right = blocks[terms.right].sum(axis=-1) @ waiting.swapaxes(-1, -2)
        products = np.einsum("pmi,pmi->pm", left, right)
        result += (terms.coefficients @ products.T).T
        entry = entry @ between_entries
    return result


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


def _pair_statistics(
    before: _BlockTerms, after: _BlockTerms, products: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map expected monomial products to statistic cross moments."""
    return (after.coefficients @ (before.coefficients @ products).T).T


def _shared_block_products(
    entry: NDArray[np.float64],
    waits: NDArray[np.float64],
    blocks: NDArray[np.float64],
    dh: NDArray[np.float64],
    block: int,
) -> NDArray[np.float64]:
    """Cross moments of terms starting one block apart."""
    before, after = _TERMS[block : block + 2]
    start = entry @ blocks[before.left] @ waits
    shared = blocks[np.add.outer(before.right, after.left)]
    end = dh[after.right]
    products = np.einsum("ui,uvij,vj->uv", start, shared, end)
    return _pair_statistics(before, after, products)


def _cycle_second_moment(
    waits: NDArray[np.float64],
    blocks: NDArray[np.float64],
    entries: NDArray[np.float64],
    markers: list[NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Sum products of terms that start together, overlap, or are disjoint."""
    h = blocks.sum(axis=-1)
    dh = h @ waits.T
    second = np.zeros((_N90, _N90))
    earlier = np.zeros((_N90, 3))
    for k, (entry, terms) in enumerate(zip(entries, _TERMS, strict=True)):
        # Products starting together combine the exponents in each block.
        # Only the moment matrices populated for product codes are valid.
        same = ((entry @ blocks[_PRODUCT_CODES]) @ waits) @ h[_PRODUCT_CODES].T
        second += _pair_statistics(
            terms,
            terms,
            same[
                _PRODUCT_INDEX[np.add.outer(terms.left, terms.left)],
                _PRODUCT_INDEX[np.add.outer(terms.right, terms.right)],
            ],
        )
        if k < _BLOCKS - 1:
            adjacent = _shared_block_products(entry, waits, blocks, dh, k)
            second += adjacent + adjacent.T
        if k >= 2:
            # Earlier terms end at least one wait before the current term.
            earlier = earlier @ (waits @ blocks[0]) + entries[k - 2] @ markers[k - 2]
            disjoint = (earlier @ waits) @ markers[k].sum(axis=-1).T
            second += disjoint + disjoint.T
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


def _cycle_statistics(
    waits: NDArray[np.float64], blocks: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return within-cycle covariance plus exact serial covariance correction."""
    transition = waits @ blocks[0]
    powers = np.stack(
        [np.linalg.matrix_power(transition, k) for k in range(_BLOCKS + 1)]
    )
    cycle = powers[-1]
    stationary = _stationary(cycle[None])[0].real
    entries = stationary @ powers[:-1] @ waits

    markers: list[NDArray[np.float64]] = []
    joint = np.zeros((_N90, 3, 3))
    for k, terms in enumerate(_TERMS):
        # A marker transfers the state through one or two blocks carrying a
        # statistic factor, conditional on the state before the first read.
        transfers = blocks[terms.left]
        span = min(2, _BLOCKS - k)
        if span == 2:
            transfers = transfers @ waits @ blocks[terms.right]
        marker = (terms.coefficients @ transfers.reshape(-1, 9)).reshape(_N90, 3, 3)
        markers.append(marker)
        joint += powers[k] @ waits @ marker @ powers[_BLOCKS - k - span]

    conditional = joint.sum(axis=-1)
    at_end = stationary @ joint
    mean = at_end.sum(axis=-1)
    second = _cycle_second_moment(waits, blocks, entries, markers)
    within = second - np.outer(mean, mean)

    # Sum all positive cycle lags using the Markov fundamental matrix.
    # Restrict to stationary support: an isolated f makes the unused
    # part of the system singular.
    active = stationary > 0.0
    serial = _serial_transfer(cycle[np.ix_(active, active)], stationary[active])
    lag = at_end[:, active] @ serial @ conditional[:, active].T
    return within, lag + lag.T


def long_run_covariances(
    readout: NDArray[np.float64], waiting: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Exact N90 covariance per wait, including all inter-cycle lags."""
    blocks = _block_moments(readout, 8, _PRODUCT_CODES).real
    covariances = []
    for wait in waiting:
        within, serial = _cycle_statistics(wait, blocks)
        covariances.append(within + serial)
    return np.stack(covariances)
