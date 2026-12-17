"""Readout-chain moments and transition calculations shared by analysis fits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from itertools import product
from math import comb, factorial

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_sweep import (
    collect_operators,
    collect_rewards,
    gather_reward_rows,
    power_and_prefix,
    splice_segments,
)
from .readout_chain_stats import READOUT_CHAIN_STATISTICS

_PROBABILITY_ATOL = 1e-12

type _Real = NDArray[np.float64]
type _Complex = NDArray[np.complex128]
type _Index = NDArray[np.intp]
type _Power = tuple[int, int]
type _Monomial = tuple[int, int, int, int]
type _Polynomial = dict[_Monomial, complex]
type _Parts = tuple[_Polynomial, _Polynomial]
type _Term = tuple[float, _Polynomial, _Polynomial]


@dataclass(frozen=True)
class ReadoutParameters:
    """One readout shared by all points, in a common two- or three-state order."""

    centers: NDArray[np.complex128]
    """Shape (states,). Finite IQ center of each state, in readout units."""

    generator: NDArray[np.float64]
    """Shape (states, states). Rate times window length, with nonnegative
    off-diagonals and zero row sums.
    """

    flip: NDArray[np.float64]
    """Shape (states, states). Row-stochastic post-window flip probabilities."""

    noise_power: float
    """Finite E|noise|², nonnegative, in squared readout units.
    Noise is independent circular, zero-mean Gaussian on each read.
    """


@dataclass(frozen=True)
class ReadoutSchedule:
    """Transitions and exposure for one sweep repeated from the same population."""

    between_pairs: NDArray[np.float64]
    """Shape (points, states, states). Row-stochastic transitions immediately
    before each pair of reads, in acquisition order. No wait within a pair.
    """

    initial: NDArray[np.float64]
    """Shape (states,). Normalized population before the first transition."""

    block_counts: NDArray[np.int64]
    """Shape (points,). Counts of two-read blocks, summed over rounds."""

    pair_counts: NDArray[np.int64]
    """Shape (points,). Counts of adjacent blocks at the same point and round.
    The difference from block_counts is the (common) number of rounds.
    """


@dataclass(frozen=True)
class ReadoutChainDirections:
    """Derivatives of the physical inputs in one common parameter order."""

    centers: _Complex
    """Shape (parameters, states). Complex center derivatives."""

    generator: _Real
    """Shape (parameters, states, states). Derivatives of the window generator."""

    flip: _Real
    """Shape (parameters, states, states). Derivatives of the post-window flip."""

    noise_power: _Real
    """Shape (parameters,). Derivatives of E|noise|²."""

    between_pairs: _Real
    """Shape (parameters, points, states, states). Between-pair derivatives."""

    initial: _Real
    """Shape (parameters, states). Derivatives of the initial population."""


@dataclass(frozen=True)
class ReadoutDifferentials:
    """Readout-only directions for the internal sweep evaluator."""

    centers: _Complex
    generator: _Real
    flip: _Real
    noise_power: _Real


@dataclass(frozen=True)
class FiniteSumsJacobian:
    """Expected sums and their first derivatives for the complete sweep."""

    sums: _Real
    """Shape (points, 49). Expectations summed over rounds."""

    jacobian: _Real
    """Shape (points, 49, parameters). Derivatives in the supplied order."""


def finite_sums(readout: ReadoutParameters, schedule: ReadoutSchedule) -> _Real:
    """Return (points, 49) model sums in the order of readout_chain_round_sums.

    Use the supplied readout and between-pair transitions in acquisition order.
    Each round starts at schedule.initial; later points inherit the previous
    point's end population. Adjacent pairs stay within a point and a round.
    Raise ValueError for invalid readout, schedules or counts that do not
    describe equal-length rounds at each point and a common number of rounds.
    """
    return _evaluate_sweep(readout, schedule, None).sums


def finite_sums_jacobian(
    readout: ReadoutParameters,
    schedule: ReadoutSchedule,
    directions: ReadoutChainDirections,
) -> FiniteSumsJacobian:
    """Return finite_sums and its Jacobian with respect to the given directions.

    Each leading row of directions gives the derivative of every physical
    input with respect to one real parameter; use zero for fixed inputs.
    Counts are discrete and never differentiated. Use finite derivatives with
    the declared shapes, or the function raises ValueError. The readout and
    schedule have the same requirements as finite_sums.
    """
    return _evaluate_sweep(readout, schedule, directions)


class ReadoutCovarianceUnavailable(ValueError):
    """A valid readout chain has no unique stationary law for its covariance."""


def long_run_covariances(readout: ReadoutParameters, between_pairs: _Real) -> _Real:
    """Return (points, 49, 49) covariances of stationary sums per block.

    Pass the common readout and one row-stochastic (states, states) transition
    before each two-read block at each point, as in ReadoutSchedule. Returns
    the limit of the covariance of the sum divided by the block count, including
    lagged covariance from the chain and from overlapping neighboring pairs.
    Point boundaries and cross-point covariance are not part of this limit.
    Raise ValueError for invalid inputs or ReadoutCovarianceUnavailable if a
    point's spanning-tree weights sum to zero (no unique stationary law).
    Block diagonals are assumed positive; no separate mixing test is run.
    """
    states = _require_readout(readout)
    _require_between_pairs(between_pairs, states)
    plan = _covariance_plan()
    # No parameter directions are needed for the covariance.
    block_ops = _block_operators(readout, plan.operators, None).value
    count = len(_features().polynomials)
    singles = between_pairs[:, None] @ block_ops[:count]
    trees = np.stack([_tree_weights(point[0]) for point in singles])
    totals = trees.sum(axis=-1)
    for point, total in enumerate(totals):
        if total == 0:
            raise ReadoutCovarianceUnavailable(
                f"Block chain at point {point} has no unique stationary distribution"
            )
    joint = block_ops[count:][plan.joint]
    return np.stack(
        [
            _point_covariance(operators, drive @ joint, weights, float(total))
            for operators, drive, weights, total in zip(
                singles, between_pairs, trees, totals, strict=True
            )
        ]
    )


def finite_covariance(
    readout: ReadoutParameters, between_pairs: _Real, initial: _Real, blocks: int
) -> _Real:
    """Return the 49×49 covariance of one segment's statistic sums.

    Apply row-stochastic between_pairs (states, states) before each two-read
    block, including the first. Use the identity for zero wait. The initial
    probability vector (states,) is the population before the first wait.
    Both arrays follow readout.centers order. Count adjacent pairs only within
    the segment, in readout_chain_round_sums order. Add the returned matrices
    for independent rounds. Raise ValueError for invalid inputs or blocks < 2.
    """
    states = _require_readout(readout)
    if between_pairs.shape != (states, states):
        raise ValueError("Expected one between-pair transition matching the states")
    _require_transition(between_pairs)
    _require_distribution(initial, states)
    if blocks < 2:
        raise ValueError("A finite covariance needs at least two blocks")
    plan = _covariance_plan()
    # Apply one wait per block, even for products that share that block.
    operators = between_pairs @ _block_operators(readout, plan.operators, None).value
    count = len(_features().polynomials)
    return _finite_point_covariance(
        operators[:count], operators[count:][plan.joint], initial, blocks
    )


def projected_pair_moments(
    readout: ReadoutParameters, angle: float
) -> tuple[_Real, _Real, _Real]:
    """Return two-read transition, first and second projected pair-mean operators.

    The pair has no internal wait. Entries are conditional on the start state
    and joint with the end state. Project IQ onto the unit axis at angle radians.
    Raise ValueError for invalid readout parameters or a nonfinite angle.
    """
    _require_readout(readout)
    if not np.isfinite(angle):
        raise ValueError("Projection angle must be finite")
    raw, _ = _window_moments(readout, 2, None)
    by_power = dict(zip(_lift_plan(2).powers, raw, strict=True))
    rotation = np.exp(-1j * angle)
    transfer = by_power[0, 0].real
    mean = (rotation * by_power[1, 0]).real
    square = ((rotation**2 * by_power[2, 0]).real + by_power[1, 1].real) / 2
    return (
        transfer @ transfer,
        (transfer @ mean + mean @ transfer) / 2,
        (transfer @ square + 2 * mean @ mean + square @ transfer) / 4,
    )


def _evaluate_sweep(
    readout: ReadoutParameters,
    schedule: ReadoutSchedule,
    directions: ReadoutChainDirections | None,
) -> FiniteSumsJacobian:
    states = _require_readout(readout)
    rounds, lengths = _require_schedule(schedule, states)
    if directions is not None:
        _require_directions(directions, states, len(lengths))
    readout_directions = (
        ReadoutDifferentials(
            directions.centers,
            directions.generator,
            directions.flip,
            directions.noise_power,
        )
        if directions is not None
        else None
    )
    blocks = _block_operators(readout, _mean_plan(), readout_directions)
    return sweep_from_blocks(
        blocks,
        schedule,
        (rounds, lengths),
        directions.between_pairs if directions is not None else None,
        directions.initial if directions is not None else None,
    )


def sweep_from_blocks(
    blocks: BlockOperators,
    schedule: ReadoutSchedule,
    exposure: tuple[int, NDArray[np.int64]],
    d_wait: _Real | None,
    d_initial: _Real | None,
    *,
    separate_directions: bool = False,
) -> FiniteSumsJacobian:
    """Internal fast path for a validated schedule and reusable readout operators."""
    rounds, lengths = exposure
    wait = schedule.between_pairs
    bank = _pack_blocks(blocks.value)
    value = wait @ bank
    if d_wait is None:
        grad = np.empty((0, *value.shape))
    else:
        bank_grad = _pack_blocks(blocks.grad)[:, None]
        # In fit coordinates the readout and wait directions are disjoint. Write
        # them straight into the packed bank, without copying and transposing it.
        if separate_directions:
            n_read = len(bank_grad)
            grad = np.empty((n_read + len(d_wait), *value.shape))
            np.matmul(wait, bank_grad, out=grad[:n_read])
            np.matmul(d_wait, bank, out=grad[n_read:])
        else:
            grad = d_wait @ bank + wait @ bank_grad
    states = schedule.initial.size
    if d_initial is None:
        d_initial = np.empty((0, states))
    sums, derivative = splice_segments(
        (value[..., :states], np.ascontiguousarray(grad[..., :states].swapaxes(0, 1))),
        lengths,
        (schedule.initial, d_initial),
        _sweep_rewards(value, grad, _sweep_reward_plan()),
        pair_moments(),
    )
    return FiniteSumsJacobian(rounds * sums, rounds * derivative.transpose(1, 2, 0))


def _pack_blocks(blocks: _Real) -> _Real:
    """Pack all block operators as columns of one wait-multiplication bank."""
    operators, states, _ = blocks.shape[-3:]
    return blocks.swapaxes(-3, -2).reshape(
        (*blocks.shape[:-3], states, operators * states)
    )


def _sweep_rewards(
    value: _Real, grad: _Real, plan: _SweepRewardPlan
) -> tuple[_Real, _Real]:
    points, states, _ = value.shape
    params, terms = len(grad), len(plan.left)
    left, right = gather_reward_rows(value[None], plan.left, plan.right)
    d_left, d_right = gather_reward_rows(grad, plan.left, plan.right)
    # Preserve the size and order of the small matrix products, which affect
    # rounding along the fit path.
    products = np.empty((1 + params, points, terms, states))
    for group, (start, stop) in enumerate(plan.ranges):
        rows = left[0, :, start:stop].reshape((points, -1, states))
        rhs = right[0, :, group]
        products[0, :, start:stop] = (rows @ rhs).reshape((points, -1, states))
        if params:
            d_rows = d_left[:, :, start:stop].reshape((params, points, -1, states))
            d_rhs = d_right[:, :, group]
            products[1:, :, start:stop] = (d_rows @ rhs + rows @ d_rhs).reshape(
                (params, points, -1, states)
            )
    rewards = collect_rewards(products, plan.indices, plan.weights)
    return rewards[0], rewards[1:]


def gth_stationary(
    transition: NDArray[np.float64], thermal: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the stationary row distribution of a two- or three-state chain.

    Pass a finite nonnegative row-stochastic (states, states) transition and a
    normalized nonnegative thermal population of shape (states,). If the sum
    of directed spanning tree weights is zero, return a copy of thermal.
    Raise ValueError for invalid shapes, probabilities or row sums.
    """
    if transition.shape not in ((2, 2), (3, 3)):
        raise ValueError("Expected a two- or three-state transition matrix")
    _require_transition(transition)
    _require_distribution(thermal, len(transition))
    weights = _tree_weights(transition)
    total = weights.sum()
    return weights / total if total > 0 else thermal.copy()


def _require_transition(transition: NDArray[np.float64]) -> None:
    if (
        not np.isfinite(transition).all()
        or np.any(transition < 0)
        or not np.allclose(transition.sum(axis=-1), 1, rtol=0, atol=_PROBABILITY_ATOL)
    ):
        raise ValueError("Transitions must be nonnegative and rows must sum to one")


def _require_distribution(population: NDArray[np.float64], states: int) -> None:
    if (
        population.shape != (states,)
        or not np.isfinite(population).all()
        or np.any(population < 0)
        or not np.isclose(population.sum(), 1, rtol=0, atol=_PROBABILITY_ATOL)
    ):
        raise ValueError("Population must be nonnegative, normalized and match states")


def _tree_weights(transition: _Real) -> _Real:
    """Sum the weights of directed spanning trees rooted at each state."""
    if len(transition) == 2:
        return transition[[1, 0], [0, 1]]
    a, b, c, d, e, f = transition[[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]]
    return np.array([c * (e + f) + d * e, a * (e + f) + b * f, b * (c + d) + a * d])


def _require_readout(readout: ReadoutParameters) -> int:
    states = readout.centers.size
    if (
        states not in (2, 3)
        or readout.centers.shape != (states,)
        or not np.isfinite(readout.centers).all()
    ):
        raise ValueError("Expected two or three finite readout centers")
    if not np.isfinite(readout.noise_power) or readout.noise_power < 0:
        raise ValueError("Readout noise power must be finite and nonnegative")
    if readout.flip.shape != (states, states) or readout.generator.shape != (
        states,
        states,
    ):
        raise ValueError("Readout matrices must match the number of centers")
    _require_transition(readout.flip)
    generator = readout.generator
    off_diagonal = generator[~np.eye(states, dtype=bool)]
    if (
        not np.isfinite(generator).all()
        or np.any(off_diagonal < 0)
        or not np.allclose(generator.sum(axis=1), 0, rtol=0, atol=_PROBABILITY_ATOL)
    ):
        raise ValueError(
            "Readout generator must have nonnegative off-diagonals and zero row sums"
        )
    return states


def _require_between_pairs(between_pairs: _Real, states: int) -> None:
    if (
        between_pairs.ndim != 3
        or between_pairs.shape[1:] != (states, states)
        or len(between_pairs) == 0
    ):
        raise ValueError(
            "Expected between-pair transitions (points, states, states) with points > 0"
        )
    _require_transition(between_pairs)


def _require_schedule(
    schedule: ReadoutSchedule, states: int
) -> tuple[int, NDArray[np.int64]]:
    require_schedule_probabilities(schedule, states)
    return round_lengths(
        schedule.block_counts, schedule.pair_counts, len(schedule.between_pairs)
    )


def require_schedule_probabilities(schedule: ReadoutSchedule, states: int) -> None:
    """Validate the transition and initial population arrays, independent of counts."""
    _require_between_pairs(schedule.between_pairs, states)
    _require_distribution(schedule.initial, states)


def round_lengths(
    blocks: NDArray[np.int64], pairs: NDArray[np.int64], points: int
) -> tuple[int, NDArray[np.int64]]:
    """Validate counts and return the common round count and each segment length.

    Both vectors have shape (points,). Pairs may be zero, but each point
    must have at least one block per round. Raise ValueError otherwise.
    """
    shape = (points,)
    if (
        points <= 0
        or blocks.shape != shape
        or pairs.shape != shape
        or not np.issubdtype(blocks.dtype, np.signedinteger)
        or not np.issubdtype(pairs.dtype, np.signedinteger)
        or np.any(pairs < 0)
        or np.any(blocks <= pairs)
    ):
        raise ValueError("Each point must have integer counts with blocks > pairs >= 0")
    rounds = blocks - pairs
    count = int(rounds[0])
    if np.any(rounds != count) or np.any(blocks % count):
        raise ValueError(
            "Counts must describe whole blocks per round and the same rounds at every point"
        )
    return count, blocks // count


def _require_directions(
    directions: ReadoutChainDirections, states: int, points: int
) -> None:
    count = directions.noise_power.size
    for array, shape in (
        (directions.centers, (count, states)),
        (directions.generator, (count, states, states)),
        (directions.flip, (count, states, states)),
        (directions.noise_power, (count,)),
        (directions.between_pairs, (count, points, states, states)),
        (directions.initial, (count, states)),
    ):
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError("Directions must be finite and share one parameter axis")


@dataclass(frozen=True)
class BlockOperators:
    """Two-read polynomial operators and their readout derivatives."""

    value: _Real
    grad: _Real


def _multiply(left: _Polynomial, right: _Polynomial) -> _Polynomial:
    result: _Polynomial = {}
    for (a, b, c, d), x in left.items():
        for (e, f, g, h), y in right.items():
            key = (a + e, b + f, c + g, d + h)
            result[key] = result.get(key, 0) + x * y
    return {key: value for key, value in result.items() if value}


def _conjugate(polynomial: _Polynomial) -> _Polynomial:
    return {(b, a, d, c): w.conjugate() for (a, b, c, d), w in polynomial.items()}


def _parts(polynomial: _Polynomial) -> _Parts:
    conjugate = _conjugate(polynomial)
    real: _Polynomial = {}
    imag: _Polynomial = {}
    for key in sorted(polynomial.keys() | conjugate.keys()):
        value = polynomial.get(key, 0)
        reflected = conjugate.get(key, 0)
        if value + reflected:
            real[key] = (value + reflected) / 2
        if value - reflected:
            imag[key] = (value - reflected) / 2j
    return real, imag


def _paired_parts(left: _Parts, right: _Parts) -> list[list[_Term]]:
    a, b = left
    c, d = right
    # Re/Im(left * conj(right)), then Re/Im(left * right).
    return [
        [(1, a, c), (1, b, d)],
        [(1, b, c), (-1, a, d)],
        [(1, a, c), (-1, b, d)],
        [(1, a, d), (1, b, c)],
    ]


def _feature_polynomials() -> Iterable[tuple[bool, list[_Term]]]:
    """Expand the IQ statistics into per-block polynomials, in storage order."""
    one: _Polynomial = {(0, 0, 0, 0): 1}
    first: _Polynomial = {(1, 0, 0, 0): 1}
    second: _Polynomial = {(0, 0, 1, 0): 1}
    raw_first = (first, _multiply(first, first))
    raw_second = (second, _multiply(second, second))
    mean = [
        {(j, 0, k - j, 0): comb(k, j) / 2**k for j in range(k + 1)} for k in range(1, 5)
    ]
    mean_parts = [_parts(p) for p in mean]
    for order in (2, 3):
        for component in mean_parts[order]:
            yield False, [(1, component, one)]
    for i, j in product(range(2), repeat=2):
        for terms in _paired_parts(mean_parts[i], mean_parts[j]):
            yield True, terms
    for left, right in product(raw_first, raw_second):
        for other in (_conjugate(right), right):
            for component in _parts(_multiply(left, other)):
                yield False, [(1, component, one)]
    for polynomial in (*raw_first, *raw_second):
        for component in _parts(polynomial):
            yield False, [(1, component, one)]
    difference: _Polynomial = {(1, 0, 0, 0): 1, (0, 0, 1, 0): -1}
    yield False, [(1, _multiply(difference, _conjugate(difference)), one)]
    for terms in _paired_parts(mean_parts[0], mean_parts[2]):
        yield True, terms


@dataclass(frozen=True)
class _FeaturePlan:
    """Compiled factorization of statistics into products over two blocks."""

    polynomials: tuple[_Polynomial, ...]
    left: _Index
    right: _Index
    collect: _Real
    paired: NDArray[np.bool_]


@cache
def _features() -> _FeaturePlan:
    polynomials: list[_Polynomial] = [{(0, 0, 0, 0): 1}]
    left, right, owner, signs, paired = [], [], [], [], []
    for i, (is_pair, terms) in enumerate(_feature_polynomials()):
        paired.append(is_pair)
        for sign, a, b in terms:
            for polynomial in (a, b):
                if polynomial not in polynomials:
                    polynomials.append(polynomial)
            left.append(polynomials.index(a))
            right.append(polynomials.index(b))
            owner.append(i)
            signs.append(sign)
    collect = np.zeros((READOUT_CHAIN_STATISTICS, len(signs)))
    collect[owner, np.arange(len(signs))] = signs
    return _FeaturePlan(
        tuple(polynomials), np.array(left), np.array(right), collect, np.array(paired)
    )


def pair_moments() -> NDArray[np.bool_]:
    """Return the mask of statistics counted per adjacent pair; do not modify it."""
    return _features().paired


@dataclass(frozen=True)
class _SweepRewardPlan:
    left: _Index
    right: _Index
    ranges: tuple[tuple[int, int], ...]
    indices: _Index
    weights: _Real


@cache
def _sweep_reward_plan() -> _SweepRewardPlan:
    features = _features()
    terms = np.stack((features.right, features.left), axis=-1)
    unique, inverse = np.unique(terms, axis=0, return_inverse=True)
    collect = np.zeros((READOUT_CHAIN_STATISTICS, len(unique)))
    np.add.at(collect.T, inverse, features.collect.T)
    right, left = unique.T
    ids, starts, counts = np.unique(right, return_index=True, return_counts=True)
    ranges = tuple((int(i), int(i + n)) for i, n in zip(starts, counts, strict=True))
    indices, weights = _nonzero_terms(collect)
    return _SweepRewardPlan(left, ids, ranges, indices, weights)


def _nonzero_terms[T: (np.float64, np.complex128)](
    coefficients: NDArray[T],
) -> tuple[_Index, NDArray[T]]:
    """Pack nonzero coefficients by row, keeping their original order."""
    width = int(np.max(np.count_nonzero(coefficients, axis=1)))
    indices = np.full((len(coefficients), width), -1, dtype=np.intp)
    weights = np.zeros(indices.shape, dtype=coefficients.dtype)
    for f, row in enumerate(coefficients):
        used = np.flatnonzero(row)
        indices[f, : len(used)] = used
        weights[f, : len(used)] = row[used]
    return indices, weights


@dataclass(frozen=True)
class _LiftPlan:
    """Index tables for the bivariate Taylor coefficients of a read window."""

    powers: tuple[_Power, ...]
    adjacencies: tuple[tuple[_Index, _Index], ...]
    factors: _Real
    products: _Index
    starts: _Index


@cache
def _lift_plan(degree: int) -> _LiftPlan:
    powers = tuple((a, d - a) for d in range(degree + 1) for a in range(d + 1))
    index = {key: i for i, key in enumerate(powers)}
    adjacencies = []
    for da, db in ((1, 0), (0, 1)):
        source, target = zip(
            *(
                (index[a, b], i)
                for a, b in powers
                if (i := index.get((a + da, b + db))) is not None
            ),
            strict=True,
        )
        adjacencies.append(
            (np.asarray(source, dtype=np.intp), np.asarray(target, dtype=np.intp))
        )
    factors = np.array([factorial(a) * factorial(b) for a, b in powers], dtype=float)
    terms = [
        (k, index[i, j], index[a - i, b - j])
        for k, (a, b) in enumerate(powers)
        for i in range(a + 1)
        for j in range(b + 1)
    ]
    owners, *products = np.array(terms, dtype=np.intp).T
    return _LiftPlan(
        powers,
        tuple(adjacencies),
        factors,
        np.stack(products),
        np.unique(owners, return_index=True)[1],
    )


def _occupation_moments(
    readout: ReadoutParameters,
    plan: _LiftPlan,
    directions: ReadoutDifferentials | None,
) -> tuple[_Complex, _Complex]:
    """Return the Van Loan moments and their derivatives before noise and flips.

    Work in the truncated bivariate polynomial ring. At scaled infinity norm
    <= 1/2, Taylor order 16 has a remainder below 4e-20 before squaring.
    """
    bound = np.linalg.norm(readout.generator, np.inf) + 2 * np.max(
        np.abs(readout.centers)
    )
    squares = int(np.ceil(np.log2(max(1.0, 2 * bound))))
    scale = 2.0**-squares
    if directions is None:
        active = np.empty(0, dtype=bool)
        lift_directions = None
    else:
        # Flips and noise enter after the occupation calculation. Do not
        # evaluate a Taylor recurrence for their all-zero lift directions.
        active = np.any(directions.generator, axis=(1, 2)) | np.any(
            directions.centers, axis=1
        )
        lift_directions = ReadoutDifferentials(
            directions.centers[active],
            directions.generator[active],
            directions.flip[active],
            directions.noise_power[active],
        )
    result, derivative = _scaled_lift(readout, plan, lift_directions, scale)
    left, right = plan.products
    for _ in range(squares):
        a, b = result[left], result[right]
        if len(derivative):
            derivative = np.add.reduceat(
                derivative[:, left] @ b + a @ derivative[:, right], plan.starts, axis=1
            )
        result = np.add.reduceat(a @ b, plan.starts, axis=0)
    result *= plan.factors[:, None, None]
    derivative *= plan.factors[:, None, None]
    if directions is not None and not np.all(active):
        full_derivative = np.zeros((len(active), *result.shape), dtype=complex)
        full_derivative[active] = derivative
        derivative = full_derivative
    return result, derivative


def _scaled_lift(
    readout: ReadoutParameters,
    plan: _LiftPlan,
    directions: ReadoutDifferentials | None,
    scale: float,
) -> tuple[_Complex, _Complex]:
    """Sum the scaled, truncated matrix exponential and its first derivatives."""
    generator = (scale * readout.generator).astype(np.complex128)
    states = len(generator)
    centers = scale * np.stack((readout.centers, readout.centers.conj()))
    d_generator = (
        (scale * directions.generator).astype(np.complex128)
        if directions is not None
        else np.empty((0, states, states), dtype=complex)
    )
    d_centers = (
        scale * np.stack((directions.centers, directions.centers.conj()), axis=1)
        if directions is not None
        else np.empty((0, 2, states), dtype=complex)
    )
    term: _Complex = np.zeros((len(plan.powers), states, states), dtype=complex)
    term[0] = np.eye(states)
    d_term: _Complex = np.zeros((len(d_generator), *term.shape), dtype=complex)
    result, derivative = term.copy(), d_term.copy()
    for order in range(1, 17):
        rows = term.reshape((-1, states))
        next_term = (rows @ generator).reshape(term.shape)
        next_derivative: _Complex | None = None
        if len(d_generator):
            next_derivative = (d_term.reshape((-1, states)) @ generator).reshape(
                d_term.shape
            )
            next_derivative += (rows @ d_generator).reshape(d_term.shape)
        # A variable gives one contribution per target; the two can share targets.
        for variable, (source, target) in enumerate(plan.adjacencies):
            # Multiplication by a diagonal center matrix just scales columns.
            next_term[target] += term[source] * centers[variable]
            if next_derivative is not None:
                next_derivative[:, target] += (
                    d_term[:, source] * centers[variable]
                    + term[source] * d_centers[:, variable, None, None, :]
                )
        next_term /= order
        term = next_term
        result += term
        if next_derivative is not None:
            next_derivative /= order
            d_term = next_derivative
            derivative += d_term
    return result, derivative


def _window_moments(
    readout: ReadoutParameters, degree: int, directions: ReadoutDifferentials | None
) -> tuple[_Complex, _Complex]:
    plan = _lift_plan(degree)
    raw, d_raw = _occupation_moments(readout, plan, directions)
    index = {key: i for i, key in enumerate(plan.powers)}
    moments, d_moments = raw.copy(), d_raw.copy()
    noise = readout.noise_power
    d_noise = directions.noise_power if directions is not None else np.empty(0)
    for i, (a, b) in enumerate(plan.powers):
        for k in range(1, min(a, b) + 1):
            source = index[a - k, b - k]
            coefficient = comb(a, k) * comb(b, k) * factorial(k)
            weight = coefficient * noise**k
            d_weight = coefficient * k * noise ** (k - 1) * d_noise[:, None, None]
            moments[i] += weight * raw[source]
            d_moments[:, i] += weight * d_raw[:, source] + raw[source] * d_weight
    d_flip = (
        directions.flip
        if directions is not None
        else np.empty((0, *readout.flip.shape))
    )
    return moments @ readout.flip, d_moments @ readout.flip + moments @ d_flip[:, None]


@dataclass(frozen=True)
class _BlockPlan:
    """One-read moment indices and coefficients for a set of block polynomials."""

    degree: int
    first: _Index
    second: _Index
    indices: _Index
    weights: _Complex


@cache
def _mean_plan() -> _BlockPlan:
    return _compile_polynomials(_features().polynomials)


def _compile_polynomials(polynomials: tuple[_Polynomial, ...]) -> _BlockPlan:
    keys = sorted({key for polynomial in polynomials for key in polynomial})
    degree = max(max(a + b, c + d) for a, b, c, d in keys)
    index = {power: i for i, power in enumerate(_lift_plan(degree).powers)}
    first = np.array([index[a, b] for a, b, _, _ in keys])
    second = np.array([index[c, d] for _, _, c, d in keys])
    coefficients = np.array(
        [[polynomial.get(key, 0) for key in keys] for polynomial in polynomials],
        dtype=complex,
    )
    indices, weights = _nonzero_terms(coefficients)
    return _BlockPlan(degree, first, second, indices, weights)


def readout_operators(
    readout: ReadoutParameters, directions: ReadoutDifferentials | None
) -> BlockOperators:
    """Validate one readout and build its reusable finite-sweep operators."""
    _require_readout(readout)
    return _block_operators(readout, _mean_plan(), directions)


def _block_operators(
    readout: ReadoutParameters,
    plan: _BlockPlan,
    directions: ReadoutDifferentials | None,
) -> BlockOperators:
    """Return E[polynomial; end state | start state] and derivatives across two reads."""
    moments, d_moments = _window_moments(readout, plan.degree, directions)
    a, b = moments[plan.first], moments[plan.second]
    products = a @ b
    d_products = d_moments[:, plan.first] @ b + a @ d_moments[:, plan.second]
    return BlockOperators(
        collect_operators(products[None], plan.indices, plan.weights)[0],
        collect_operators(d_products, plan.indices, plan.weights),
    )


@dataclass(frozen=True)
class _CovariancePlan:
    """Moment operators for individual polynomials and products on the same block."""

    operators: _BlockPlan
    joint: _Index


@cache
def _covariance_plan() -> _CovariancePlan:
    singles = _features().polynomials
    left, right = np.tril_indices(len(singles))
    products = tuple(
        _multiply(singles[a], singles[b]) for a, b in zip(left, right, strict=True)
    )
    joint = np.empty((len(singles), len(singles)), dtype=np.intp)
    joint[left, right] = joint[right, left] = np.arange(len(products))
    return _CovariancePlan(_compile_polynomials(singles + products), joint)


def _point_covariance(
    singles: _Real, joint: _Real, trees: _Real, total: float
) -> _Real:
    """Sum lag covariances for one stationary point."""
    stationary = trees / total
    features = _features()
    left, right = features.left, features.right
    # Lag zero shares both blocks; lag one shares only the middle block.
    zero = np.einsum(
        "i,abij,abjk->ab",
        stationary,
        joint[left[:, None], left],
        joint[right[:, None], right],
    )
    one = np.einsum(
        "ai,abij,bj->ab",
        stationary @ singles[left],
        joint[right[:, None], left],
        singles[right].sum(axis=-1),
    )
    collect = features.collect
    reward = np.einsum("ft,tij->fij", collect, singles[left] @ singles[right])
    after_reward = stationary @ reward
    expected = after_reward.sum(axis=-1)
    outer = np.outer(expected, expected)
    at_zero = collect @ zero @ collect.T - outer
    # From lag two onward the two rewards are disjoint, with M^(lag-2)
    # between their supports. Centering by the stationary projector sums them.
    tail = _centered_lag_tail(singles[0], stationary, trees)
    forward = (
        collect @ one @ collect.T - outer + after_reward @ tail @ reward.sum(axis=-1).T
    )
    return (at_zero + at_zero.T) * 0.5 + forward + forward.T


def _finite_point_covariance(
    operators: _Real, joint: _Real, initial: _Real, blocks: int
) -> _Real:
    features = _features()
    m = operators[0]
    power, prefix = power_and_prefix(m, blocks - 2)
    last_pair = initial @ power
    last = last_pair @ m
    early_pairs = initial @ prefix
    all_pairs = early_pairs + last_pair

    # Append the constant polynomial to both blocks. Subtract the expected sum
    # per term before accumulating second moments, so the final subtraction
    # does not compare two large uncentered second moments.
    left, right = np.r_[features.left, 0], np.r_[features.right, 0]
    head, tail = operators[left], operators[right]
    products = head @ tail
    single = (~features.paired)[:, None]
    uncentered = features.collect
    expected = (
        all_pairs @ (uncentered @ products[:-1].sum(axis=-1)).T
        + last @ ((uncentered * single) @ head[:-1].sum(axis=-1)).T
    )
    collect = np.column_stack((uncentered, -expected / (blocks - features.paired)))
    # There is no next block at the end, so keep only single-block rewards.
    terminal = collect * single
    reward = np.einsum("fa,aij->fij", collect, products)
    end_reward = np.einsum("fa,aij->fij", terminal, head)
    mean = all_pairs @ reward.sum(axis=-1).T + last @ end_reward.sum(axis=-1).T
    shared = joint[right[:, None], left]

    def gather(row: _Real, products: _Real, rows: _Real, cols: _Real) -> _Real:
        return rows @ np.einsum("i,abij->ab", row, products) @ cols.T

    # Multiply polynomials before taking expectations when rewards share a block.
    same = gather(
        all_pairs,
        joint[left[:, None], left] @ joint[right[:, None], right],
        collect,
        collect,
    ) + gather(last, joint[left[:, None], left], terminal, terminal)
    adjacent = gather(
        early_pairs, head[:, None] @ shared @ tail[None, :], collect, collect
    ) + gather(last_pair, head[:, None] @ shared, collect, terminal)

    # For disjoint rewards, the lifted upper-right blocks sum M**i H M**j.
    # The power gives i+j=L−3 (second reward is terminal); the prefix gives i+j≤L−4.
    n = len(m)
    lift = np.zeros((len(reward), 2 * n, 2 * n))
    lift[:, :n, :n] = lift[:, n:, n:] = m
    lift[:, :n, n:] = reward
    power, spread = power_and_prefix(lift, blocks - 2)
    disjoint = (initial @ spread[:, :n, n:]) @ reward.sum(axis=-1).T + (
        initial @ power[:, :n, n:]
    ) @ end_reward.sum(axis=-1).T
    forward = adjacent + disjoint
    return (same + same.T) / 2 + forward + forward.T - np.outer(mean, mean)


def _centered_lag_tail(transition: _Real, stationary: _Real, trees: _Real) -> _Real:
    """Return the sum over k >= 0 of M^k minus the stationary projector.

    Ground one row of the Poisson equation (I - M)X = I - 1π, solve
    its principal minor, then center the solution to enforce πX = 0.
    Both the Laplacian and the minor's determinant use off-diagonals:
    subtracting the diagonal from 1 or taking a determinant by difference
    would lose digits at slow points.
    """
    states = len(transition)
    anchor = np.argmax(trees)
    kept = np.arange(states) != anchor
    rates = transition.copy()
    np.fill_diagonal(rates, 0)
    laplacian = np.diag(rates.sum(axis=-1)) - rates
    right = (np.eye(states) - stationary)[kept]
    if states == 3:
        a, b, c, d = laplacian[np.ix_(kept, kept)].ravel()
        right = np.array([[d, -b], [-c, a]]) @ right
    result = np.zeros_like(laplacian)
    result[kept] = right / trees[anchor]
    return result - stationary @ result
