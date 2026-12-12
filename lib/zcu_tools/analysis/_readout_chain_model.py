"""Readout-chain moments and transition calculations shared by analysis fits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from itertools import product
from math import comb, factorial

import numpy as np
from numpy.typing import NDArray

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
    features = _features()
    blocks = _block_operators(readout, _mean_plan(), directions)
    between_pairs = _Jet(
        schedule.between_pairs[:, None],
        directions.between_pairs[:, :, None]
        if directions is not None
        else np.empty((0, len(lengths), 1, states, states)),
    )
    transitions = between_pairs @ blocks
    left = _Jet(
        transitions.value[:, features.left], transitions.grad[:, :, features.left]
    )
    # Only row sums of the composed operators enter the expectation. Contract
    # the right operator before multiplying so neither the reward nor its
    # derivatives need a matrix for every feature term.
    right = _Jet(
        transitions.value.sum(axis=-1, keepdims=True)[:, features.right],
        transitions.grad.sum(axis=-1, keepdims=True)[:, :, features.right],
    )
    composed = left @ right
    rewards = _Jet(
        features.collect @ composed.value[..., 0],
        features.collect @ composed.grad[..., 0],
    )
    m = _Jet(transitions.value[:, 0], transitions.grad[:, :, 0])
    initial = _Jet(
        schedule.initial[None],
        directions.initial[:, None]
        if directions is not None
        else np.empty((0, 1, states)),
    )
    sums = _propagate_sweep(m, initial, rewards, lengths)
    return FiniteSumsJacobian(
        rounds * sums.value, rounds * sums.grad.transpose(1, 2, 0)
    )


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
    _require_between_pairs(schedule.between_pairs, states)
    _require_distribution(schedule.initial, states)
    return round_lengths(
        schedule.block_counts, schedule.pair_counts, len(schedule.between_pairs)
    )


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
class _Jet:
    """A real array and its first derivatives on a leading parameter axis."""

    value: _Real
    grad: _Real

    def __add__(self, other: _Jet) -> _Jet:
        return _Jet(self.value + other.value, self.grad + other.grad)

    def __matmul__(self, other: _Jet) -> _Jet:
        # Align the parameter axis even when only one operand is point-batched.
        extra = self.value.ndim - other.value.ndim
        left = self.grad
        right = other.grad
        if extra > 0:
            right = right.reshape((len(right), *(1,) * extra, *right.shape[1:]))
        elif extra < 0:
            left = left.reshape((len(left), *(1,) * -extra, *left.shape[1:]))
        return _Jet(
            self.value @ other.value,
            left @ other.value + self.value @ right,
        )

    def point(self, i: int) -> _Jet:
        """Select point i along the first value axis and the matching gradient axis."""
        return _Jet(self.value[i], self.grad[:, i])


def _geometric(transition: _Jet, length: int) -> tuple[_Jet, _Jet]:
    """Return the sum of powers below length and the power at length."""
    identity = _Jet(
        np.broadcast_to(np.eye(transition.value.shape[-1]), transition.value.shape),
        np.zeros_like(transition.grad),
    )
    if length == 0:
        return _Jet(
            np.zeros_like(transition.value), np.zeros_like(transition.grad)
        ), identity
    total, power = identity, transition
    for bit in bin(length)[3:]:
        total = total + power @ total
        power = power @ power
        if bit == "1":
            total = total + power
            power = power @ transition
    return total, power


def _segment_powers(m: _Jet, lengths: NDArray[np.int64]) -> tuple[_Jet, _Jet, _Jet]:
    """Return the pair sum, block sum and end power for each point and their derivatives."""
    pairs = _Jet(np.empty_like(m.value), np.empty_like(m.grad))
    blocks = _Jet(np.empty_like(m.value), np.empty_like(m.grad))
    end = _Jet(np.empty_like(m.value), np.empty_like(m.grad))
    for length in np.unique(lengths):
        # Batch the doubling steps for points with the same length.
        at_length = lengths == length
        transition = _Jet(m.value[at_length], m.grad[:, at_length])
        pair, last = _geometric(transition, int(length) - 1)
        block = pair + last
        power = last @ transition
        for output, result in ((pairs, pair), (blocks, block), (end, power)):
            output.value[at_length] = result.value
            output.grad[:, at_length] = result.grad
    return pairs, blocks, end


def _propagate_sweep(
    transition: _Jet, initial: _Jet, rewards: _Jet, lengths: NDArray[np.int64]
) -> _Jet:
    pairs, blocks, end = _segment_powers(transition, lengths)
    paired = _features().paired[:, None]
    sums = np.empty((len(lengths), READOUT_CHAIN_STATISTICS))
    derivative = np.empty((len(initial.grad), *sums.shape))
    population = initial
    for i in range(len(lengths)):
        pair_visits = population @ pairs.point(i)
        block_visits = population @ blocks.point(i)
        visits = np.where(paired, pair_visits.value, block_visits.value)
        d_visits = np.where(paired, pair_visits.grad, block_visits.grad)
        reward = rewards.point(i)
        sums[i] = (visits * reward.value).sum(axis=-1)
        derivative[:, i] = (d_visits * reward.value + visits * reward.grad).sum(axis=-1)
        population = population @ end.point(i)
    return _Jet(sums, derivative)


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


@dataclass(frozen=True)
class _LiftPlan:
    """Index tables for the bivariate Taylor coefficients of a read window."""

    powers: tuple[_Power, ...]
    source: _Index
    target: _Index
    monomials: _Index
    factors: _Real
    products: _Index
    starts: _Index


@cache
def _lift_plan(degree: int) -> _LiftPlan:
    powers = tuple((a, d - a) for d in range(degree + 1) for a in range(d + 1))
    index = {key: i for i, key in enumerate(powers)}
    adjacencies = [
        (index[a, b], target, variable)
        for a, b in powers
        for variable, key in enumerate(((a + 1, b), (a, b + 1)))
        if (target := index.get(key)) is not None
    ]
    factors = np.array([factorial(a) * factorial(b) for a, b in powers], dtype=float)
    terms = [
        (k, index[i, j], index[a - i, b - j])
        for k, (a, b) in enumerate(powers)
        for i in range(a + 1)
        for j in range(b + 1)
    ]
    source, target, variables = np.array(adjacencies, dtype=np.intp).T
    owners, *products = np.array(terms, dtype=np.intp).T
    return _LiftPlan(
        powers,
        source,
        target,
        variables,
        factors,
        np.stack(products),
        np.unique(owners, return_index=True)[1],
    )


def _occupation_moments(
    readout: ReadoutParameters,
    plan: _LiftPlan,
    directions: ReadoutChainDirections | None,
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
    result, derivative = _scaled_lift(readout, plan, directions, scale)
    left, right = plan.products
    for _ in range(squares):
        a, b = result[left], result[right]
        derivative = np.add.reduceat(
            derivative[:, left] @ b + a @ derivative[:, right], plan.starts, axis=1
        )
        result = np.add.reduceat(a @ b, plan.starts, axis=0)
    result *= plan.factors[:, None, None]
    derivative *= plan.factors[:, None, None]
    return result, derivative


def _scaled_lift(
    readout: ReadoutParameters,
    plan: _LiftPlan,
    directions: ReadoutChainDirections | None,
    scale: float,
) -> tuple[_Complex, _Complex]:
    """Sum the scaled, truncated matrix exponential and its first derivatives."""
    generator = scale * readout.generator
    states = len(generator)
    centers = scale * np.stack((readout.centers, readout.centers.conj()))
    d_generator = (
        scale * directions.generator
        if directions is not None
        else np.empty((0, states, states))
    )
    d_centers = (
        scale * np.stack((directions.centers, directions.centers.conj()), axis=1)
        if directions is not None
        else np.empty((0, 2, states), dtype=complex)
    )
    term = np.zeros((len(plan.powers), states, states), dtype=complex)
    term[0] = np.eye(states)
    d_term = np.zeros((len(d_generator), *term.shape), dtype=complex)
    result, derivative = term.copy(), d_term.copy()
    for order in range(1, 17):
        next_term = term @ generator
        next_derivative = d_term @ generator + term @ d_generator[:, None]
        # A variable gives one contribution per target; the two can share targets.
        for variable in (0, 1):
            indices = plan.monomials == variable
            source, target = plan.source[indices], plan.target[indices]
            # Multiplication by a diagonal center matrix just scales columns.
            next_term[target] += term[source] * centers[variable]
            next_derivative[:, target] += (
                d_term[:, source] * centers[variable]
                + term[source] * d_centers[:, variable, None, None, :]
            )
        term, d_term = next_term / order, next_derivative / order
        result += term
        derivative += d_term
    return result, derivative


def _window_moments(
    readout: ReadoutParameters, degree: int, directions: ReadoutChainDirections | None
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
    coefficients: _Complex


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
    return _BlockPlan(degree, first, second, coefficients)


def _block_operators(
    readout: ReadoutParameters,
    plan: _BlockPlan,
    directions: ReadoutChainDirections | None,
) -> _Jet:
    """Return E[polynomial; end state | start state] and derivatives across two reads."""
    moments, d_moments = _window_moments(readout, plan.degree, directions)
    a, b = moments[plan.first], moments[plan.second]
    products = a @ b
    d_products = d_moments[:, plan.first] @ b + a @ d_moments[:, plan.second]
    return _Jet(
        np.einsum("mk,kij->mij", plan.coefficients, products).real,
        np.einsum("mk,pkij->pmij", plan.coefficients, d_products).real,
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
