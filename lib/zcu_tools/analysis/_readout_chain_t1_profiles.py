"""Criterion-difference intervals for the labeled T1 readout-chain model."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from typing import Literal

import numpy as np
from scipy.special import expit

from ._profile_endpoint import (
    Endpoint,
    EndpointEvaluationError,
    EndpointFailure,
    EndpointProblem,
    solve_endpoint,
)
from ._readout_chain_gmm import Real
from ._readout_chain_t1_model import (
    NUMERICAL_FAILURES,
    StateFit,
    decay_time,
    decay_time_gradient,
    decode_readout,
)
from ._readout_chain_t1_wait import (
    decode_wait,
    population_log_odds,
    population_log_odds_gradient,
    population_mode_order,
    population_search_end,
)


class IntervalBound(StrEnum):
    """Which criterion-difference limits the fit determined."""

    TWO_SIDED_68 = "two_sided_68"  # Both endpoints are set.
    UPPER_95 = "upper_95"  # Only high is set.
    LOWER_95 = "lower_95"  # Only low is set.
    NOT_DETERMINED = "not_determined"  # Neither endpoint is set.


@dataclass(frozen=True)
class IntervalEstimate:
    """A point estimate with its criterion-difference interval or one-sided bound."""

    estimate: float
    """Point estimate in the quantity's units, even when no endpoint is known."""
    bound: IntervalBound
    """Interval kind, including which endpoints are available."""
    low: float | None
    """Lower endpoint in the estimate's units; None for an upper or undetermined bound."""
    high: float | None
    """Upper endpoint in the estimate's units; None for a lower or undetermined bound."""


@dataclass(frozen=True)
class ProfileTrial:
    """Best trial found below the fit's criterion in one profile pass."""

    x: Real
    j: float


@dataclass(frozen=True)
class FitIntervals:
    """Profile results with fixed thermal labels and lifetime branches."""

    t1: IntervalEstimate
    t1b: IntervalEstimate | None
    populations: Mapping[str, IntervalEstimate]
    order_uncertain: bool = False
    ef_not_separable: bool = False
    lowest_trial: ProfileTrial | None = None


def fit_intervals(
    fit: StateFit, labels: Mapping[str, np.intp], primary: int, max_wait: float
) -> FitIntervals:
    """Profile the labeled model outside the fit CPU budget.

    Labels are in descending fitted population order. For three states,
    primary is the dominant population mode's ascending eigenvalue index.
    max_wait is in µs. Failed endpoints leave their quantity undetermined.
    For three states, also record the lowest criterion found below the fit.
    """
    criterion = _profile_criterion(fit)
    if len(labels) == 2:
        t1 = _criterion_interval(criterion, fit.x, (0.0, 10 * max_wait))
        excited = _population_interval(criterion, fit.x, 2, int(labels["e"]))
        p = fit.schedule.initial
        return FitIntervals(
            t1, None, {"g": _complement(excited, float(p[labels["g"]])), "e": excited}
        )

    lowest = ProfileTrial(fit.x, fit.j)

    def observe_criterion(x: Real, j: float) -> None:
        nonlocal lowest
        if j < lowest.j:
            lowest = ProfileTrial(x.copy(), j)

    criterion = replace(criterion, observe_criterion=observe_criterion)
    t1, t1b, order_uncertain = _mode_intervals(criterion, fit, primary, max_wait)
    populations = {
        label: _population_interval(criterion, fit.x, 3, int(i))
        for label, i in labels.items()
    }
    ef_warning = _ef_not_separable(criterion, fit.x, int(labels["e"]), int(labels["f"]))
    return FitIntervals(
        t1,
        t1b,
        populations,
        order_uncertain,
        ef_warning,
        lowest if lowest.j < fit.j else None,
    )


def _profile_criterion(fit: StateFit) -> EndpointProblem:
    """Use the fitted criterion and share the linearization at the fitted point."""
    # The solver copies the start. Cache by coordinates, not array identity,
    # and leave restarts from a one-sided endpoint on the usual evaluation path.
    start_key = fit.x.tobytes()
    start_residual = start_jacobian = None

    def residual(x: Real) -> Real:
        nonlocal start_residual
        try:
            if x.tobytes() != start_key:
                return fit.residual(x)
            if start_residual is None:
                start_residual = fit.residual(x)
            return start_residual
        except NUMERICAL_FAILURES as exc:
            raise EndpointEvaluationError(str(exc)) from exc

    def jacobian(x: Real, _r: Real) -> Real:
        nonlocal start_jacobian
        try:
            if x.tobytes() != start_key:
                return fit.jacobian(x)
            if start_jacobian is None:
                start_jacobian = fit.jacobian(x)
            return start_jacobian
        except NUMERICAL_FAILURES as exc:
            raise EndpointEvaluationError(str(exc)) from exc

    return EndpointProblem(
        residual, jacobian, decay_time, decay_time_gradient, fit.bounds, fit.j
    )


def _population_gradient(x: Real, index: int) -> Real:
    wait = decode_wait(x, 3)
    return np.r_[np.zeros(x.size - len(wait.dp)), wait.dp[:, index]]


def _population_interval(
    criterion: EndpointProblem, x: Real, states: Literal[2, 3], index: int
) -> IntervalEstimate:
    # Log odds preserve the constrained extrema without the near-zero
    # gradient and softmax saturation of trial steps in population units.
    problem = replace(
        criterion,
        value=partial(population_log_odds, states=states, index=index),
        gradient=partial(population_log_odds_gradient, states=states, index=index),
        reaches_search_end=partial(population_search_end, states=states, index=index),
    )
    interval = _criterion_interval(problem, x, (None, None))
    return IntervalEstimate(
        float(expit(interval.estimate)),
        interval.bound,
        None if interval.low is None else float(expit(interval.low)),
        None if interval.high is None else float(expit(interval.high)),
    )


def _ef_not_separable(criterion: EndpointProblem, x: Real, e: int, f: int) -> bool:
    def gap(point: Real) -> float:
        p = decode_wait(point, 3).p
        return float(p[e] - p[f])

    problem = replace(
        criterion,
        value=gap,
        gradient=lambda point: (
            _population_gradient(point, e) - _population_gradient(point, f)
        ),
    )
    lower = solve_endpoint(problem, x, delta=4.0, direction=-1)
    return isinstance(lower, EndpointFailure) or lower.value <= 0


def _checked_rate(rates: Real, branch: int) -> float:
    rate = float(rates[branch])
    gaps = np.abs(np.delete(rates, branch) - rate)
    if gaps.min() <= 64 * np.finfo(float).eps * np.max(np.abs(rates)):
        raise EndpointEvaluationError("Degenerate wait eigenvalue branch")
    return rate


def _branch_time(x: Real, branch: int) -> float:
    rates, _, _ = decode_wait(x, 3).spectrum()
    return -1 / _checked_rate(rates, branch)


def _branch_gradient(x: Real, branch: int) -> Real:
    wait = decode_wait(x, 3)
    rates, vectors, similarity = wait.spectrum()
    rate = _checked_rate(rates, branch)
    vector = vectors[:, branch]
    # The derivative of the similarity transform gives a commutator whose
    # diagonal vanishes in the eigenbasis.
    rate_gradient = vector @ (wait.dq * similarity) @ vector
    return np.r_[np.zeros(x.size - len(rate_gradient)), rate_gradient / rate**2]


def _mode_intervals(
    criterion: EndpointProblem, fit: StateFit, primary: int, max_wait: float
) -> tuple[IntervalEstimate, IntervalEstimate, bool]:
    fitted_rates, _, _ = decode_wait(fit.x, 3).spectrum()

    def profile(branch: int) -> tuple[IntervalEstimate, bool]:
        problem = replace(
            criterion,
            value=partial(_branch_time, branch=branch),
            gradient=partial(_branch_gradient, branch=branch),
        )
        low, high = _criterion_endpoints(problem, fit.x, (0.0, 10 * max_wait))
        swapped = False
        for endpoint in (low, high):
            if endpoint is not None:
                wait = decode_wait(endpoint.x, 3)
                _, vectors, similarity = wait.spectrum()
                readout = decode_readout(endpoint.x, 3, fit.readout.noise_power)
                swapped |= (
                    population_mode_order(readout, wait.p, vectors, similarity)[0]
                    != primary
                )
        return _interval_estimate(float(-1 / fitted_rates[branch]), low, high), swapped

    t1, t1_swapped = profile(primary)
    t1b, t1b_swapped = profile(1 - primary)
    return t1, t1b, t1_swapped or t1b_swapped


def _criterion_interval(
    problem: EndpointProblem, x: Real, search_ends: tuple[float | None, float | None]
) -> IntervalEstimate:
    return _interval_estimate(
        problem.value(x), *_criterion_endpoints(problem, x, search_ends)
    )


def _interval_estimate(
    estimate: float, low: Endpoint | None, high: Endpoint | None
) -> IntervalEstimate:
    bound = {
        (True, True): IntervalBound.TWO_SIDED_68,
        (True, False): IntervalBound.LOWER_95,
        (False, True): IntervalBound.UPPER_95,
        (False, False): IntervalBound.NOT_DETERMINED,
    }[low is not None, high is not None]
    return IntervalEstimate(
        estimate,
        bound,
        None if low is None else low.value,
        None if high is None else high.value,
    )


def _criterion_endpoints(
    problem: EndpointProblem, x: Real, search_ends: tuple[float | None, float | None]
) -> tuple[Endpoint | None, Endpoint | None]:
    """Return only reportable endpoints; one side requires proof the other is open."""
    low_end, high_end = search_ends
    # Both searches can find a better criterion even if neither bound is reportable.
    lower = solve_endpoint(problem, x, delta=1.0, direction=-1, search_end=low_end)
    upper = solve_endpoint(problem, x, delta=1.0, direction=1, search_end=high_end)
    if isinstance(lower, EndpointFailure) or isinstance(upper, EndpointFailure):
        return None, None
    if lower.status == upper.status == "converged":
        return lower, upper
    if lower.status == upper.status == "open":
        return None, None
    if lower.status == "open":
        upper = solve_endpoint(
            problem, upper.x, delta=2.71, direction=1, search_end=high_end
        )
        return None, upper if upper.status == "converged" else None
    lower = solve_endpoint(
        problem, lower.x, delta=2.71, direction=-1, search_end=low_end
    )
    return lower if lower.status == "converged" else None, None


def _complement(interval: IntervalEstimate, estimate: float) -> IntervalEstimate:
    """Reflect an excited population interval about p_g + p_e = 1."""
    bound = {
        IntervalBound.LOWER_95: IntervalBound.UPPER_95,
        IntervalBound.UPPER_95: IntervalBound.LOWER_95,
    }.get(interval.bound, interval.bound)
    low = None if interval.high is None else 1 - interval.high
    high = None if interval.low is None else 1 - interval.low
    return IntervalEstimate(estimate, bound, low, high)
