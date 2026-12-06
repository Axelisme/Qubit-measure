"""Two fixed-weight solve passes and common-weight B selection for N90."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from importlib import import_module
from math import isfinite
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult

from ._readout_chain_lm import DEC_TOL
from ._readout_chain_objective import SweepObjective
from ._readout_chain_parameters import parameter_vector, physical_parameters
from ._readout_chain_score import ScoredCenter
from ._readout_chain_seeds import F_INFLOWS
from .failure import AnalysisFailed
from .readout_chain_fit import (
    ReadoutChainBounds,
    ReadoutChainFit,
    ReadoutChainSweep,
    whiten_n90,
)
from .readout_chain_model import ReadoutChainParams, expected_n90


@dataclass(frozen=True)
class Refit:
    """Two-pass fit with its final solve weights and overall convergence."""

    fit: ReadoutChainFit
    weights: NDArray[np.float64]
    converged: bool

    def usable(self) -> bool:
        """Whether this result has a finite lifetime and residual."""
        return isfinite(self.fit.estimates.t1_us) and isfinite(self.fit.cost)


type _Point = NDArray[np.float64]


class _TrfSolver(Protocol):
    """Typed subset of SciPy least_squares used for the three-state start."""

    def __call__(
        self,
        fun: Callable[[_Point], _Point],
        x0: _Point,
        /,
        *,
        jac: Callable[[_Point], _Point],
        bounds: tuple[_Point, _Point],
        x_scale: Literal["jac"],
        max_nfev: int,
    ) -> OptimizeResult: ...


# Without stubs Pyright infers only str for jac from SciPy's "2-point" default.
# Keep the annotation gap at the backend binding, not at the call site.
_solve_trf: _TrfSolver = partial(
    import_module("scipy.optimize").least_squares, method="trf"
)


def _trf_start(
    objective: SweepObjective, lower: NDArray[np.float64], upper: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Improve the three-state seed within the first pass's fixed weights."""
    free = objective.free
    trial = _solve_trf(
        objective.residual,
        objective.template[free],
        jac=objective.analytic_jacobian,
        bounds=(lower[free], upper[free]),
        x_scale="jac",
        max_nfev=30,
    )
    return objective.full_vector(trial.x)


def refit(
    sweep: ReadoutChainSweep,
    start: ReadoutChainParams,
    box: ReadoutChainBounds,
    checkpoint: Callable[[], None],
    *,
    three_state: bool,
    keep_first: Callable[[ReadoutChainFit], None] | None = None,
) -> Refit:
    """Run two fixed-weight LM passes, preceded by TRF for a three-state seed.

    If supplied, keep_first receives the first usable fit before the next
    checkpoint and reweighting, which can both prevent a second result.
    """
    checkpoint()
    weights = whiten_n90(sweep, start)
    lower, upper = parameter_vector(box.lower), parameter_vector(box.upper)
    objective = SweepObjective(
        sweep.waits_us,
        sweep.n90_means,
        weights,
        parameter_vector(start),
        lower < upper,
        checkpoint,
    )
    if three_state:
        objective = replace(objective, template=_trf_start(objective, lower, upper))
    first = objective.fit(lower, upper)
    if (
        keep_first is not None
        and isfinite(first.estimates.t1_us)
        and isfinite(first.cost)
    ):
        keep_first(first)
    checkpoint()
    weights = whiten_n90(sweep, first.parameters)
    objective = replace(
        objective, whitener=weights, template=parameter_vector(first.parameters)
    )
    second = objective.fit(lower, upper)
    converged = max(first.newton_decrement, second.newton_decrement) < DEC_TOL
    return Refit(second, weights, converged)


def _second_center(centers: list[ScoredCenter], sigma: float) -> ScoredCenter:
    """Take the top distinct f center at least one g/e sigma from the first."""
    first = centers[0]
    fallback = first
    for candidate in centers[1:]:
        distance = float(np.linalg.norm(candidate.center - first.center))
        if distance >= sigma:
            return candidate
        if fallback is first and distance > 0.0:
            fallback = candidate
    return fallback


def _seed_b(
    fitted_a: ReadoutChainParams, box: ReadoutChainBounds, candidate: ScoredCenter
) -> ReadoutChainParams:
    vector = parameter_vector(fitted_a)
    vector[4:6] = candidate.center
    vector[F_INFLOWS] = np.clip(
        np.maximum(candidate.inflows, 1e-4),
        parameter_vector(box.lower)[F_INFLOWS],
        parameter_vector(box.upper)[F_INFLOWS],
    )
    return physical_parameters(vector)


def choose_b(
    sweep: ReadoutChainSweep,
    two_state: ReadoutChainParams,
    box: ReadoutChainBounds,
    centers: list[ScoredCenter],
    checkpoint: Callable[[], None],
) -> tuple[Literal["B1", "B2"], ReadoutChainFit] | None:
    """Try two three-state seeds, ranking converged fits on the first usable B's weights."""
    labels: tuple[Literal["B1", "B2"], ...] = ("B1", "B2")
    best = None
    best_cost = np.inf
    common_weights = None
    for label, center in zip(
        labels, (centers[0], _second_center(centers, two_state.ge_sigma)), strict=True
    ):
        seed = _seed_b(two_state, box, center)
        try:
            solution = refit(sweep, seed, box, checkpoint, three_state=True)
            if not solution.converged or not solution.usable():
                continue
            predicted = expected_n90(sweep.waits_us, solution.fit.parameters)
        except (AnalysisFailed, np.linalg.LinAlgError):
            # One unusable seed must not prevent trying the other.
            continue
        weights = solution.weights if common_weights is None else common_weights
        residual = weights @ (sweep.n90_means - predicted)[..., None]
        cost = float(np.sum(residual**2))
        if not isfinite(cost):
            continue
        common_weights = weights
        if best is None or cost + 1e-10 * max(1.0, cost, best_cost) < best_cost:
            best = label, solution.fit
            best_cost = cost
    return best
