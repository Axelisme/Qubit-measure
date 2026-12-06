"""Projected f-inflow score scan for the N90 cold start."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls
from scipy.stats import chi2

from ._readout_chain_objective import SweepObjective
from ._readout_chain_parameters import model_means, parameter_vector
from ._readout_chain_seeds import F_INFLOWS, ColdSeeds
from .failure import AnalysisFailed
from .readout_chain_fit import ReadoutChainSweep
from .readout_chain_model import ReadoutChainParams

_ALONG = (-1.5, -1, -0.5, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5)
_ACROSS = (-1.2, -0.6, 0, 0.6, 1.2)
_STEP = 1e-4
F_SCORE_THRESHOLD = float(chi2.isf(0.01 / (len(_ALONG) * len(_ACROSS)), len(F_INFLOWS)))


@dataclass(frozen=True)
class ScoredCenter:
    """An f center and NNLS inflows, scored after projecting away A's Jacobian."""

    score: float
    center: NDArray[np.float64]
    inflows: NDArray[np.float64]


def _column_space(jacobian: NDArray[np.float64]) -> NDArray[np.float64]:
    scale = np.linalg.norm(jacobian, axis=0)
    axes, s, _ = np.linalg.svd(
        jacobian / np.where(scale > 0, scale, 1.0), full_matrices=False
    )
    return axes[:, s > s[0] * 1e-10]


def scan_f_centers(
    sweep: ReadoutChainSweep,
    fitted_a: ReadoutChainParams,
    seeds: ColdSeeds,
    whitener: NDArray[np.float64],
    checkpoint: Callable[[], None],
) -> list[ScoredCenter]:
    """Rank the 65 f centers by the one-sided score for adding four f inflows."""
    vector = parameter_vector(fitted_a)
    free = parameter_vector(seeds.two_state.lower) < parameter_vector(
        seeds.two_state.upper
    )
    objective = SweepObjective(
        sweep.waits_us, sweep.n90_means, whitener, vector, free, checkpoint
    )
    baseline = model_means(sweep.waits_us, vector).real
    # Keep the f-center ranking on its original nuisance projection. Changing
    # the LM derivative should not also change the seed scoring rule.
    subspace = _column_space(objective.complex_step_jacobian(vector[free]))

    def project(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        return matrix - subspace @ (subspace.T @ matrix)

    residual = project(objective.residual(vector[free]))
    along = vector[2:4] - vector[:2]
    across = np.array([-along[1], along[0]])
    lower, upper = seeds.three_state.lower.f_iq, seeds.three_state.upper.f_iq
    result: list[ScoredCenter] = []
    for t in _ALONG:
        for w in _ACROSS:
            trial = vector.copy()
            trial[4:6] = center = np.clip(
                vector[:2] + t * along + w * across, lower, upper
            )
            deltas = []
            for idx in F_INFLOWS:
                checkpoint()
                trial[idx] = _STEP
                change = model_means(sweep.waits_us, trial).real - baseline
                deltas.append((whitener @ change[..., None]).ravel() / _STEP)
                trial[idx] = 0.0
            columns = project(np.stack(deltas, axis=1))
            try:
                inflows, _ = nnls(columns, residual)
            except RuntimeError as exc:
                raise AnalysisFailed("The projected f score did not converge.") from exc
            projected = columns @ inflows
            result.append(ScoredCenter(float(projected @ projected), center, inflows))
    return sorted(result, key=lambda candidate: -candidate.score)
