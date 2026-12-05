"""Fitting and Fisher information for an N90 wait sweep."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_moments import long_run_covariances
from ._readout_chain_objective import ReadoutChainFit as ReadoutChainFit
from ._readout_chain_objective import RelaxationEstimates as RelaxationEstimates
from ._readout_chain_objective import SweepObjective, validate_sweep_data
from ._readout_chain_parameters import (
    parameter_vector,
    physical_parameters,
    validate_parameters,
    wait_transfers,
)
from .readout_chain_model import ReadoutChainParams
from .readout_chain_stats import N90_POLYNOMIALS


@dataclass(frozen=True)
class ReadoutChainSweep:
    """One stationary N90 sweep, with one row per waiting time.

    waits_us is a nonempty float64 vector of finite nonnegative times in μs.
    n90_means is a float64 array of shape (points, 90) in N90 order, in the
    recorded IQ units. cycle_counts is a positive integer vector (points,)
    of actual cycle counts; each mean is the N90 sum divided by its count.
    """

    waits_us: NDArray[np.float64]
    n90_means: NDArray[np.float64]
    cycle_counts: NDArray[np.integer]


@dataclass(frozen=True)
class ReadoutChainBounds:
    """Lower and upper parameter limits, in the units of ReadoutChainParams.

    Equal lower and upper values fix that parameter. Bounds may include
    nonphysical combinations, but the start and accepted fit must be physical.
    """

    lower: ReadoutChainParams
    upper: ReadoutChainParams


@dataclass(frozen=True)
class ReadoutChainFisher:
    """Standard errors and profile information at one fitted parameter point.

    standard_errors gives errors on the physical quantities.
    parameter_standard_errors gives errors in model parameter order and
    units, with zero for fixed parameters. Unidentifiable errors are NaN.
    up_rate_profile_information is the Fisher curvature in the up-rate
    direction after subtracting other movable directions, in μs². It is
    zero when the rate is unidentifiable and None when fixed. At equal
    g/e rates, Γ_ge supplies the up-rate direction. There is no boundary
    confidence interval calculation here.
    """

    standard_errors: RelaxationEstimates
    parameter_standard_errors: ReadoutChainParams
    up_rate_profile_information: float | None


def fisher_errors(
    sweep: ReadoutChainSweep,
    parameters: ReadoutChainParams,
    bounds: ReadoutChainBounds,
    *,
    whitener: NDArray[np.float64] | None = None,
) -> ReadoutChainFisher:
    """Compute Fisher standard errors for the caller's fitted parameter point.

    Use the sweep's model Jacobian and fixed weights. If whitener is omitted,
    build one at parameters with whiten_n90; otherwise pass matrices of
    shape (points, 90, 90) that include the √cycle_count factor. The Fisher
    matrix uses all movable parameters, including ones at a bound, and
    no residual variance rescaling. Equal bounds fix a parameter. Invalid
    inputs raise ValueError; singular stationary systems raise LinAlgError.
    """
    vector, lower, upper = _fit_inputs(sweep, parameters, bounds)
    free = lower < upper
    objective = SweepObjective(
        sweep.waits_us,
        sweep.n90_means,
        _use_whitener(sweep, vector, whitener),
        vector,
        free,
    )
    jac = objective.fisher_jacobian(vector[free])
    grads, up_idx = _relaxation_gradients(vector)
    errors = _standard_errors(jac, np.vstack((grads[:, free], np.eye(free.sum()))))
    if not np.any(vector[20:22]):
        # T1 and thermal e are undefined even if both rates are fixed at zero.
        errors[:2] = np.nan
    se = RelaxationEstimates(*(float(value) for value in errors[:4]))
    parameter_errors = np.zeros_like(vector)
    parameter_errors[free] = errors[4:]
    information = None
    if free[up_idx]:
        information = 1.0 / se.up_rate**2 if np.isfinite(se.up_rate) else 0.0
    return ReadoutChainFisher(se, physical_parameters(parameter_errors), information)


def _relaxation_gradients(
    vector: NDArray[np.float64],
) -> tuple[NDArray[np.float64], int]:
    """Differentiate T1, thermal e and up/down rates in the parameter labels."""
    up, down = (20, 21) if vector[20] <= vector[21] else (21, 20)
    gradients = np.zeros((4, vector.size))
    total = float(vector[up] + vector[down])
    if total > 0.0:
        gradients[0, [up, down]] = -1.0 / total**2
        gradients[1, [up, down]] = np.array([vector[down], -vector[up]]) / total**2
    gradients[2, up] = 1.0
    gradients[3, down] = 1.0
    return gradients, up


def _standard_errors(
    jac: NDArray[np.float64], gradients: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Propagate onto the identified Fisher subspace without hiding null modes."""
    norm = np.linalg.norm(jac, axis=0)
    scale = np.where(norm > 0.0, norm, 1.0)
    _, singular, axes = np.linalg.svd(jac / scale, full_matrices=False)
    keep = singular > singular.max(initial=0.0) * 1e-10
    grad = gradients / scale
    null = np.linalg.norm(grad @ axes[~keep].T, axis=1)
    identified = null <= 1e-8 * np.linalg.norm(grad, axis=1)
    se = np.linalg.norm((grad @ axes[keep].T) / singular[keep], axis=1)
    return np.where(identified, se, np.nan)


def fit_readout_chain(
    sweep: ReadoutChainSweep,
    start: ReadoutChainParams,
    bounds: ReadoutChainBounds,
    *,
    whitener: NDArray[np.float64] | None = None,
) -> ReadoutChainFit:
    """Perform one bounded Levenberg–Marquardt fit from a physical start.

    Pass bounds with finite values and the start inside them (endpoints
    allowed). Equal bounds fix a parameter, including its label. If whitener
    is omitted, build it at the start with whiten_n90. Otherwise use the
    supplied finite matrix per point with shape (points, 90, 90), including
    the √cycle_count factor. Weights remain fixed throughout the solve.

    The fit returns when the squared Newton decrement on the current face is
    below 0.01, or when no improving step is found within the search budget
    or 100 updates. Check newton_decrement before using the estimate as a
    converged solution. Invalid inputs raise ValueError. An undefined
    stationary system raises LinAlgError; a nonfinite initial cost raises
    AnalysisFailed.
    """
    vector, lower, upper = _fit_inputs(sweep, start, bounds)
    free = lower < upper
    objective = SweepObjective(
        sweep.waits_us,
        sweep.n90_means,
        _use_whitener(sweep, vector, whitener),
        vector,
        free,
    )
    return objective.fit(lower, upper)


def _fit_inputs(
    sweep: ReadoutChainSweep, start: ReadoutChainParams, bounds: ReadoutChainBounds
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    validate_sweep_data(sweep.waits_us, sweep.n90_means, sweep.cycle_counts)
    vector = parameter_vector(start)
    validate_parameters(vector)
    lower, upper = parameter_vector(bounds.lower), parameter_vector(bounds.upper)
    for limit in (lower, upper):
        if limit.shape != vector.shape or not np.isfinite(limit).all():
            raise ValueError("Readout-chain bounds must be finite and match the start.")
    if np.any(vector < lower) or np.any(vector > upper):
        raise ValueError("The start must be inside the readout-chain bounds.")
    return vector, lower, upper


def _use_whitener(
    sweep: ReadoutChainSweep,
    vector: NDArray[np.float64],
    whitener: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    if whitener is None:
        return _whitener(sweep, vector)
    n = len(N90_POLYNOMIALS)
    if whitener.shape != (sweep.waits_us.size, n, n) or not np.isfinite(whitener).all():
        raise ValueError("Expected a finite N90 whitening matrix per point.")
    return whitener


def whiten_n90(
    sweep: ReadoutChainSweep, parameters: ReadoutChainParams
) -> NDArray[np.float64]:
    """Return a float64 whitening matrix per point, shape (points, 90, 90).

    Use the model's long-run covariance, including serial correlations
    between cycles. Multiplying a difference of means by the matrix already
    accounts for sqrt(cycle_count); callers must not apply that factor again.
    Build the weight at the provided parameters, not from the measured means.
    Invalid inputs raise ValueError; a singular stationary system raises
    LinAlgError.
    """
    validate_sweep_data(sweep.waits_us, sweep.n90_means, sweep.cycle_counts)
    vector = parameter_vector(parameters)
    validate_parameters(vector)
    return _whitener(sweep, vector)


def _whitener(
    sweep: ReadoutChainSweep, vector: NDArray[np.float64]
) -> NDArray[np.float64]:
    waiting = wait_transfers(sweep.waits_us, vector).real
    cov = long_run_covariances(vector[:20], waiting)
    # Floor eigenvalues in correlation units, independently of IQ scale.
    std = np.sqrt(np.maximum(np.abs(np.diagonal(cov, axis1=-2, axis2=-1)), 1e-300))
    corr = cov / (std[:, None, :] * std[:, :, None])
    eigenvalues, axes = np.linalg.eigh((corr + corr.swapaxes(-1, -2)) / 2.0)
    floor = 1e-9 * eigenvalues[:, -1:]
    weights = axes.swapaxes(-1, -2) / np.sqrt(np.maximum(eigenvalues, floor))[..., None]
    return np.asarray(
        weights / std[:, None, :] * np.sqrt(sweep.cycle_counts)[:, None, None],
        dtype=np.float64,
    )
