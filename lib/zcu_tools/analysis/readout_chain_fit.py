"""Fitting and Fisher information for an N90 wait sweep."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_lm import solve_lm
from ._readout_chain_moments import long_run_covariances
from ._readout_chain_parameters import (
    model_means,
    parameter_vector,
    physical_parameters,
    validate_parameters,
    validate_waits,
    wait_transfers,
)
from .readout_chain_model import ReadoutChainParams, t1_from_wait_rates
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
class RelaxationEstimates:
    """T1 in μs, thermal e population in [0, 0.5], and rates in μs⁻¹.

    For positive temperatures, up_rate is min(Γ_ge, Γ_eg) and down_rate
    is max(Γ_ge, Γ_eg). thermal_e_population is up_rate divided by their sum.
    With no g/e relaxation T1 is infinite and the population is NaN. When
    this type carries standard errors, fields are nonnegative or NaN, with
    the same units as the corresponding estimates.
    """

    t1_us: float
    thermal_e_population: float
    up_rate: float
    down_rate: float


@dataclass(frozen=True)
class ReadoutChainFit:
    """One weighted LM result, retaining the model's input g/e labels.

    parameters is the best accepted point; estimates gives its physical
    relaxation quantities. cost is the squared whitened residual norm.
    newton_decrement is the squared undamped decrement on the active face;
    values under 0.01 indicate convergence.
    """

    parameters: ReadoutChainParams
    estimates: RelaxationEstimates
    cost: float
    newton_decrement: float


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
    objective = _SweepObjective(
        sweep, _use_whitener(sweep, vector, whitener), vector, free
    )
    jac = objective.jacobian(vector[free])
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
    objective = _SweepObjective(
        sweep, _use_whitener(sweep, vector, whitener), vector, free
    )
    lm = solve_lm(
        objective.residual, objective.jacobian, vector[free], lower[free], upper[free]
    )
    parameters = physical_parameters(objective.full_vector(lm.point))
    return ReadoutChainFit(parameters, _estimates(parameters), lm.cost, lm.decrement)


def _fit_inputs(
    sweep: ReadoutChainSweep, start: ReadoutChainParams, bounds: ReadoutChainBounds
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    _validate_sweep(sweep)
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


def _estimates(parameters: ReadoutChainParams) -> RelaxationEstimates:
    rates = parameters.wait_rates
    up, down = sorted((rates.ge, rates.eg))
    total = up + down
    return RelaxationEstimates(
        t1_us=t1_from_wait_rates(rates),
        thermal_e_population=up / total if total > 0.0 else np.nan,
        up_rate=up,
        down_rate=down,
    )


@dataclass(frozen=True)
class _SweepObjective:
    """Weighted model at movable parameters, preserving fixed values."""

    sweep: ReadoutChainSweep
    whitener: NDArray[np.float64]
    template: NDArray[np.float64]
    free: NDArray[np.bool_]

    def full_vector(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        vector = self.template.copy()
        vector[self.free] = u
        return vector

    def residual(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        vector = self.full_vector(u)
        validate_parameters(vector)
        model = model_means(self.sweep.waits_us, vector).real
        diff = self.sweep.n90_means - model
        return np.asarray(self.whitener @ diff[..., None], dtype=np.float64).ravel()

    def jacobian(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        vector = self.full_vector(u).astype(np.complex128)
        h = 1e-30
        columns = np.flatnonzero(self.free)
        jac = np.empty((*self.sweep.n90_means.shape, len(columns)))
        for col, idx in enumerate(columns):
            vector[idx] += 1j * h
            jac[..., col] = -model_means(self.sweep.waits_us, vector).imag / h
            vector[idx] -= 1j * h
        return (self.whitener @ jac).reshape(self.sweep.n90_means.size, len(columns))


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
    _validate_sweep(sweep)
    vector = parameter_vector(parameters)
    validate_parameters(vector)
    return _whitener(sweep, vector)


def _validate_sweep(sweep: ReadoutChainSweep) -> None:
    validate_waits(sweep.waits_us)
    if (
        sweep.n90_means.shape != (sweep.waits_us.size, len(N90_POLYNOMIALS))
        or not np.isfinite(sweep.n90_means).all()
    ):
        raise ValueError("Expected one finite N90 mean vector per wait.")
    counts = sweep.cycle_counts
    if (
        counts.shape != sweep.waits_us.shape
        or not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts <= 0)
    ):
        raise ValueError("Expected one positive integer cycle count per wait.")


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
