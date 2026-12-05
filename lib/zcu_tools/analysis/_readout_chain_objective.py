"""Fixed-weight N90 residual and Jacobian shared by fit and cold start."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._readout_chain_emission import NumericArray
from ._readout_chain_lm import solve_lm
from ._readout_chain_parameters import (
    model_mean_jacobian,
    model_means,
    physical_parameters,
    validate_parameters,
    validate_waits,
)
from .readout_chain_model import ReadoutChainParams, t1_from_wait_rates
from .readout_chain_stats import N90_POLYNOMIALS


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


def validate_sweep_data(
    waits_us: NDArray[np.float64],
    n90_means: NDArray[np.float64],
    counts: NDArray[np.integer],
) -> None:
    """Check that each wait has finite N90 means and a positive cycle count."""
    validate_waits(waits_us)
    if (
        n90_means.shape != (waits_us.size, len(N90_POLYNOMIALS))
        or not np.isfinite(n90_means).all()
    ):
        raise ValueError("Expected one finite N90 mean vector per wait.")
    if (
        counts.shape != waits_us.shape
        or not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts <= 0)
    ):
        raise ValueError("Expected one positive integer cycle count per wait.")


@dataclass(frozen=True)
class SweepObjective:
    """Weighted model at movable parameters, preserving fixed values."""

    waits_us: NDArray[np.float64]
    n90_means: NDArray[np.float64]
    whitener: NDArray[np.float64]
    template: NDArray[np.float64]
    free: NDArray[np.bool_]
    checkpoint: Callable[[], None] | None = None

    def fit(
        self, lower: NDArray[np.float64], upper: NDArray[np.float64]
    ) -> ReadoutChainFit:
        """Solve one bounded LM pass and return its best accepted point."""
        lm = solve_lm(
            self.residual,
            self.jacobian,
            self.template[self.free],
            lower[self.free],
            upper[self.free],
        )
        parameters = physical_parameters(self.full_vector(lm.point))
        return ReadoutChainFit(
            parameters, _estimates(parameters), lm.cost, lm.decrement
        )

    def full_vector(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        vector = self.template.copy()
        vector[self.free] = u
        return vector

    def residual(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.complex_step_residual(u).real

    def complex_step_residual(self, u: NumericArray) -> NumericArray:
        """Keep the imaginary perturbation when SciPy differentiates by complex step."""
        if self.checkpoint is not None:
            self.checkpoint()
        vector = self.template.astype(u.dtype)
        vector[self.free] = u
        validate_parameters(vector.real)
        diff = self.n90_means - model_means(self.waits_us, vector)
        return (self.whitener @ diff[..., None]).ravel()

    def analytic_jacobian(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the analytic residual Jacobian in movable parameter order.

        Pass the same real point as for residual(). The derivative uses the
        stationary support at that point: when f is unreachable, keep its
        parameters fixed. Rows are the flattened, whitened residuals.
        """
        if self.checkpoint is not None:
            self.checkpoint()
        vector = self.full_vector(u)
        validate_parameters(vector)
        jac = -model_mean_jacobian(self.waits_us, vector)[..., self.free]
        return (self.whitener @ jac).reshape(self.n90_means.size, u.size)

    def fisher_jacobian(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the weighted Jacobian along all movable Fisher directions."""
        if u.size == 0:
            # Return an empty Jacobian without evaluating the model.
            return self.jacobian(u)
        inflows = [9, 11, 15, 17]
        if np.any(self.free[inflows]) and not np.any(self.full_vector(u)[inflows]):
            # A movable f inflow at zero can enter the three-state support.
            # The analytic derivative on the two-state support holds f fixed.
            return self.jacobian(u)
        return self.analytic_jacobian(u)

    def jacobian(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.checkpoint is not None:
            self.checkpoint()
        vector = self.full_vector(u).astype(np.complex128)
        h = 1e-30
        columns = np.flatnonzero(self.free)
        jac = np.empty((*self.n90_means.shape, len(columns)))
        for col, idx in enumerate(columns):
            vector[idx] += 1j * h
            jac[..., col] = -model_means(self.waits_us, vector).imag / h
            vector[idx] -= 1j * h
        return (self.whitener @ jac).reshape(self.n90_means.size, len(columns))
