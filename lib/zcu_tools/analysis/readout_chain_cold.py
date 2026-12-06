"""Cold-start fitting of a stationary readout-chain sweep."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from math import isfinite, sqrt
from time import monotonic, thread_time
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from ._readout_chain_objective import validate_sweep_data
from ._readout_chain_parameters import parameter_vector
from ._readout_chain_score import F_SCORE_THRESHOLD, ScoredCenter, scan_f_centers
from ._readout_chain_seeds import initial_seeds
from ._readout_chain_stages import choose_b, refit
from .failure import AnalysisFailed
from .readout_chain_fit import (
    ReadoutChainBounds,
    ReadoutChainFit,
    ReadoutChainSweep,
    RelaxationEstimates,
    fisher_errors,
    whiten_n90,
)
from .readout_chain_model import ReadoutChainParams

_Z95 = 1.6448536269514722

type _SelectedFit = Literal["A", "B1", "B2"]


class _DeadlineExceeded(Exception):
    """Stop between numerical work units when the fit exhausts its budget."""


class ReadoutChainStatus(StrEnum):
    """Reason the fitter selected a two- or three-state result.

    COMPLETED selects a converged three-state B fit. F_NOT_SIGNIFICANT
    selects a converged two-state A fit whose score did not support adding f.
    THREE_STATE_INCOMPLETE selects A when B is unusable, a numerical failure
    prevents completion, or the deadline expires.
    """

    COMPLETED = "completed"
    F_NOT_SIGNIFICANT = "f_not_significant"
    THREE_STATE_INCOMPLETE = "three_state_incomplete"


@dataclass(frozen=True)
class ReadoutChainFParameters:
    """The estimated parameters involving f in a three-state fit.

    iq and sigma give the center (I, Q) and per-axis width in recorded IQ
    units. during_readout and after_readout contain, in (gf, ef, fg, fe)
    order, rates times the readout window and post-readout probabilities,
    respectively. wait_decay_rates contains (fg, fe) decay rates in μs⁻¹.
    """

    iq: Annotated[
        tuple[float, float], Field(description="f center (I, Q) in recorded IQ units.")
    ]
    sigma: Annotated[
        float, Field(description="f per-axis Gaussian width in recorded IQ units.")
    ]
    during_readout: Annotated[
        tuple[float, float, float, float],
        Field(
            description="Rates × readout duration (unitless) in g→f, e→f, f→g, f→e order."
        ),
    ]
    after_readout: Annotated[
        tuple[float, float, float, float],
        Field(
            description="Post-readout probabilities (unitless) in g→f, e→f, f→g, f→e order."
        ),
    ]
    wait_decay_rates: Annotated[
        tuple[float, float], Field(description="f→g, f→e wait decay rates in 1/µs.")
    ]


@dataclass(frozen=True)
class ColdReadoutChainFit:
    """The selected readout-chain fit and its reporting diagnostics.

    status gives the selection reason. selected identifies the A fit or
    the first/second B seed. parameters gives the full model for prediction
    for any status. All f parameters are fixed to zero for A. f_parameters
    reports the fitted f parameters on COMPLETED only; it is None for the
    two-state statuses. estimates gives T1, thermal e and up/down rates for
    all three statuses. standard_errors gives Fisher errors, or NaN when
    Fisher errors could not be computed, a quantity is unidentifiable, or
    thermal e has a zero up_rate. Only at zero up_rate can thermal_e_upper95 carry
    a one-sided population upper limit; None means no such limit is reported.
    residual_j is the squared norm in the final fitting weights, dof is
    the number of moments minus the number of fitted parameters, and
    residual_warning is whether residual_j exceeds residual_line.
    elapsed_s is the elapsed wall time in seconds, separate from the CPU budget.
    """

    status: ReadoutChainStatus
    selected: _SelectedFit
    parameters: ReadoutChainParams
    estimates: RelaxationEstimates
    standard_errors: RelaxationEstimates
    thermal_e_upper95: float | None
    residual_j: float
    dof: int
    residual_line: float
    residual_warning: bool
    elapsed_s: float

    @property
    def f_parameters(self) -> ReadoutChainFParameters | None:
        """Report only the fitted f centers, width and transitions, if selected."""
        if self.status is not ReadoutChainStatus.COMPLETED:
            return None
        p = self.parameters
        _, in_gf, _, in_ef, in_fg, in_fe = p.during_readout
        _, post_gf, _, post_ef, post_fg, post_fe = p.after_readout
        return ReadoutChainFParameters(
            p.f_iq,
            p.f_sigma,
            (in_gf, in_ef, in_fg, in_fe),
            (post_gf, post_ef, post_fg, post_fe),
            (p.wait_rates.fg, p.wait_rates.fe),
        )


def fit_readout_chain_cold(
    sweep: ReadoutChainSweep,
    *,
    timeout_s: float = 60.0,
    clock: Callable[[], float] | None = None,
) -> ColdReadoutChainFit | None:
    """Fit one N90 wait sweep without a supplied initial model.

    Pass finite means and positive cycle counts from at least two distinct
    waits, with positive IQ variance in the last row. Invalid input raises
    ValueError. timeout_s is a nonnegative finite CPU budget in seconds.
    clock returns CPU seconds for the fitting thread (the default), so waiting
    for the scheduler and work on other threads do not count. Check the deadline
    between numerical work units. On deadline or numerical failure, return
    the latest usable A as THREE_STATE_INCOMPLETE, even if a B attempt
    succeeded. If no usable A exists, return None.
    """
    validate_sweep_data(sweep.waits_us, sweep.n90_means, sweep.cycle_counts)
    if np.unique(sweep.waits_us).size < 2:
        raise ValueError("Cold start requires at least two distinct waiting times.")
    if not isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("Cold-start timeout must be finite and nonnegative.")
    # Count CPU on the fitting thread, not time lost to unrelated machine load.
    cpu_clock = thread_time if clock is None else clock
    cpu_started = cpu_clock()
    wall_started = monotonic()

    def checkpoint() -> None:
        if cpu_clock() - cpu_started >= timeout_s:
            raise _DeadlineExceeded

    fallback = None
    try:
        seeds = initial_seeds(sweep, checkpoint)
        choice = ("A", ReadoutChainStatus.THREE_STATE_INCOMPLETE)

        def keep_a(fit: ReadoutChainFit) -> None:
            nonlocal fallback
            fallback = _summarize(sweep, fit, seeds.two_state, choice)

        a = refit(
            sweep,
            seeds.start,
            seeds.two_state,
            checkpoint,
            three_state=False,
            keep_first=keep_a,
        )
        if not a.usable():
            raise AnalysisFailed("A refinement did not return a usable fit.")
        fallback = _summarize(sweep, a.fit, seeds.two_state, choice)
        weights = whiten_n90(sweep, a.fit.parameters)
        fallback = _with_fisher_errors(sweep, fallback, seeds.two_state, weights)
        checkpoint()
        start_b = seeds.with_f_defaults(a.fit.parameters)
        centers = scan_f_centers(sweep, start_b, seeds, weights, checkpoint)
        if a.converged and centers[0].score <= F_SCORE_THRESHOLD:
            result = replace(fallback, status=ReadoutChainStatus.F_NOT_SIGNIFICANT)
        else:
            result = (
                _fit_three_state(sweep, start_b, seeds.three_state, centers, checkpoint)
                or fallback
            )
    except (
        _DeadlineExceeded,
        AnalysisFailed,
        np.linalg.LinAlgError,
        FloatingPointError,
    ):
        # Keep the latest usable A, even if its uncertainty calculation failed.
        result = fallback
    if cpu_clock() - cpu_started >= timeout_s:
        result = fallback
    elapsed = monotonic() - wall_started
    return replace(result, elapsed_s=elapsed) if result is not None else None


def _fit_three_state(
    sweep: ReadoutChainSweep,
    start: ReadoutChainParams,
    bounds: ReadoutChainBounds,
    centers: list[ScoredCenter],
    checkpoint: Callable[[], None],
) -> ColdReadoutChainFit | None:
    b = choose_b(sweep, start, bounds, centers, checkpoint)
    if b is None:
        return None
    label, fit = b
    checkpoint()
    weights = whiten_n90(sweep, fit.parameters)
    result = _summarize(sweep, fit, bounds, (label, ReadoutChainStatus.COMPLETED))
    return _with_fisher_errors(sweep, result, bounds, weights)


def _summarize(
    sweep: ReadoutChainSweep,
    fit: ReadoutChainFit,
    bounds: ReadoutChainBounds,
    choice: tuple[_SelectedFit, ReadoutChainStatus],
) -> ColdReadoutChainFit:
    selected, status = choice
    free = parameter_vector(bounds.lower) < parameter_vector(bounds.upper)
    dof = sweep.n90_means.size - int(free.sum())
    line = dof + 3 * sqrt(2 * dof)
    return ColdReadoutChainFit(
        status,
        selected,
        fit.parameters,
        fit.estimates,
        RelaxationEstimates(np.nan, np.nan, np.nan, np.nan),
        None,
        fit.cost,
        dof,
        line,
        fit.cost > line,
        0.0,
    )


def _with_fisher_errors(
    sweep: ReadoutChainSweep,
    result: ColdReadoutChainFit,
    bounds: ReadoutChainBounds,
    whitener: NDArray[np.float64],
) -> ColdReadoutChainFit:
    fisher = fisher_errors(sweep, result.parameters, bounds, whitener=whitener)
    errors = fisher.standard_errors
    upper95 = None
    if result.estimates.up_rate == 0.0:
        errors = replace(errors, thermal_e_population=np.nan)
        information = fisher.up_rate_profile_information
        if information is not None and information > 0.0:
            ratio = _Z95 / (sqrt(information) * result.estimates.down_rate)
            if 0.0 < ratio < 1.0:
                upper95 = ratio / (1.0 + ratio)
    return replace(result, standard_errors=errors, thermal_e_upper95=upper95)
