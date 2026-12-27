"""Contrast, fringe fits and the signed ZZ shift of the idle ZZ Ramsey branches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fitting import fit_weighted_decay_fringe
from zcu_tools.experiment.v2.utils.populations import (
    can_correct_readout,
    estimate_covariance,
    estimate_population,
)

from ._readout import PairStats


def target_contrast(
    stats: PairStats,
    target: Literal["qubit1", "qubit2"],
    *,
    correct: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    """Return C = P(e) − P(g), its shot SEM, and whether correction was applied.

    Both arrays have the scan shape. Every class counts toward the denominator.
    If requested, use both usable saved tables, or leave both counts uncorrected.
    Points without retained shots are NaN; fewer than two shots give a NaN SEM.
    """
    state = stats.q1 if target == "qubit1" else stats.q2
    corrected = correct and can_correct_readout(stats)
    # The first estimate also reports an unusable table; avoid repeating its warning.
    e, e_sem = estimate_population(state.e, correct=correct)
    g, g_sem = estimate_population(state.g, correct=corrected)
    cov = estimate_covariance(state.e, state.g, correct=corrected)
    variance = e_sem**2 + g_sem**2 - 2 * cov
    return e - g, np.sqrt(np.maximum(variance, 0)), corrected


@dataclass(frozen=True)
class BranchFit:
    """Decaying cosine fitted to one spectator branch.

    Frequencies are fringe frequencies in MHz and decay_us is T2* in µs, None if
    the delay span is too short or too coarse to resolve it. Their errors are
    fit standard errors, None when the covariance gives none.
    signed_mhz is the frequency with the sign of the programmed detuning, or
    None when the sign cannot be told; problem then says why. fringe_f is the F
    statistic of the fit against a flat line: about 2 to 4 without a fringe, and
    larger the clearer the fringe. curve_delays (µs) and curve hold the model on
    a dense grid.
    """

    frequency_mhz: float
    frequency_error_mhz: float | None
    decay_us: float | None
    decay_error_us: float | None
    r2: float | None
    fringe_f: float
    curve_delays: NDArray[np.float64]
    curve: NDArray[np.float64]
    signed_mhz: float | None
    problem: str | None


def fit_branch(
    delays: NDArray[np.float64],
    contrast: NDArray[np.float64],
    sem: NDArray[np.float64],
    shots: NDArray[np.float64],
    *,
    detune: float,
) -> BranchFit | str:
    """Fit one branch over its full delay axis, or return why it cannot be fitted.

    delays (µs), contrast, its shot SEM and the retained shots are equal-length
    vectors. NaN shots mean the point was never measured; zero means a herald
    rejected every shot. detune (MHz) selects the sign of the frequency.
    """
    if np.any(np.isnan(shots)):
        return "Not every delay was measured"
    if np.any(shots == 0):
        return "The herald kept no shots at one or more delays"
    if len(delays) < 6 or not np.allclose(np.diff(delays), delays[1] - delays[0]):
        return "The fit needs at least six evenly spaced delays"
    # One shot of error at least, so that a point where every shot agrees
    # (SEM 0) does not take infinite weight.
    errors = np.fmax(sem, 1 / shots)
    try:
        fitted = fit_weighted_decay_fringe(delays, (contrast,), (errors,))
    except (AnalysisFailed, RuntimeError) as exc:
        return f"Fringe fit failed: {exc}"
    if not fitted.shared.diagnostics.valid:
        return "The fringe fit did not converge"
    (model,) = fitted.traces
    error = fitted.frequency_se if np.isfinite(fitted.frequency_se) else None
    problem = _sign_problem(fitted.frequency, error, float(np.ptp(delays)), detune)
    # A decay time held at its fit bound has a meaningless, near-zero error.
    resolved = all(issue.path != "decay_time" for issue in model.quality.invalid)
    relative_decay_error = model.quality.relative_parameter_errors["decay_time"]
    flat = np.average(contrast, weights=errors**-2)
    flat_misfit = np.sum(((contrast - flat) / errors) ** 2)
    misfit = np.sum(((contrast - model.evaluate(delays)) / errors) ** 2)
    # The fringe has five parameters, four more than the flat line.
    fringe_f = ((flat_misfit - misfit) / 4) / (misfit / (len(delays) - 5))
    curve_delays = np.linspace(delays[0], delays[-1], max(1001, len(delays)))
    return BranchFit(
        frequency_mhz=fitted.frequency,
        frequency_error_mhz=error,
        decay_us=model.decay_time if resolved else None,
        decay_error_us=None
        if relative_decay_error is None or not resolved
        else relative_decay_error * model.decay_time,
        r2=model.quality.r2,
        fringe_f=float(fringe_f),
        curve_delays=curve_delays,
        curve=model.evaluate(curve_delays),
        signed_mhz=None if problem else float(np.sign(detune) * fitted.frequency),
        problem=problem,
    )


def _sign_problem(
    frequency: float, error: float | None, span: float, detune: float
) -> str | None:
    """Say why a positive fringe frequency cannot take the sign of detune.

    The qubit's own offset could fold the fringe through 0, so the frequency
    must be resolved from both 0 and twice the detuning.
    """
    if error is None:
        return "The fringe frequency has no finite error"
    resolution = max(1 / span, error)
    if min(frequency, abs(frequency - 2 * abs(detune))) <= resolution:
        return (
            f"The fringe is within {resolution:.3g} MHz of 0 or twice the detuning, "
            "so its sign is unknown"
        )
    return None


def zz_shift_khz(
    idle: BranchFit | str, flipped: BranchFit | str
) -> tuple[float, float] | None:
    """Return ζ and its standard error in kHz from the I and Xπ results of fit_branch.

    Return None if a branch has no fit or the sign of its frequency is unknown.
    ζ is the target qubit frequency with the spectator in e minus that in g.
    The final pulse phase advances at the detuning, so a higher qubit frequency
    lowers the fringe frequency: ζ = f(I) − f(Xπ). The branches use separate
    shots, so their errors add in quadrature.
    """
    if (
        isinstance(idle, str)
        or isinstance(flipped, str)
        or idle.signed_mhz is None
        or flipped.signed_mhz is None
        or idle.frequency_error_mhz is None
        or flipped.frequency_error_mhz is None
    ):
        return None
    error = np.hypot(idle.frequency_error_mhz, flipped.frequency_error_mhz)
    return 1000 * (idle.signed_mhz - flipped.signed_mhz), 1000 * float(error)
