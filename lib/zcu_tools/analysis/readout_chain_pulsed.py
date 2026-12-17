"""Fit pulsed transitions from readout-chain statistics without an equilibrium reset."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from ._readout_chain_gmm import Box, Real
from ._readout_chain_model import ReadoutSchedule, gth_stationary
from ._readout_chain_reporting import (
    fitted_value,
    permute_readout,
    report_readout,
    visibility,
)
from ._readout_chain_stage_one import (
    TransitionFit,
    detection_line,
    fit_transitions,
    off_diagonal,
)
from ._readout_chain_stage_two import (
    CurveFit,
    CurveStart,
    TransitionCurve,
    align_readout,
    marginal_curve_errors,
    refine_curve,
    start_curve,
)
from .failure import AnalysisFailed
from .readout_chain import (
    FDetection,
    FittedValue,
    ReadoutChainReadout,
    ReadoutChainStatus,
)
from .readout_chain_stats import ReadoutChainSums


@dataclass(frozen=True)
class TransitionPlotData:
    """Measured and fitted probabilities starting in g, in state order g, e, f."""

    axis: Real
    """Sweep coordinates in acquisition order, in the input units."""
    probabilities: Real
    """Per-point measurements at the final readout, shape (points, states)."""
    stderr: Real
    """Per-point standard errors at fixed readout, in the same shape."""
    line_axis: Real
    """241 evenly spaced coordinates spanning the measured interval."""
    curve: Real
    """Model probabilities evaluated on line_axis, shape (241, states)."""


@dataclass(frozen=True)
class PulsedChainFit:
    """Readout, diagnostics and plot data shared by pulsed readout-chain fits."""

    status: ReadoutChainStatus
    """Two states when f was not detected, or three states when it was."""
    converged: bool
    """Whether every solve of the reported model converged."""
    readout: ReadoutChainReadout
    """Readout centers, per-axis noise and read-induced transitions in role order."""
    j_per_dof: float
    """Weighted curve residual against the per-point transitions per degree of freedom."""
    f_visibility: float | None
    """Distance of the f center from the g–e segment in noise widths, or None for two states."""
    f_detection: FDetection
    """Two-state stage-one residual and detection line, even when reporting three states."""
    elapsed_s: float
    """Wall-clock fit time in seconds."""
    plot: TransitionPlotData
    """Measured transitions, standard errors and curve for the analysis figure."""


@dataclass(frozen=True)
class AmpRabiFit(PulsedChainFit):
    """Pulse amplitudes and readout from an amplitude Rabi sweep."""

    pi_gain: FittedValue
    """Positive gain for a π rotation and its standard error."""
    pi2_gain: FittedValue
    """Positive gain for a π/2 rotation and its standard error."""


def fit_readout_chain_amp_rabi(
    gains: NDArray[np.float64], sums: ReadoutChainSums
) -> AmpRabiFit:
    """Fit π and π/2 gains to readout-chain sums in acquisition order.

    Pass at least four finite, strictly increasing gains (negative gains are
    allowed), each with a row of 49 sums and its block and pair counts. The
    model assumes an ideal pulse with angle proportional to gain, no drive
    of f and negligible relaxation during the pulse; there is no decay fit.
    Invalid inputs raise ValueError. A numerical failure raises AnalysisFailed
    naming the model and stage; lack of convergence alone returns estimates.
    """
    base, result = _fit_pulsed(
        gains, sums, "amplitude Rabi", _amp_start, _amp_transitions
    )
    return AmpRabiFit(
        base.status,
        base.converged,
        base.readout,
        base.j_per_dof,
        base.f_visibility,
        base.f_detection,
        base.elapsed_s,
        base.plot,
        fitted_value(float(result.x[0]), np.array([1.0]), result.covariance),
        fitted_value(float(result.x[0] / 2), np.array([0.5]), result.covariance),
    )


def _amp_start(axis: Real, _population: Real, exchange: Real) -> tuple[Real, Box]:
    lo = np.array([np.min(np.diff(axis))])
    hi = np.array([10 * np.max(np.abs(axis))])
    grid = np.geomspace(lo[0], hi[0], 512)
    trials = _amp_probability(axis, grid[:, None])
    best = int(np.argmin(np.sum((trials - exchange) ** 2, axis=1)))
    return grid[[best]], (lo, hi)


def _amp_probability(axis: Real, gain: Real) -> Real:
    return 0.5 * (1 - np.cos(np.pi * axis / gain))


def _amp_transitions(axis: Real, x: Real, states: int) -> Real:
    return _exchange(_amp_probability(axis, x), states)


@dataclass(frozen=True)
class LenRabiFit(PulsedChainFit):
    """Pulse lengths, Rabi frequency and readout from a length Rabi sweep."""

    pi_len_us: FittedValue
    """Total length in µs for a π rotation, including the ramp correction."""
    pi2_len_us: FittedValue
    """Nonnegative total length in µs for a π/2 rotation, including the ramps."""
    rabi_freq_mhz: FittedValue
    """Positive Rabi frequency in MHz and its standard error."""


def fit_readout_chain_len_rabi(
    lengths_us: NDArray[np.float64], sums: ReadoutChainSums
) -> LenRabiFit:
    """Fit π and π/2 lengths and Rabi frequency to readout-chain sums.

    Pass at least four finite, nonnegative, strictly increasing total pulse
    lengths in µs, each with a row of 49 sums and its block and pair counts.
    The model assumes ideal g–e rotations, no drive of f and single-exponential
    damping. A fixed phase accounts for rotation lost on the rise and fall.
    Invalid inputs raise ValueError. Numerical failures raise AnalysisFailed
    naming the model and stage; lack of convergence alone returns estimates.
    """
    if np.any(lengths_us < 0):
        raise ValueError("Readout-chain length Rabi needs nonnegative pulse lengths")
    base, result = _fit_pulsed(
        lengths_us, sums, "length Rabi", _len_start, _len_transitions
    )
    omega, _, phase = result.x
    # The solve has no phase boundaries. Choose one turn so π/2 length is nonnegative.
    phase = (phase + np.pi / 2) % (2 * np.pi) - np.pi / 2
    pi_length = float((np.pi + phase) / omega)
    pi2_length = float((np.pi / 2 + phase) / omega)
    covariance = result.covariance
    return LenRabiFit(
        base.status,
        base.converged,
        base.readout,
        base.j_per_dof,
        base.f_visibility,
        base.f_detection,
        base.elapsed_s,
        base.plot,
        fitted_value(pi_length, np.array([-pi_length, 0, 1]) / omega, covariance),
        fitted_value(pi2_length, np.array([-pi2_length, 0, 1]) / omega, covariance),
        fitted_value(
            float(omega / (2 * np.pi)), np.array([1 / (2 * np.pi), 0, 0]), covariance
        ),
    )


def _len_start(axis: Real, _population: Real, exchange: Real) -> tuple[Real, Box]:
    longest = axis[-1]
    low = np.array([np.pi / (10 * longest), 0, -np.inf])
    high = np.array([np.pi / np.min(np.diff(axis)), 10 / longest, np.inf])
    decay = 0.1 / longest
    envelope = np.exp(-decay * axis)
    target = 0.5 - exchange
    best_cost = np.inf
    start = np.array([low[0], decay, 0])
    for omega in np.geomspace(low[0], high[0], 512):
        angles = omega * axis
        basis = envelope[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
        coeff, _, _, _ = np.linalg.lstsq(basis, target, rcond=None)
        cost = np.sum((basis @ coeff - target) ** 2)
        if cost < best_cost:
            best_cost = cost
            start = np.array([omega, decay, np.arctan2(coeff[1], coeff[0])])
    return start, (low, high)


def _len_transitions(axis: Real, x: Real, states: int) -> Real:
    omega, decay, phase = x
    probability = 0.5 * (1 - np.exp(-decay * axis) * np.cos(omega * axis - phase))
    return _exchange(probability, states)


def _exchange(probability: Real, states: int) -> Real:
    """Exchange g and e with the supplied probability, leaving f unchanged."""
    change = np.zeros((states, states))
    change[:2, :2] = [[-1, 1], [1, -1]]
    return np.eye(states) + probability[:, None, None] * change


# A pulse supplies its start/bounds in role coordinates, and evaluates D in
# those same coordinates. All labeling, reweighting and plotting use that D.
_Start = Callable[[Real, Real, Real], tuple[Real, Box]]
_Transitions = Callable[[Real, Real, int], Real]


@dataclass(frozen=True)
class _PulseCurve:
    axis: Real
    start: _Start
    transitions: _Transitions

    def in_iq_order(
        self, free: TransitionFit, population: Real, order: NDArray[np.intp]
    ) -> TransitionCurve:
        states = order.size
        d = free.schedule.between_pairs
        g, e = order[:2]
        exchange = (d[:, g, e] + d[:, e, g]) / 2
        x0, bounds = self.start(self.axis, population[order], exchange)
        i, j = off_diagonal(states)
        inverse = np.argsort(order)
        row, col = inverse[i], inverse[j]
        lo, hi = bounds
        step = 1e-6 * np.minimum(np.maximum(np.abs(x0), 1e-3), hi - lo)

        def entries(x: Real) -> Real:
            return self.transitions(self.axis, x, states)[:, row, col].ravel()

        def jacobian(x: Real) -> Real:
            return np.column_stack(
                [
                    (entries(x + offset) - entries(x - offset)) / (2 * h)
                    for offset, h in zip(np.diag(step), step, strict=True)
                ]
            )

        return TransitionCurve(x0, bounds, entries, jacobian)


def _fit_pulsed(
    axis: Real,
    sums: ReadoutChainSums,
    name: str,
    start: _Start,
    transitions: _Transitions,
) -> tuple[PulsedChainFit, CurveFit]:
    if axis.ndim != 1 or axis.size < 4 or not np.isfinite(axis).all():
        raise ValueError(
            f"Readout-chain {name} needs at least four finite sweep coordinates"
        )
    if np.any(np.diff(axis) <= 0):
        raise ValueError(f"Readout-chain {name} sweep must be strictly increasing")
    if sums.sums.ndim != 2 or sums.sums.shape[0] != axis.size:
        raise ValueError("Expected one row of 49 readout-chain sums per sweep point")
    begun = perf_counter()
    longest = int(np.argmax(np.abs(axis)))
    pulse = _PulseCurve(axis, start, transitions)
    with threadpool_limits(limits=1, user_api="blas"):
        free = _stage_one(name, sums, 2, longest)
        detection = FDetection(free.j, detection_line(axis.size))
        if detection.j > detection.line:
            free = _stage_one(name, sums, 3, longest)
        try:
            return _fit_curve_and_readout(pulse, free, longest, detection, begun)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            model = "Two-state" if free.schedule.initial.size == 2 else "Three-state"
            raise AnalysisFailed(
                f"{model} readout-chain {name} stage two: {exc}"
            ) from exc


def _stage_one(
    name: str, sums: ReadoutChainSums, states: int, longest: int
) -> TransitionFit:
    try:
        return fit_transitions(sums, states, longest)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        model = "Two-state" if states == 2 else "Three-state"
        raise AnalysisFailed(f"{model} readout-chain {name} stage one: {exc}") from exc


def _select_curve(
    pulse: _PulseCurve, free: TransitionFit, longest: int
) -> tuple[NDArray[np.intp], CurveStart]:
    states = free.schedule.initial.size
    population = gth_stationary(
        free.schedule.between_pairs[longest], np.full(states, 1 / states)
    )
    ranked = np.argsort(-population, kind="stable")
    orders = (
        [ranked]
        if states == 2
        else [
            np.array([g, e, 3 - g - e], dtype=np.intp)
            for g, e in combinations(ranked, 2)
        ]
    )
    scale = marginal_curve_errors(free)
    trials = [
        (order, start_curve(free, pulse.in_iq_order(free, population, order), scale))
        for order in orders
    ]
    return min(trials, key=lambda trial: (not trial[1].converged, trial[1].j))


def _fit_curve_and_readout(
    pulse: _PulseCurve,
    free: TransitionFit,
    longest: int,
    detection: FDetection,
    begun: float,
) -> tuple[PulsedChainFit, CurveFit]:
    order, first = _select_curve(pulse, free, longest)
    result = refine_curve(free, first)
    aligned = align_readout(free, first.curve.entries(result.x))
    states = order.size
    inverse = np.argsort(order)
    observed = free.schedule
    transition = pulse.transitions(pulse.axis, result.x, states)
    schedule = ReadoutSchedule(
        transition[:, inverse][:, :, inverse],
        observed.initial,
        observed.block_counts,
        observed.pair_counts,
    )
    readout = permute_readout(free.readout_at(aligned.x, schedule), order)
    line = np.linspace(pulse.axis[0], pulse.axis[-1], 241)
    plot = TransitionPlotData(
        pulse.axis,
        aligned.probabilities[:, order[0], order],
        aligned.stderr[:, order[0], order],
        line,
        pulse.transitions(line, result.x, states)[:, 0],
    )
    return PulsedChainFit(
        ReadoutChainStatus.TWO_STATE if states == 2 else ReadoutChainStatus.THREE_STATE,
        free.converged and result.converged,
        report_readout(readout, "gef"[:states]),
        result.j / result.dof,
        visibility(readout) if states == 3 else None,
        detection,
        perf_counter() - begun,
        plot,
    ), result
