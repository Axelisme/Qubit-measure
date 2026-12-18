"""Fit pulsed transitions from readout-chain statistics without an equilibrium reset."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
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
from ._readout_chain_wait import (
    coherence_wait_start,
    decode_coherence_wait,
    decode_wait,
    wait_start,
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
    model assumes a g–e rotation angle proportional to gain. It does not
    model relaxation during the pulse or drive of f. Free flip-probability
    limits absorb offsets and contrast loss without identifying their causes.
    The fit does not report these limits.
    Invalid inputs raise ValueError. A numerical failure raises AnalysisFailed
    naming the model and stage; lack of convergence alone returns estimates.
    """
    name = "amplitude Rabi"
    base, result = _fit_pulsed(gains, sums, name, _amp_start, _amp_transitions)
    with _numerical_stage(base.status, name, "reported values"):
        pi_gain = fitted_value(
            float(result.x[0]), np.array([1.0, 0, 0]), result.covariance
        )
        pi2_gain = fitted_value(
            float(result.x[0] / 2), np.array([0.5, 0, 0]), result.covariance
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
        pi_gain,
        pi2_gain,
    )


def _amp_start(axis: Real, _population: Real, exchange: Real) -> tuple[Real, Box]:
    lo = np.array([np.min(np.diff(axis))])
    hi = np.array([10 * np.max(np.abs(axis))])
    grid = np.geomspace(lo[0], hi[0], 512)
    trials = _amp_probability(axis, grid[:, None])
    best = int(np.argmin(np.sum((trials - exchange) ** 2, axis=1)))
    return _with_flip_limits(grid[[best]], (lo, hi))


def _amp_probability(axis: Real, gain: Real) -> Real:
    return 0.5 * (1 - np.cos(np.pi * axis / gain))


def _amp_transitions(axis: Real, x: Real, states: int) -> Real:
    return _exchange(_rescale_flip(_amp_probability(axis, x[:1]), x[-2:]), states)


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
    The model assumes g–e rotations, no drive of f and single-exponential
    damping. A fixed phase accounts for rotation lost on the rise and fall.
    Free flip-probability limits absorb pulse imperfections and are not reported.
    Invalid inputs raise ValueError. Numerical failures raise AnalysisFailed
    naming the model and stage; lack of convergence alone returns estimates.
    """
    if np.any(lengths_us < 0):
        raise ValueError("Readout-chain length Rabi needs nonnegative pulse lengths")
    name = "length Rabi"
    base, result = _fit_pulsed(lengths_us, sums, name, _len_start, _len_transitions)
    with _numerical_stage(base.status, name, "reported values"):
        omega, _, phase = result.x[:3]
        # The solve has no phase boundaries. Choose one turn so π/2 length is nonnegative.
        phase = (phase + np.pi / 2) % (2 * np.pi) - np.pi / 2
        pi_length = float((np.pi + phase) / omega)
        pi2_length = float((np.pi / 2 + phase) / omega)
        covariance = result.covariance[:3, :3]
        pi = fitted_value(pi_length, np.array([-pi_length, 0, 1]) / omega, covariance)
        pi2 = fitted_value(
            pi2_length, np.array([-pi2_length, 0, 1]) / omega, covariance
        )
        frequency = fitted_value(
            float(omega / (2 * np.pi)), np.array([1 / (2 * np.pi), 0, 0]), covariance
        )
    return LenRabiFit(
        base.status,
        base.converged,
        base.readout,
        base.j_per_dof,
        base.f_visibility,
        base.f_detection,
        base.elapsed_s,
        base.plot,
        pi,
        pi2,
        frequency,
    )


def _len_start(axis: Real, _population: Real, exchange: Real) -> tuple[Real, Box]:
    longest = axis[-1]
    low = np.array([np.pi / (10 * longest), 0, -np.inf])
    high = np.array([np.pi / np.min(np.diff(axis)), 10 / longest, np.inf])
    decay = 0.1 / longest
    envelope = np.exp(-decay * axis)
    target = -exchange
    best_cost = np.inf
    start = np.array([low[0], decay, 0])
    for omega in np.geomspace(low[0], high[0], 512):
        angles = omega * axis
        basis = np.column_stack(
            (envelope * np.cos(angles), envelope * np.sin(angles), np.ones_like(axis))
        )
        coeff, _, _, _ = np.linalg.lstsq(basis, target, rcond=None)
        cost = np.sum((basis @ coeff - target) ** 2)
        if cost < best_cost:
            best_cost = cost
            start = np.array([omega, decay, np.arctan2(coeff[1], coeff[0])])
    return _with_flip_limits(start, (low, high))


def _len_transitions(axis: Real, x: Real, states: int) -> Real:
    omega, decay, phase = x[:3]
    ideal = 0.5 * (1 - np.exp(-decay * axis) * np.cos(omega * axis - phase))
    return _exchange(_rescale_flip(ideal, x[-2:]), states)


@dataclass(frozen=True)
class RamseyFit(PulsedChainFit):
    """Free-evolution coherence and readout from a Ramsey delay sweep."""

    t2_star_us: FittedValue
    """Total coherence lifetime in µs and its standard error."""
    fringe_mhz: FittedValue
    """Positive fringe frequency including the applied ramp, and its standard error."""


def fit_readout_chain_ramsey(
    delays_us: NDArray[np.float64], sums: ReadoutChainSums
) -> RamseyFit:
    """Fit T2* and the positive, ramp-inclusive fringe frequency.

    Pass at least four finite, strictly increasing nonnegative delays in µs,
    each with 49 sums and its block and pair counts in acquisition order.
    The model assumes pulses do not excite f and fits a single exponential for
    total coherence decay. Free flip-probability limits absorb pulse imperfections
    and are not reported. The three-state wait fits the equilibrium f population
    and one common pairwise rate, with g:e fixed at 3:1. Invalid inputs raise ValueError.
    Numerical failure raises AnalysisFailed naming the model and stage;
    lack of convergence alone still returns estimates.
    """
    if np.any(delays_us < 0):
        raise ValueError("Readout-chain Ramsey delays must be nonnegative")
    name = "Ramsey"
    base, result = _fit_pulsed(
        delays_us, sums, name, _ramsey_start, _ramsey_transitions
    )
    with _numerical_stage(base.status, name, "reported values"):
        omega = result.x[-4]
        omega_grad = np.zeros_like(result.x)
        omega_grad[-4] = 1 / (2 * np.pi)
        lifetime = _coherence_lifetime(result, -5)
        fringe = fitted_value(float(omega / (2 * np.pi)), omega_grad, result.covariance)
    return RamseyFit(
        base.status,
        base.converged,
        base.readout,
        base.j_per_dof,
        base.f_visibility,
        base.f_detection,
        base.elapsed_s,
        base.plot,
        lifetime,
        fringe,
    )


def _ramsey_start(axis: Real, population: Real, exchange: Real) -> tuple[Real, Box]:
    step = np.min(np.diff(axis))
    lo = np.array([0, 0, -np.inf])
    hi = np.array([5 / step, np.pi / step, np.inf])
    # Evaluate the nonzero periodogram bins at the actual delays; hardware
    # rounding need not leave an exactly uniform grid.
    frequencies = (
        2 * np.pi * np.fft.rfftfreq(8 * axis.size, d=np.mean(np.diff(axis)))[1:]
    )
    power = np.exp(-1j * frequencies[:, None] * axis) @ (exchange - exchange.mean())
    best = np.argmax(np.abs(power))
    omega = frequencies[best]
    seed = least_squares(
        lambda y: (
            0.5 + 0.5 * np.exp(-y[0] * axis) * np.cos(omega * axis + y[1]) - exchange
        ),
        [min(0.1 / axis[-1], hi[0]), np.angle(power[best])],
        bounds=(lo[[0, 2]], hi[[0, 2]]),
    )
    start, bounds = _with_flip_limits(np.array([seed.x[0], omega, seed.x[1]]), (lo, hi))
    if population.size == 2:
        return start, bounds
    return _prepend_coherence_wait(axis, population, start, bounds)


def _ramsey_transitions(axis: Real, x: Real, states: int) -> Real:
    decay, omega, phase = x[-5:-2]
    ideal = 0.5 * (1 + np.exp(-decay * axis) * np.cos(omega * axis + phase))
    probability = _rescale_flip(ideal, x[-2:])
    if states == 2:
        return _exchange(probability, states)
    wait = decode_coherence_wait(x[:-5])
    mix = _exchange(np.array([0.5]), 3)[0]
    correction = _exchange(probability - 0.5, 3) - np.eye(3)
    return _normalize_clipped_rows(mix @ wait.transitions(axis) @ mix + correction)


@dataclass(frozen=True)
class EchoFit(PulsedChainFit):
    """Refocused coherence and readout from a Hahn-echo delay sweep."""

    t2_echo_us: FittedValue
    """Coherence lifetime in µs and its standard error."""


def fit_readout_chain_echo(
    delays_us: NDArray[np.float64],
    sums: ReadoutChainSums,
    *,
    ramp_mhz: float | None = None,
) -> EchoFit:
    """Fit T2 echo from readout-chain sums at the saved phase-ramp frequency.

    Pass at least four finite, strictly increasing nonnegative total delays in
    µs and their sums and counts in acquisition order. Pass the actual saved
    ramp in MHz (zero is valid); the ramp is not fitted. The model assumes the
    pulses do not excite f and fits a single exponential for total coherence
    decay. Free flip-probability limits absorb pulse imperfections and are not
    reported. In three states, the midpoint π exchanges g and e between two
    thermal half-waits. These fit the equilibrium f population and one common
    pairwise rate, with g:e fixed at 3:1.
    Invalid inputs, including an unknown ramp, raise ValueError. Numerical
    failure raises AnalysisFailed; lack of convergence alone still returns
    an estimate and standard error.
    """
    if ramp_mhz is None or not np.isfinite(ramp_mhz):
        raise ValueError(
            "Readout-chain echo requires the saved actual phase ramp (MHz)"
        )
    if np.any(delays_us < 0):
        raise ValueError("Readout-chain echo delays must be nonnegative")
    omega = 2 * np.pi * ramp_mhz

    def contrast(axis: Real, decay: Real | float) -> Real:
        return np.exp(-decay * axis) * np.cos(omega * axis)

    def start(axis: Real, population: Real, exchange: Real) -> tuple[Real, Box]:
        maximum = 5 / np.min(np.diff(axis))
        grid = np.r_[0.0, np.geomspace(1e-4 / axis[-1], maximum, 256)]
        trials = 0.5 * (1 - contrast(axis, grid[:, None]))
        best = int(np.argmin(np.sum((trials - exchange) ** 2, axis=1)))
        seed, bounds = _with_flip_limits(
            grid[[best]], (np.array([0.0]), np.array([maximum]))
        )
        if population.size == 2:
            return seed, bounds
        return _prepend_coherence_wait(axis, population, seed, bounds)

    def transitions(axis: Real, x: Real, states: int) -> Real:
        ideal = 0.5 * (1 - contrast(axis, float(x[-3])))
        probability = _rescale_flip(ideal, x[-2:])
        if states == 2:
            return _exchange(probability, states)
        wait = decode_coherence_wait(x[:-3])
        mix, swap = _exchange(np.array([0.5, 1.0]), 3)
        half = wait.transitions(axis / 2)
        correction = _exchange(probability - 0.5, 3) - np.eye(3)
        return _normalize_clipped_rows(mix @ half @ swap @ half @ mix + correction)

    name = "echo"
    base, result = _fit_pulsed(delays_us, sums, name, start, transitions)
    with _numerical_stage(base.status, name, "reported values"):
        lifetime = _coherence_lifetime(result, -3)
    return EchoFit(
        base.status,
        base.converged,
        base.readout,
        base.j_per_dof,
        base.f_visibility,
        base.f_detection,
        base.elapsed_s,
        base.plot,
        lifetime,
    )


def _normalize_clipped_rows(transitions: Real) -> Real:
    """Clip negative entries and renormalize only the affected source rows."""
    clipped = np.any(transitions < 0, axis=-1)
    rows = np.maximum(transitions[clipped], 0)
    transitions[clipped] = rows / rows.sum(axis=-1, keepdims=True)
    return transitions


def _prepend_coherence_wait(
    axis: Real, population: Real, start: Real, bounds: Box
) -> tuple[Real, Box]:
    """Prefix the seed and bounds for the two thermal-wait parameters."""
    wait, (wait_lo, wait_hi) = coherence_wait_start(population, float(axis[-1]))
    lo, hi = bounds
    return np.r_[wait, start], (np.r_[wait_lo, lo], np.r_[wait_hi, hi])


def _coherence_lifetime(result: CurveFit, decay_index: int) -> FittedValue:
    """Report the inverse fitted total decay rate and its marginal uncertainty."""
    decay = result.x[decay_index]
    gradient = np.zeros_like(result.x)
    gradient[decay_index] = -1 / decay**2
    return fitted_value(float(1 / decay), gradient, result.covariance)


@dataclass(frozen=True)
class X180T1Fit(PulsedChainFit):
    """Relaxation and flip probability after a driven X180 pulse."""

    t1_us: FittedValue
    """Lifetime in µs of the dominant excited-population decay, with standard error."""
    flip_probability: FittedValue
    """Probability that the pulse interchanges g and e, with standard error."""
    leakage_to_f: FittedValue | None
    """Free g → f probability and marginal error at zero wait, if f and zero wait are present."""


def fit_readout_chain_x180_t1(
    delays_us: NDArray[np.float64], sums: ReadoutChainSums
) -> X180T1Fit:
    """Fit T1 and X180 flip probability from readout-chain sums in acquisition order.

    Pass at least four finite, nonnegative, strictly increasing delays in µs,
    each with a row of 49 sums and its block and pair counts. The pulse is an
    instantaneous, symmetric exchange with no drive of f. Each relaxation
    mode decays exponentially; T1 names the mode with the largest amplitude
    in e after a pulse from thermal equilibrium. The optional zero-wait leakage
    is measured independently of this model, including readout uncertainty.
    Invalid input raises ValueError; numerical failure raises AnalysisFailed
    naming the stage and model. Nonconvergence alone returns estimates.
    """
    if np.any(delays_us < 0):
        raise ValueError("Readout-chain X180 T1 delays must be nonnegative")
    pulse = _PulseCurve(delays_us, _x180_start, _x180_transitions, _x180_roles)
    name = "X180 T1"
    solution = _fit_pulse(pulse, sums, name)
    base, result = solution.report, solution.curve
    with _numerical_stage(base.status, name, "reported values"):
        states = solution.iq_roles.size
        lifetime = _x180_lifetime(result, states)
        flip = fitted_value(
            float(result.x[0]), np.eye(result.x.size)[0], result.covariance
        )
        leakage = _zero_wait_leakage(solution)
    return X180T1Fit(
        base.status,
        base.converged,
        base.readout,
        base.j_per_dof,
        base.f_visibility,
        base.f_detection,
        base.elapsed_s,
        base.plot,
        lifetime,
        flip,
        leakage,
    )


def _zero_wait_leakage(solution: "_PulsedSolution") -> FittedValue | None:
    if solution.iq_roles.size != 3 or solution.report.plot.axis[0] != 0:
        return None
    g, _, f = solution.iq_roles
    rows, columns = off_diagonal(3)
    entry = (rows == g) & (columns == f)
    return FittedValue(
        float(solution.free_transitions[0, g, f]),
        float(solution.free_errors[0, entry].item()),
    )


def _x180_start(axis: Real, population: Real, exchange: Real) -> tuple[Real, Box]:
    start, (lo, hi) = wait_start(population, float(axis[-1]))
    return np.r_[exchange[0], start], (np.r_[0.0, lo], np.r_[1.0, hi])


def _x180_transitions(axis: Real, x: Real, states: int) -> Real:
    return _exchange(x[:1], states) @ decode_wait(x[1:], states).transitions(axis)


def _x180_roles(x: Real, states: int) -> NDArray[np.intp]:
    p = decode_wait(x[1:], states).p
    return np.r_[np.argsort(-p[:2], kind="stable"), np.arange(2, states)]


def _x180_lifetime(result: CurveFit, states: int) -> FittedValue:
    x = result.x
    wait = decode_wait(x[1:], states)
    rates, vectors, similarity = wait.spectrum()
    root = np.sqrt(wait.p)
    excited = int(_x180_roles(x, states)[1])
    after_pulse = wait.p @ _exchange(x[:1], states)[0]
    amplitudes = (((after_pulse - wait.p) / root) @ vectors) * (
        root[excited] * vectors[excited]
    )
    mode = int(np.argmax(np.abs(amplitudes[:-1])))
    rate = rates[mode]
    vector = vectors[:, mode]
    # Detailed balance makes the derivative vᵀ S (dQ) S⁻¹ v. Changes of S cancel.
    gradient = vector @ (wait.dq * similarity) @ vector
    return fitted_value(
        float(-1 / rate), np.r_[0.0, gradient / rate**2], result.covariance
    )


def _with_flip_limits(start: Real, bounds: Box) -> tuple[Real, Box]:
    """Append lower and upper flip limits, seeded near the ideal endpoints."""
    lo, hi = bounds
    return np.r_[start, 0.01, 0.99], (np.r_[lo, 0, 0.5], np.r_[hi, 0.5, 1])


def _rescale_flip(ideal: Real, limits: Real) -> Real:
    """Map ideal flip probabilities from [0, 1] to the fitted limits."""
    lower, upper = limits
    return lower + (upper - lower) * ideal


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
    roles: Callable[[Real, int], NDArray[np.intp]] | None = None
    """Optional final fitted-state indices in g/e/f order, after role selection."""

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


@dataclass(frozen=True)
class _PulsedSolution:
    """Fit plus the free estimates needed for diagnostics outside the curve model."""

    report: PulsedChainFit
    curve: CurveFit
    iq_roles: NDArray[np.intp]
    """Stage-one IQ indices in final g/e/f order."""
    free_transitions: Real
    """Stage-one transition matrices in IQ order."""
    free_errors: Real
    """Stage-one marginal standard errors (point × off_diagonal(states))."""


@contextmanager
def _numerical_stage(
    status: ReadoutChainStatus, name: str, stage: str
) -> Generator[None]:
    """Translate numerical errors, naming the model and the failing stage."""
    try:
        yield
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        model = "Two-state" if status == ReadoutChainStatus.TWO_STATE else "Three-state"
        raise AnalysisFailed(f"{model} readout-chain {name} {stage}: {exc}") from exc


def _fit_pulsed(
    axis: Real,
    sums: ReadoutChainSums,
    name: str,
    start: _Start,
    transitions: _Transitions,
) -> tuple[PulsedChainFit, CurveFit]:
    # Most pulsed entries report only quantities described by the curve model.
    solution = _fit_pulse(_PulseCurve(axis, start, transitions), sums, name)
    return solution.report, solution.curve


def _fit_pulse(
    pulse: _PulseCurve, sums: ReadoutChainSums, name: str
) -> _PulsedSolution:
    axis = pulse.axis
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
    with threadpool_limits(limits=1, user_api="blas"):
        free = _stage_one(name, sums, 2, longest)
        detection = FDetection(free.j, detection_line(axis.size))
        status = ReadoutChainStatus.TWO_STATE
        if detection.j > detection.line:
            free = _stage_one(name, sums, 3, longest)
            status = ReadoutChainStatus.THREE_STATE
        with _numerical_stage(status, name, "stage two"):
            return _fit_curve_and_readout(pulse, free, longest, detection, begun)


def _stage_one(
    name: str, sums: ReadoutChainSums, states: int, longest: int
) -> TransitionFit:
    try:
        return fit_transitions(sums, states, longest)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        model = "Two-state" if states == 2 else "Three-state"
        raise AnalysisFailed(f"{model} readout-chain {name} stage one: {exc}") from exc


def _select_curve(
    pulse: _PulseCurve, free: TransitionFit, longest: int, scale: Real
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
) -> _PulsedSolution:
    scale = marginal_curve_errors(free)
    order, first = _select_curve(pulse, free, longest, scale)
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
    roles = np.arange(states) if pulse.roles is None else pulse.roles(result.x, states)
    iq_roles = order[roles]
    readout = permute_readout(free.readout_at(aligned.x, schedule), iq_roles)
    line = np.linspace(pulse.axis[0], pulse.axis[-1], 241)
    plot = TransitionPlotData(
        pulse.axis,
        aligned.probabilities[:, iq_roles[0], iq_roles],
        aligned.stderr[:, iq_roles[0], iq_roles],
        line,
        pulse.transitions(line, result.x, states)[:, roles[0], roles],
    )
    report = PulsedChainFit(
        ReadoutChainStatus.TWO_STATE if states == 2 else ReadoutChainStatus.THREE_STATE,
        free.converged and result.converged,
        report_readout(readout, "gef"[:states]),
        result.j / result.dof,
        visibility(readout) if states == 3 else None,
        detection,
        perf_counter() - begun,
        plot,
    )
    return _PulsedSolution(
        report,
        result,
        iq_roles,
        observed.between_pairs,
        scale.reshape(pulse.axis.size, -1),
    )
