from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import isclose, isfinite
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import nnls

from .base import FitResult, fit_func
from .quality import FitQuality, compute_fit_quality
from .shared import FitDiagnostics, FitTrace, ParameterSpec, SharedFitResult, fit_shared

RATE_UPPER_GUESS_MULTIPLIER = 5.0
SINGLE_INITIAL_GROUND_BOUND = 0.01
SINGLE_INITIAL_EXCITED_BOUND = 0.001
DUAL_INITIAL_POPULATION_BOUND = 0.01

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TransitionRates:
    ge: float
    eg: float
    eo: float
    oe: float
    go: float
    og: float

    NAMES: ClassVar[tuple[str, ...]] = (
        "rate_ge",
        "rate_eg",
        "rate_eo",
        "rate_oe",
        "rate_go",
        "rate_og",
    )

    @classmethod
    def from_values(cls, values: Mapping[str, float]) -> TransitionRates:
        return cls(*(values[name] for name in cls.NAMES))

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        return self.ge, self.eg, self.eo, self.oe, self.go, self.og

    def as_array(self) -> NDArray[np.float64]:
        return np.asarray(self.as_tuple(), dtype=np.float64)


@dataclass(frozen=True)
class DualTransitionRateFitResult:
    """Joint three-level fit of the g- and e-prepared populations.

    rates and rate_errors are in 1/µs. fitted_populations1 and 2 are the model at
    the fitted times after g and e preparation. initial_populations1 and 2 are
    the fitted (g, e) fractions at start_time, the first fitted time in µs.
    fit_quality describes the residuals and named parameter errors.
    """

    rates: TransitionRates
    rate_errors: TransitionRates
    fitted_populations1: NDArray[np.float64]
    fitted_populations2: NDArray[np.float64]
    initial_populations1: tuple[float, float]
    initial_populations2: tuple[float, float]
    start_time: float
    fit_quality: FitQuality
    shared_fit: SharedFitResult

    @property
    def decay_times(self) -> tuple[float, ...]:
        """Both decay times in µs, that of the dominant e-population mode first.

        See excited_population_decay_times for the order and its ValueError.
        """
        times = excited_population_decay_times(self.rates)
        return times.t1, times.t1_b

    def curve(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the fit at times in µs, shape (time, preparation g/e, class)."""
        elapsed = times - self.start_time
        return np.stack(
            [model_func(elapsed, *self.model_parameters(k)) for k in (1, 2)], axis=1
        )

    @property
    def covariance(self) -> NDArray[np.float64]:
        return self.shared_fit.covariance

    @property
    def diagnostics(self) -> FitDiagnostics:
        return self.shared_fit.diagnostics

    def model_parameters(
        self, dataset: int
    ) -> tuple[float, float, float, float, float, float, float, float]:
        if dataset == 1:
            initial = self.initial_populations1
        elif dataset == 2:
            initial = self.initial_populations2
        else:
            raise ValueError("dataset must be 1 or 2")
        return (*self.rates.as_tuple(), *initial)


# tolerated: curve_fit and shared FitTrace unpack six rates plus two initial populations.
def model_func(  # noqa: PLR0913
    t: NDArray[np.float64],
    T_ge: float,
    T_eg: float,
    T_eo: float,
    T_oe: float,
    T_go: float,
    T_og: float,
    pg0: float,
    pe0: float,
) -> NDArray[np.float64]:
    P0 = np.array([pg0, pe0, 1.0 - pg0 - pe0])
    M = np.array(
        [
            [-(T_ge + T_go), T_eg, T_og],
            [T_ge, -(T_eg + T_eo), T_oe],
            [T_go, T_eo, -(T_og + T_oe)],
        ]
    )

    # P(t) = exp(Mt) P(0) = V exp(Dt) V^-1 P(0)
    evals, evecs = np.linalg.eig(M)
    W = evecs * np.linalg.solve(evecs, P0)
    exp_terms = np.exp(np.outer(t, evals))
    P_t = exp_terms @ W.T

    return np.real(P_t)


def guess_initial_params(
    populations: NDArray[np.float64], times: NDArray[np.float64]
) -> tuple[float, float, float, float, float, float, float, float]:
    """
    使用積分法最小平方估計三能階系統速率常數。
    假設 populations 欄位順序為: [Ground (g), Excited (e), Other (o)]
    """
    # 1. 數值積分: \int P(dt)
    P_int = cumulative_trapezoid(populations, times, axis=0, initial=0)

    # 2. 差分: P(t) - P(0)
    P0 = populations[0]
    delta_P = populations - P0

    # 初始機率分布
    pg0 = max(0.0, min(1.0, P0[0]))
    pe0 = max(0.0, min(1.0, P0[1]))

    # Variable order in x: [T_ge, T_eg, T_eo, T_oe, T_go, T_og]
    # Index mapping:        0     1     2     3     4     5

    Ig = P_int[:, 0]
    Ie = P_int[:, 1]
    Io = P_int[:, 2]

    # Zeros array for padding
    Z = np.zeros_like(Ig)

    # Construct Matrix A for Ax = b
    # Equation for g: Pg - Pg0 = -Ig(T_ge + T_go) + Ie(T_eg) + Io(T_og)
    # x coeffs: [-Ig, Ie, 0, 0, -Ig, Io]
    A_g = np.stack([-Ig, Ie, Z, Z, -Ig, Io], axis=1)
    b_g = delta_P[:, 0]

    # Equation for e: Pe - Pe0 = Ig(T_ge) + Io(T_oe) - Ie(T_eg + T_eo)
    # x coeffs: [Ig, -Ie, -Ie, Io, 0, 0]
    A_e = np.stack([Ig, -Ie, -Ie, Io, Z, Z], axis=1)
    b_e = delta_P[:, 1]

    # Equation for o: Po - Po0 = Ig(T_go) + Ie(T_eo) - Io(T_og + T_oe)
    # x coeffs: [Z, Z, Ie, -Io, Ig, -Io]
    A_o = np.stack([Z, Z, Ie, -Io, Ig, -Io], axis=1)
    b_o = delta_P[:, 2]

    # Stack all equations
    A = np.vstack([A_g, A_e, A_o])
    b = np.concatenate([b_g, b_e, b_o])

    # Solve Ax = b subject to x >= 0
    x, _ = nnls(A, b)

    T_ge, T_eg, T_eo, T_oe, T_go, T_og = x

    return T_ge, T_eg, T_eo, T_oe, T_go, T_og, pg0, pe0


def fit_transition_rates(
    times: NDArray[np.float64], populations: NDArray[np.float64]
) -> tuple[
    tuple[float, float, float, float, float, float],
    tuple[float, float, float, float, float, float],
    NDArray[np.float64],
    FitResult,
]:
    """
    Returns:
        fitted_rates: (T_ge, T_eg, T_eo, T_oe, T_go, T_og)
        fit_populations: Fitted populations over time
        (pOpt, pCov)
    """
    pass_times = times - times[0]

    p0_guess = guess_initial_params(populations, pass_times)

    R_ge, R_eg, R_eo, R_oe, R_go, R_og, p0_g, p0_e = p0_guess

    max_R = RATE_UPPER_GUESS_MULTIPLIER * float(
        np.max([R_ge, R_eg, R_eo, R_oe, R_go, R_og])
    )
    pOpt, pCov = fit_func(
        pass_times,
        populations.flatten(),
        lambda *args: model_func(*args).flatten(),
        p0_guess,
        bounds=(
            [0.0] * 6
            + [
                max(0, p0_g - SINGLE_INITIAL_GROUND_BOUND),
                max(0, p0_e - SINGLE_INITIAL_EXCITED_BOUND),
            ],
            [max_R] * 6
            + [
                min(1, p0_g + SINGLE_INITIAL_GROUND_BOUND),
                min(1, p0_e + SINGLE_INITIAL_EXCITED_BOUND),
            ],
        ),
    )

    fit_populations = model_func(pass_times, *pOpt)

    R_ge, R_eg, R_eo, R_oe, R_go, R_og, *_ = pOpt

    rates = (R_ge, R_eg, R_eo, R_oe, R_go, R_og)
    rate_errs = tuple(np.sqrt(np.diag(pCov))[:6])

    return rates, rate_errs, fit_populations, (pOpt, pCov)


def guess_dual_initial_params(
    populations1: NDArray[np.float64],
    populations2: NDArray[np.float64],
    times: NDArray[np.float64],
) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    """
    使用積分法最小平方估計三能階系統速率常數。
    假設 populations 欄位順序為: [Ground (g), Excited (e), Other (o)]
    """
    # 1. 數值積分: \int P(dt)
    P1_int = cumulative_trapezoid(populations1, times, axis=0, initial=0)
    P2_int = cumulative_trapezoid(populations2, times, axis=0, initial=0)
    P_int = np.concatenate([P1_int, P2_int], axis=0)

    # 2. 差分: P(t) - P(0)
    P0_1 = populations1[0]
    P0_2 = populations2[0]
    delta_P1 = populations1 - P0_1
    delta_P2 = populations2 - P0_2
    delta_P = np.concatenate([delta_P1, delta_P2], axis=0)

    # 初始機率分布
    pg0_1 = max(0.0, min(1.0, P0_1[0]))
    pe0_1 = max(0.0, min(1.0, P0_1[1]))
    pg0_2 = max(0.0, min(1.0, P0_2[0]))
    pe0_2 = max(0.0, min(1.0, P0_2[1]))

    # Variable order in x: [T_ge, T_eg, T_eo, T_oe, T_go, T_og]
    # Index mapping:        0     1     2     3     4     5

    Ig = P_int[:, 0]
    Ie = P_int[:, 1]
    Io = P_int[:, 2]

    # Zeros array for padding
    Z = np.zeros_like(Ig)

    # Construct Matrix A for Ax = b
    # Equation for g: Pg - Pg0 = -Ig(T_ge + T_go) + Ie(T_eg) + Io(T_og)
    # x coeffs: [-Ig, Ie, 0, 0, -Ig, Io]
    A_g = np.stack([-Ig, Ie, Z, Z, -Ig, Io], axis=1)
    b_g = delta_P[:, 0]

    # Equation for e: Pe - Pe0 = Ig(T_ge) + Io(T_oe) - Ie(T_eg + T_eo)
    # x coeffs: [Ig, -Ie, -Ie, Io, 0, 0]
    A_e = np.stack([Ig, -Ie, -Ie, Io, Z, Z], axis=1)
    b_e = delta_P[:, 1]

    # Equation for o: Po - Po0 = Ig(T_go) + Ie(T_eo) - Io(T_og + T_oe)
    # x coeffs: [Z, Z, Ie, -Io, Ig, -Io]
    A_o = np.stack([Z, Z, Ie, -Io, Ig, -Io], axis=1)
    b_o = delta_P[:, 2]

    # Stack all equations
    A = np.vstack([A_g, A_e, A_o])
    b = np.concatenate([b_g, b_e, b_o])

    # Solve Ax = b subject to x >= 0
    x, _ = nnls(A, b)

    T_ge, T_eg, T_eo, T_oe, T_go, T_og = x

    return (T_ge, T_eg, T_eo, T_oe, T_go, T_og, pg0_1, pe0_1, pg0_2, pe0_2)


def fit_dual_transition_rates(
    times: NDArray[np.float64],
    populations1: NDArray[np.float64],
    populations2: NDArray[np.float64],
) -> DualTransitionRateFitResult:
    """Fit g- and e-prepared g/e/third-class populations with six shared rates.

    times are in µs; populations1 (g preparation) and populations2 (e
    preparation) are fractions of shape (time, 3).
    """

    pass_times = times - times[0]
    p0_guess = guess_dual_initial_params(populations1, populations2, pass_times)
    p0_g1, p0_e1 = p0_guess[6], p0_guess[7]
    p0_g2, p0_e2 = p0_guess[8], p0_guess[9]
    max_rate = RATE_UPPER_GUESS_MULTIPLIER * float(np.max(p0_guess[:6]))

    dataset1_names = (*TransitionRates.NAMES, "dataset1_pg0", "dataset1_pe0")
    dataset2_names = (*TransitionRates.NAMES, "dataset2_pg0", "dataset2_pe0")
    parameters = [
        ParameterSpec(name, initial, limits=(0.0, max_rate))
        for name, initial in zip(TransitionRates.NAMES, p0_guess[:6], strict=True)
    ]
    parameters.extend(
        (
            ParameterSpec(
                "dataset1_pg0",
                p0_g1,
                limits=(
                    max(0.0, p0_g1 - DUAL_INITIAL_POPULATION_BOUND),
                    min(1.0, p0_g1 + DUAL_INITIAL_POPULATION_BOUND),
                ),
            ),
            ParameterSpec(
                "dataset1_pe0",
                p0_e1,
                limits=(
                    max(0.0, p0_e1 - DUAL_INITIAL_POPULATION_BOUND),
                    min(1.0, p0_e1 + DUAL_INITIAL_POPULATION_BOUND),
                ),
            ),
            ParameterSpec(
                "dataset2_pg0",
                p0_g2,
                limits=(
                    max(0.0, p0_g2 - DUAL_INITIAL_POPULATION_BOUND),
                    min(1.0, p0_g2 + DUAL_INITIAL_POPULATION_BOUND),
                ),
            ),
            ParameterSpec(
                "dataset2_pe0",
                p0_e2,
                limits=(
                    max(0.0, p0_e2 - DUAL_INITIAL_POPULATION_BOUND),
                    min(1.0, p0_e2 + DUAL_INITIAL_POPULATION_BOUND),
                ),
            ),
        )
    )

    shared_fit = fit_shared(
        traces=(
            FitTrace(pass_times, populations1, model_func, dataset1_names),
            FitTrace(pass_times, populations2, model_func, dataset2_names),
        ),
        parameters=parameters,
    )
    rates = TransitionRates.from_values(shared_fit.values)
    rate_errors = TransitionRates(
        *(np.sqrt(shared_fit.variance(name)) for name in TransitionRates.NAMES)
    )
    initial_populations1 = (
        shared_fit.values["dataset1_pg0"],
        shared_fit.values["dataset1_pe0"],
    )
    initial_populations2 = (
        shared_fit.values["dataset2_pg0"],
        shared_fit.values["dataset2_pe0"],
    )
    fitted_populations1 = model_func(
        pass_times, *rates.as_tuple(), *initial_populations1
    )
    fitted_populations2 = model_func(
        pass_times, *rates.as_tuple(), *initial_populations2
    )
    return DualTransitionRateFitResult(
        rates=rates,
        rate_errors=rate_errors,
        fitted_populations1=fitted_populations1,
        fitted_populations2=fitted_populations2,
        initial_populations1=initial_populations1,
        initial_populations2=initial_populations2,
        start_time=float(times[0]),
        fit_quality=_joint_fit_quality(
            (populations1, populations2),
            (fitted_populations1, fitted_populations2),
            shared_fit,
        ),
        shared_fit=shared_fit,
    )


def _joint_fit_quality(
    measured: tuple[NDArray[np.float64], NDArray[np.float64]],
    fitted: tuple[NDArray[np.float64], NDArray[np.float64]],
    shared_fit: SharedFitResult,
) -> FitQuality:
    return compute_fit_quality(
        np.concatenate([trace.ravel() for trace in measured]),
        np.concatenate([trace.ravel() for trace in fitted]),
        {name: shared_fit.values[name] for name in shared_fit.parameter_names},
        shared_fit.covariance,
    )


def _two_level_model(
    t: NDArray[np.float64], rate_ge: float, rate_eg: float, pe0: float
) -> NDArray[np.float64]:
    total = rate_ge + rate_eg
    # Both rates zero means the populations stay where they started.
    plateau = rate_ge / total if total > 0 else pe0
    excited = plateau + (pe0 - plateau) * np.exp(-total * t)
    return np.stack([1 - excited, excited], axis=-1)


@dataclass(frozen=True)
class TwoLevelDecayFit:
    """Joint two-level fit of the g- and e-prepared populations.

    rate_ge and rate_eg are the excitation and decay rates in 1/µs.
    initial_excited holds the fitted e fractions at start_time, the first fitted
    time in µs, after g and e preparation. fit_quality describes the residuals
    and named parameter errors.
    """

    rate_ge: float
    rate_eg: float
    initial_excited: tuple[float, float]
    start_time: float
    fit_quality: FitQuality
    shared_fit: SharedFitResult

    @property
    def decay_times(self) -> tuple[float, ...]:
        """The single decay time in µs, 1 / (rate_ge + rate_eg)."""
        return (1.0 / (self.rate_ge + self.rate_eg),)

    @property
    def diagnostics(self) -> FitDiagnostics:
        return self.shared_fit.diagnostics

    def curve(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the fit at times in µs, shape (time, preparation g/e, class g/e)."""
        elapsed = times - self.start_time
        return np.stack(
            [
                _two_level_model(elapsed, self.rate_ge, self.rate_eg, excited)
                for excited in self.initial_excited
            ],
            axis=1,
        )


def fit_two_level_decay(
    times: NDArray[np.float64],
    populations_g: NDArray[np.float64],
    populations_e: NDArray[np.float64],
) -> TwoLevelDecayFit:
    """Fit g- and e-prepared g/e populations with one shared pair of rates.

    times are in µs; populations_g and populations_e are the fractions after g
    and e preparation, shape (time, 2). Populations that do not decay raise
    ValueError. The result reads like that of fit_dual_transition_rates.
    """
    elapsed = times - times[0]
    # d(e)/dt = ge * g - eg * e, integrated so that the rates enter linearly.
    integrals, changes = [], []
    for populations in (populations_g, populations_e):
        area = cumulative_trapezoid(populations, elapsed, axis=0, initial=0)
        integrals.append(np.stack([area[:, 0], -area[:, 1]], axis=1))
        changes.append(populations[:, 1] - populations[0, 1])
    guess, _ = nnls(np.concatenate(integrals), np.concatenate(changes))
    if not guess.any():
        raise ValueError("g- and e-prepared populations do not decay")
    max_rate = RATE_UPPER_GUESS_MULTIPLIER * float(guess.max())
    names = ("rate_ge", "rate_eg", "initial_e_after_g", "initial_e_after_e")
    starts = [float(np.clip(p[0, 1], 0, 1)) for p in (populations_g, populations_e)]
    shared_fit = fit_shared(
        traces=[
            FitTrace(elapsed, populations, _two_level_model, (*names[:2], start))
            for populations, start in zip(
                (populations_g, populations_e), names[2:], strict=True
            )
        ],
        parameters=[
            *(
                ParameterSpec(name, float(rate), limits=(0.0, max_rate))
                for name, rate in zip(names[:2], guess, strict=True)
            ),
            *(
                ParameterSpec(name, start, limits=(0.0, 1.0))
                for name, start in zip(names[2:], starts, strict=True)
            ),
        ],
    )
    rate_ge, rate_eg, after_g, after_e = (shared_fit.values[name] for name in names)
    if rate_ge + rate_eg <= 0:
        raise ValueError("g- and e-prepared populations do not decay")
    fitted = tuple(
        _two_level_model(elapsed, rate_ge, rate_eg, start)
        for start in (after_g, after_e)
    )
    return TwoLevelDecayFit(
        rate_ge=rate_ge,
        rate_eg=rate_eg,
        initial_excited=(after_g, after_e),
        start_time=float(times[0]),
        fit_quality=_joint_fit_quality(
            (populations_g, populations_e), (fitted[0], fitted[1]), shared_fit
        ),
        shared_fit=shared_fit,
    )


def fit_population_decay(
    times: NDArray[np.float64],
    populations_g: NDArray[np.float64],
    populations_e: NDArray[np.float64],
) -> TwoLevelDecayFit | DualTransitionRateFitResult:
    """Fit g- and e-prepared populations with as many levels as there are classes.

    Arguments are those of fit_two_level_decay, with 2 or 3 classes on the last
    axis; another number raises ValueError. Two classes use fit_two_level_decay
    and three use fit_dual_transition_rates. Call either directly to choose the
    model yourself. Both results give decay_times, curve and fit_quality.
    """
    classes = populations_g.shape[-1]
    if classes == 2:
        return fit_two_level_decay(times, populations_g, populations_e)
    if classes == 3:
        return fit_dual_transition_rates(times, populations_g, populations_e)
    raise ValueError(f"population decay needs 2 or 3 classes, got {classes}")


def calc_lambdas(
    rate: TransitionRates | tuple[float, float, float, float, float, float],
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    T_ge, T_eg, T_eo, T_oe, T_go, T_og = (
        rate.as_tuple() if isinstance(rate, TransitionRates) else rate
    )
    M = [
        [-(T_ge + T_go), T_eg, T_og],
        [T_ge, -(T_eg + T_eo), T_oe],
        [T_go, T_eo, -(T_og + T_oe)],
    ]
    lambdas, vectors = np.linalg.eig(M)

    lambdas = -np.real(lambdas)
    vectors = vectors.astype(np.complex128)

    sort_idxs = np.argsort(lambdas)
    lambdas = lambdas[sort_idxs]
    vectors = vectors[:, sort_idxs]

    return lambdas, vectors


@dataclass(frozen=True)
class ExcitedPopulationDecayTimes:
    """Decay times in µs for the two modes of e-prepared e population.

    t1 is the time of the mode with the larger absolute amplitude.
    t1_b is the other mode's time. If the amplitudes tie, t1 is the longer time.
    """

    t1: float
    t1_b: float


def _validate_decay_modes(rates: TransitionRates) -> None:
    values = rates.as_tuple()
    if any(not isfinite(rate) or rate < 0.0 for rate in values):
        raise ValueError("Transition rates must be finite and nonnegative")

    # Restrict the generator to deviations with p_other = -p_g - p_e.
    # Exact arithmetic distinguishes a zero or defective mode from nearby
    # valid modes without a rate threshold or dependence on eigensolve roundoff.
    ge, eg, eo, oe, go, og = (Fraction(float(rate)) for rate in values)
    a, b = -(ge + go + og), eg - og
    c, d = ge - oe, -(eg + eo + oe)
    if a * d == b * c:
        raise ValueError("Transition rates must yield two finite decaying modes")
    if (a - d) ** 2 + 4 * b * c == 0 and not (a == d and b == c == 0):
        raise ValueError(
            "Transition rates must yield two finite decaying modes with independent eigenvectors"
        )


def excited_population_decay_times(
    rates: TransitionRates,
) -> ExcitedPopulationDecayTimes:
    """Name the two fitted decay times by their amplitudes for pure e preparation.

    rates contains finite, nonnegative g/e/other transition rates in µs⁻¹.
    Only the two nonstationary modes enter the comparison. Log a tie and put
    the longer time first. A complex-conjugate pair has two equal envelope
    decay times. Raise ValueError if two independent decaying modes cannot
    be resolved with finite times and amplitudes.
    """
    _validate_decay_modes(rates)
    try:
        lambdas, vectors = calc_lambdas(rates)
        weights = np.linalg.solve(vectors, np.array([0.0, 1.0, 0.0]))
    except np.linalg.LinAlgError as error:
        raise ValueError("Could not resolve the two finite decaying modes") from error
    slow_rate, fast_rate = float(lambdas[1]), float(lambdas[2])
    if not (isfinite(slow_rate) and isfinite(fast_rate) and 0 < slow_rate <= fast_rate):
        raise ValueError("Transition rates must yield two finite decaying modes")
    slow, fast = 1.0 / slow_rate, 1.0 / fast_rate
    # Project each eigenmode onto the observed e population, not its full norm.
    slow_amp = float(abs(weights[1])) * float(abs(vectors[1, 1]))
    fast_amp = float(abs(weights[2])) * float(abs(vectors[1, 2]))
    if not all(isfinite(value) for value in (slow, fast, slow_amp, fast_amp)):
        raise ValueError("Could not resolve finite decay times and amplitudes")
    # Allow for roundoff from the eigensolve when comparing equal amplitudes.
    if isclose(slow_amp, fast_amp, rel_tol=1e-15):
        logger.info(
            "Equal e-population mode amplitudes; using longer decay time for T1"
        )
    elif fast_amp > slow_amp:
        return ExcitedPopulationDecayTimes(t1=fast, t1_b=slow)
    return ExcitedPopulationDecayTimes(t1=slow, t1_b=fast)


@dataclass(frozen=True)
class PopulationDecayAnalysis:
    """Compact result of one joint fit of g- and e-prepared populations.

    decay_times are in µs, that of the dominant e-population mode first: one for
    a two-level fit, two for a three-level fit. fit_quality describes the joint
    fit's residuals and named optimizer parameter errors; unavailable metrics
    are None with issues, not an acceptance decision.
    """

    decay_times: tuple[float, ...]
    fit_quality: FitQuality
