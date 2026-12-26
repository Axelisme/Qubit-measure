"""Fit two shared-width resonances to a single complex IQ sweep (ADR-0085)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import IntEnum
from itertools import product
from math import gcd, isfinite
from numbers import Real
from operator import index
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.stats import chi2

from ._delay import AdjacentPhase, find_branch, max_grid_offset_error
from .base import get_rough_edelay

TwoPoleModel = Literal["hm", "t"]
# Roundoff budget for complex arithmetic on IQ scaled to unit peak magnitude.
_IQ_ROUNDOFF = 64.0 * np.finfo(np.float64).eps


@dataclass(frozen=True)
class TwoPoleOptions:
    """Controls for a two-pole IQ fit.

    `model` is hanger (hm) or transmission (t). Enable the independent
    amplitude-slope and phase-curvature terms with `fit_bg_amp_slope` and
    `fit_bg_phase_curvature`; disabled terms stay zero. `edelay_branch_seed`
    is a signed delay prior in µs, not a fixed delay. Without a prior, the
    optional positive `edelay_max_search_radius` limits automatic search in µs.
    """

    model: TwoPoleModel
    fit_bg_amp_slope: bool = False
    fit_bg_phase_curvature: bool = False
    edelay_branch_seed: float | None = None
    edelay_max_search_radius: float | None = None

    @property
    def fitted_reals(self) -> int:
        """Count real fit coordinates, including complex amplitudes and free delay.

        Two centers, shared width, one independent weight and delay contribute
        five. A seed selects a branch, not a fixed delay. Each enabled background
        term adds one. Hanger has a second complex coefficient for the direct path.
        """
        coefficients = 4 if self.model == "hm" else 2
        return 5 + coefficients + self.fit_bg_amp_slope + self.fit_bg_phase_curvature


def _lorentzian(
    xs: NDArray[np.float64], center: float, fwhm: float
) -> NDArray[np.complex128]:
    return np.asarray(1.0 / (1.0 + 2j * (xs - center) / fwhm), dtype=np.complex128)


def _mixture(
    xs: NDArray[np.float64],
    centers: tuple[float, float],
    fwhm: float,
    high_weight: float,
) -> NDArray[np.complex128]:
    low, high = centers
    return (1 - high_weight) * _lorentzian(xs, low, fwhm) + high_weight * _lorentzian(
        xs, high, fwhm
    )


@dataclass(frozen=True)
class TwoPoleFit:
    """A usable total response, with individual poles only when identifiable.

    `model` is hanger (hm) or transmission (t). `centers_mhz` and `weights`
    are both None when unresolved. Otherwise they are in ascending frequency
    order, not labeled by physical state. The two weights are in [0, 1] and
    sum to one. `fwhm_mhz` is the shared positive FWHM (only a fit estimate
    when unresolved). The envelope about `reference_mhz` has `edelay_us` as
    signed delay, using the minimum-absolute representative of proven sampled
    aliases (negative for a tie), not a physical cable-delay measurement.
    `bg_amp_slope` is in 1/MHz, and `bg_phase_curvature` in rad/MHz² (zero when
    the corresponding background term is disabled). `direct_path` is the
    complex hanger baseline at the reference, or None for transmission.
    `resonant_gain` multiplies the complex mixture before the common envelope.
    """

    model: TwoPoleModel
    _centers_mhz: tuple[float, float] = field(repr=False)
    _high_weight: float = field(repr=False)
    resolved: bool
    fwhm_mhz: float
    reference_mhz: float
    edelay_us: float
    bg_amp_slope: float
    bg_phase_curvature: float
    direct_path: complex | None
    resonant_gain: complex

    @property
    def centers_mhz(self) -> tuple[float, float] | None:
        return self._centers_mhz if self.resolved else None

    @property
    def weights(self) -> tuple[float, float] | None:
        return (1 - self._high_weight, self._high_weight) if self.resolved else None

    @property
    def mismatch_rad(self) -> float | None:
        """Return the hanger coupling relative to the direct path, or None."""
        if self.direct_path is None:
            return None
        return float(np.angle(-self.resonant_gain / self.direct_path))

    def predict(self, freqs: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Evaluate the raw complex mixture at the supplied MHz coordinates."""
        resonant_iq = self.resonant_gain * _mixture(
            freqs, self._centers_mhz, self.fwhm_mhz, self._high_weight
        )
        return self._raw_iq(freqs, resonant_iq)

    def predict_pole(
        self, freqs: NDArray[np.float64], pole: Literal[0, 1]
    ) -> NDArray[np.complex128]:
        """Evaluate raw IQ at MHz coordinates with one pole at 100% weight.

        Use index 0 for the lower frequency and 1 for the higher. Raise
        ValueError for other indices or if the fit is unresolved.
        """
        try:
            pole_index = index(pole)
        except TypeError as exc:
            raise ValueError("pole index must be 0 (lower) or 1 (higher)") from exc
        if type(pole) is bool or pole_index not in (0, 1):
            raise ValueError("pole index must be 0 (lower) or 1 (higher)")
        if not self.resolved:
            raise ValueError("cannot predict an individual pole of an unresolved fit")
        return self._raw_iq(
            freqs,
            self.resonant_gain
            * _lorentzian(freqs, self._centers_mhz[pole_index], self.fwhm_mhz),
        )

    def _raw_iq(
        self, freqs: NDArray[np.float64], resonant_iq: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        return self._envelope(freqs) * (resonant_iq + (self.direct_path or 0j))

    def correct_iq(
        self, freqs: NDArray[np.float64], raw_iq: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """Remove the common envelope from raw IQ at the matching MHz samples.

        Pass one-dimensional arrays with the same shape, one raw IQ per
        frequency. Return one corrected IQ per pair in input order. Raise
        ValueError if the shapes do not match this contract.

        Transmission divides out the complex gain. Hanger subtracts the
        direct path, uses its phase as the reference, and divides by the
        magnitude of the coupling, retaining the shared mismatch rotation.
        """
        if freqs.ndim != 1 or raw_iq.shape != freqs.shape:
            raise ValueError(
                "correction requires paired one-dimensional frequency and IQ arrays"
            )
        corrected = raw_iq / self._envelope(freqs)
        direct = self.direct_path
        if direct is None:
            return corrected / self.resonant_gain
        return (
            (direct - corrected)
            * np.conj(direct / abs(direct))
            / abs(self.resonant_gain)
        )

    @property
    def phase_reference(self) -> complex:
        """Return the common circle center in the corrected IQ coordinates."""
        mismatch = self.mismatch_rad
        return 0.5 if mismatch is None else complex(0.5 * np.exp(1j * mismatch))

    def _envelope(self, freqs: NDArray[np.float64]) -> NDArray[np.complex128]:
        return _envelope(
            freqs - self.reference_mhz,
            self.edelay_us,
            self.bg_amp_slope,
            self.bg_phase_curvature,
        )


def _envelope(
    xs: NDArray[np.float64], turns: float, log_slope: float, curvature: float
) -> NDArray[np.complex128]:
    return np.exp(xs * (log_slope - 2j * np.pi * turns + 1j * curvature * xs))


@dataclass(frozen=True)
class _Sweep:
    freqs_mhz: NDArray[np.float64]
    xs: NDArray[np.float64]
    iq: NDArray[np.complex128]
    reference_mhz: float
    span_mhz: float
    iq_scale: float
    grid_tolerance: float

    @classmethod
    def from_iq(
        cls, freqs: NDArray[np.float64], signals: NDArray[np.complex128]
    ) -> _Sweep:
        if freqs.ndim != 1 or signals.shape != freqs.shape:
            raise ValueError(
                "two-pole fitting requires paired one-dimensional frequency and IQ arrays"
            )
        if len(freqs) < 9:
            raise ValueError("two-pole fitting requires at least nine samples")
        if not np.all(np.isfinite(freqs)) or not np.all(np.isfinite(signals)):
            raise ValueError(
                "two-pole fitting requires finite frequency and IQ samples"
            )
        steps = np.diff(freqs)
        if not (np.all(steps > 0) or np.all(steps < 0)):
            raise ValueError("two-pole fitting requires strictly monotonic frequencies")
        span = float(np.ptp(freqs))
        if not np.isfinite(span):
            raise ValueError("two-pole fitting requires a finite frequency span")
        scale = float(np.max(np.abs(signals)))
        if not np.isfinite(scale):
            raise ValueError("two-pole fitting requires finite IQ magnitudes")
        if scale == 0.0 or np.all(signals == signals[0]):
            raise ValueError("no usable two-pole fit: IQ has no variation")
        reference = float(np.min(freqs)) + 0.5 * span
        if steps[0] < 0:
            freqs, signals = freqs[::-1], signals[::-1]
        # Absolute RF coordinates lose a few ULPs when subtracting the origin.
        max_rf = float(np.max(np.abs(freqs)))
        tolerance = (4 * np.finfo(float).eps * max(max_rf, span)) / span
        return cls(
            freqs,
            (freqs - reference) / span,
            signals / scale,
            reference,
            span,
            scale,
            tolerance,
        )

    def uniform(self) -> bool:
        """Recognize a uniform grid, allowing RF rounding but not phase drift."""
        span_ticks = len(self.xs) - 1
        uniform = np.arange(len(self.xs), dtype=np.float64) / span_ticks
        error = max_grid_offset_error(self.xs - self.xs[0], uniform)
        return error <= self.grid_tolerance and error * span_ticks <= 1e-8

    def canonical_delay(self, turns: float) -> tuple[float, complex]:
        """Return equivalent delay and coefficient rotation, in the sweep basis."""
        offsets = self.xs - self.xs[0]
        # Intended uniform RF grids can accumulate rounding before normalization.
        # For gapped samples use their exact float64 lattice, not a gap scan.
        span_ticks = (
            len(self.xs) - 1 if self.uniform() else _lattice_span(self.freqs_mhz)
        )
        rounding = 32 * np.finfo(float).eps * abs(turns)
        if span_ticks > 2 * (abs(turns) + rounding):
            return turns, 1 + 0j
        period = float(span_ticks) / float(offsets[-1])
        lattice = np.rint(offsets * period) / period
        error = max_grid_offset_error(offsets, lattice)
        if error > self.grid_tolerance or error * period > 1e-8:
            return turns, 1 + 0j
        shift = np.floor(turns / period + 0.5) * period
        canonical = turns - shift
        if abs(canonical - 0.5 * period) <= rounding:
            shift += period  # An exact half-period tie uses the negative alias.
            canonical = turns - shift
        # A large shift magnifies RF rounding. Bound that drift before taking
        # the floating-point phase remainder, which can round it away.
        phase_error = np.abs(shift * offsets - np.rint(shift * offsets))
        if error * abs(shift) > 1e-8 or np.max(phase_error) > 1e-8:
            return turns, 1 + 0j
        rotation = complex(np.exp(-2j * np.pi * np.remainder(shift * self.xs[0], 1)))
        return float(canonical), rotation


def _lattice_span(freqs_mhz: NDArray[np.float64]) -> int:
    """Return the exact RF span in coarsest common lattice ticks."""
    # Float64 denominators are powers of two. The common scale therefore
    # has bounded bit size, even for subnormal frequencies.
    ratios = [float(freq).as_integer_ratio() for freq in freqs_mhz]
    scale = max(denominator for _, denominator in ratios)
    first, last = (n * (scale // d) for n, d in (ratios[0], ratios[-1]))
    span = last - first
    tick = span
    for numerator, denominator in ratios[1:-1]:
        tick = gcd(tick, numerator * (scale // denominator) - first)
        if tick == 1:
            break
    return span // tick


class _Coordinate(IntEnum):
    """Positions in the SciPy vector; optional envelope terms follow DELAY."""

    LOW_CENTER = 0
    HIGH_CENTER = 1
    WIDTH = 2
    HIGH_WEIGHT = 3
    DELAY = 4
    LOG_SLOPE = 5


def _profile_rss(
    residual: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    start: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
) -> float:
    candidate = least_squares(
        residual, np.clip(start, lower, upper), bounds=(lower, upper), max_nfev=300
    )
    return 2 * float(candidate.cost) if candidate.success else float("nan")


@dataclass(frozen=True)
class _Solution:
    coordinates: NDArray[np.float64]
    rss: float
    delay: _DelayWindow


@dataclass(frozen=True)
class _Profile:
    sweep: _Sweep
    model: TwoPoleModel
    fit_slope: bool
    fit_curvature: bool

    def background(self, coordinates: NDArray[np.float64]) -> tuple[float, float]:
        """Return the enabled envelope coefficients in the normalized frequency basis."""
        slope = float(coordinates[_Coordinate.LOG_SLOPE]) if self.fit_slope else 0.0
        curvature = float(coordinates[-1]) if self.fit_curvature else 0.0
        return slope, curvature

    def project(
        self, coordinates: NDArray[np.float64]
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Solve the linear IQ coefficients for fixed nonlinear coordinates."""
        low, high, width, weight, turns = map(
            float, coordinates[: _Coordinate.DELAY + 1]
        )
        slope, curvature = self.background(coordinates)
        xs = self.sweep.xs
        envelope = _envelope(xs, turns, slope, curvature)
        poles = _mixture(xs, (low, high), width, weight) * envelope
        design = (
            np.column_stack((envelope, poles)) if self.model == "hm" else poles[:, None]
        )
        coefficients, *_ = np.linalg.lstsq(design, self.sweep.iq, rcond=None)
        return design @ coefficients - self.sweep.iq, np.asarray(
            coefficients, dtype=np.complex128
        )

    def residual(self, coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        error, _ = self.project(coordinates)
        return np.concatenate((error.real, error.imag))

    def starts(self, turns: float) -> list[NDArray[np.float64]]:
        """Seed the two-pole shapes near the magnitude feature and sweep center."""
        magnitude = np.abs(self.sweep.iq)
        peak = np.argmin(magnitude) if self.model == "hm" else np.argmax(magnitude)
        center = float(np.clip(self.sweep.xs[peak], -0.32, 0.32))
        starts = []
        for shift, midpoint, spacing, width in product(
            (-0.4, 0.0, 0.4), (center, 0.0), (0.10, 0.30), (0.2, 0.45)
        ):
            values = [
                midpoint - spacing / 2,
                midpoint + spacing / 2,
                width,
                0.5,
                turns + shift,
            ]
            starts.append(
                np.array(values + [0.0] * (self.fit_slope + self.fit_curvature))
            )
        return starts

    def bounds(
        self, delay: _DelayWindow
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        lower = [
            -0.5,
            -0.5,
            float(np.min(np.abs(np.diff(self.sweep.xs)))),
            0.0,
            delay.lower,
        ]
        upper = [0.5, 0.5, 2.0, 1.0, delay.upper]
        envelopes = [
            limit
            for limit, enabled in ((5.0, self.fit_slope), (12.0, self.fit_curvature))
            if enabled
        ]
        lower.extend(-limit for limit in envelopes)
        upper.extend(envelopes)
        return np.asarray(lower), np.asarray(upper)

    def fit(self, delay: _DelayWindow) -> list[_Solution]:
        """Refine the best IQ starts, with delay free inside its local branch."""
        lower, upper = self.bounds(delay)
        starts = [np.clip(start, lower, upper) for start in self.starts(delay.seed)]
        ranked = sorted(starts, key=lambda start: np.linalg.norm(self.residual(start)))
        converged = []
        for start in ranked[:6]:
            candidate = least_squares(
                self.residual, start, bounds=(lower, upper), max_nfev=300
            )
            if candidate.success and np.isfinite(candidate.cost):
                xs = np.asarray(candidate.x, dtype=np.float64)
                low, high, weight = (
                    _Coordinate.LOW_CENTER,
                    _Coordinate.HIGH_CENTER,
                    _Coordinate.HIGH_WEIGHT,
                )
                if xs[low] > xs[high]:
                    xs[low], xs[high] = xs[high], xs[low]
                    xs[weight] = 1 - xs[weight]
                converged.append(_Solution(xs, 2 * float(candidate.cost), delay))
        return converged

    def null_rss(self, solution: _Solution) -> float:
        """Profile the coincident and one-effective-pole null (the same response)."""
        lower, upper = self.bounds(solution.delay)
        coords = solution.coordinates
        low, high, width, weight, *envelope = coords
        start = np.asarray([(1 - weight) * low + weight * high, width, *envelope])
        free = [
            _Coordinate.LOW_CENTER,
            _Coordinate.WIDTH,
            *range(_Coordinate.DELAY, len(coords)),
        ]

        def residual(values: NDArray[np.float64]) -> NDArray[np.float64]:
            center, width, *envelope = values
            return self.residual(np.asarray([center, center, width, 0.5, *envelope]))

        return _profile_rss(residual, start, lower[free], upper[free])

    def boundary_rss(
        self, solution: _Solution, fixed: _Coordinate, value: float
    ) -> float:
        """Refit nuisance coordinates with one center or the high weight fixed."""
        lower, upper = self.bounds(solution.delay)
        if not lower[fixed] < value < upper[fixed]:
            return float("inf")  # This boundary is outside the fit domain.
        start = solution.coordinates.copy()
        low, high = _Coordinate.LOW_CENTER, _Coordinate.HIGH_CENTER
        if fixed == low:
            lower[high] = value
        elif fixed == high:
            upper[low] = value
        else:
            # Parameterize the second center as a fraction of the available
            # interval above the first. A fixed weight must refer to the high pole.
            start[high] = (start[high] - start[low]) / max(
                0.5 - start[low], np.finfo(float).eps
            )
            lower[high], upper[high] = 0, 1
        free = [i for i in range(len(start)) if i != fixed]

        def residual(values: NDArray[np.float64]) -> NDArray[np.float64]:
            coords = np.insert(values, fixed, value)
            if fixed == _Coordinate.HIGH_WEIGHT:
                coords[high] = coords[low] + (0.5 - coords[low]) * coords[high]
            return self.residual(coords)

        return _profile_rss(residual, start[free], lower[free], upper[free])

    def is_resolved(
        self, best: _Solution, alternatives: list[_Solution], *, fitted_reals: int
    ) -> bool:
        """Check the null, disconnected minima, and local profile boundaries."""
        dof = 2 * len(self.sweep.xs) - fitted_reals
        sigma2 = max(best.rss / dof, (64 * np.finfo(float).eps) ** 2)
        cutoff = best.rss + float(chi2.ppf(0.99, df=3)) * sigma2
        low, high, _, weight = map(float, best.coordinates[: _Coordinate.DELAY])
        if not low < high or not 0 < weight < 1:
            return False
        # To label two centers, each must stay in its own neighborhood. The
        # weight must be useful beyond just excluding zero and one.
        limits = (
            (_Coordinate.LOW_CENTER, low, (high - low) / 4),
            (_Coordinate.HIGH_CENTER, high, (high - low) / 4),
            (_Coordinate.HIGH_WEIGHT, weight, 0.15),
        )
        competitive: dict[_DelayWindow, _Solution] = {}
        for candidate in alternatives:
            if candidate.rss > cutoff:
                continue
            if any(
                abs(candidate.coordinates[i] - center) >= radius
                for i, center, radius in limits
            ):
                return False
            competitive.setdefault(candidate.delay, candidate)
        for candidate in competitive.values():
            if not self.null_rss(candidate) > cutoff:
                return False
            for i, center, radius in limits:
                for boundary in (center - radius, center + radius):
                    if not self.boundary_rss(candidate, i, boundary) > cutoff:
                        return False
        return True

    def is_direct_path_only(self, fit: TwoPoleFit) -> bool:
        """Check whether the enabled hanger envelope alone explains IQ to roundoff."""
        if self.model != "hm" or np.any(self.sweep.iq == 0):
            return False  # Transmission has no direct path; an envelope has no zero.
        xs, iq = self.sweep.xs, self.sweep.iq
        # De-rotate by the fitted branch so unwrap need only recover the small
        # remaining phase. Fit the null independently of optimizer stop tolerances.
        phase = xs * (-2 * np.pi * fit.edelay_us * self.sweep.span_mhz)
        if self.fit_curvature:
            offsets_mhz = xs * self.sweep.span_mhz
            phase += fit.bg_phase_curvature * offsets_mhz**2
        phase_residual = np.unwrap(np.angle(iq * np.exp(-1j * phase)))
        constant = np.ones_like(xs)
        phase_terms = np.column_stack(
            (constant, xs, xs**2) if self.fit_curvature else (constant, xs)
        )
        amp_terms = phase_terms[:, :2] if self.fit_slope else phase_terms[:, :1]
        amp, *_ = np.linalg.lstsq(amp_terms, np.log(np.abs(iq)), rcond=None)
        angle, *_ = np.linalg.lstsq(phase_terms, phase_residual, rcond=None)
        null_iq = np.exp(amp_terms @ amp + 1j * (phase + phase_terms @ angle))
        return bool(np.max(np.abs(null_iq - iq)) <= _IQ_ROUNDOFF)

    def restore(self, coordinates: NDArray[np.float64]) -> TwoPoleFit:
        """Convert a nonlinear solution and its projected gains back to MHz and IQ."""
        low, high, width, weight, turns = map(
            float, coordinates[: _Coordinate.DELAY + 1]
        )
        _, coefficients = self.project(coordinates)
        direct = complex(coefficients[0]) if self.model == "hm" else None
        gain = complex(coefficients[-1])
        if abs(gain) <= _IQ_ROUNDOFF or (
            direct is not None and abs(direct) <= _IQ_ROUNDOFF
        ):
            raise ValueError(
                "no usable two-pole fit: the complex response scale vanishes"
            )
        ref, span, scale = (
            self.sweep.reference_mhz,
            self.sweep.span_mhz,
            self.sweep.iq_scale,
        )
        slope, curvature = self.background(coordinates)
        turns, rotation = self.sweep.canonical_delay(turns)
        fit = TwoPoleFit(
            model=self.model,
            _centers_mhz=(ref + span * low, ref + span * high),
            _high_weight=weight,
            resolved=False,
            fwhm_mhz=span * width,
            reference_mhz=ref,
            edelay_us=turns / span,
            bg_amp_slope=slope / span,
            bg_phase_curvature=curvature / span / span,
            direct_path=None if direct is None else scale * direct * rotation,
            resonant_gain=scale * gain * rotation,
        )
        if not all(
            np.isfinite(value)
            for value in (
                fit.fwhm_mhz,
                fit.edelay_us,
                fit.bg_amp_slope,
                fit.bg_phase_curvature,
                fit.resonant_gain,
                fit.direct_path or 0j,
            )
        ):
            raise ValueError(
                "no usable two-pole fit: fitted parameters exceed numerical range"
            )
        return fit


@dataclass(frozen=True)
class _DelayWindow:
    seed: float
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not (
            isfinite(self.lower) and self.lower < self.upper and isfinite(self.upper)
        ):
            raise ValueError(
                "the electrical-delay branch has no representable search interval"
            )


def _delay_windows(sweep: _Sweep, options: TwoPoleOptions) -> list[_DelayWindow]:
    """Set the branch's start and free-delay bounds in turns per sweep span."""
    local_radius = 1.25
    if options.edelay_branch_seed is not None:
        seed = options.edelay_branch_seed * sweep.span_mhz
        return [_DelayWindow(seed, seed - local_radius, seed + local_radius)]

    rough = get_rough_edelay(sweep.xs, sweep.iq)
    radius = float(2 * (len(sweep.xs) - 1))
    if options.edelay_max_search_radius is not None:
        radius = min(radius, options.edelay_max_search_radius * sweep.span_mhz)
    coherence = AdjacentPhase(sweep.xs, sweep.iq[None, :])
    seed = find_branch(coherence, rough, radius)
    low, high = rough - radius, rough + radius

    def window(turns: float) -> _DelayWindow:
        return _DelayWindow(
            turns, max(turns - local_radius, low), min(turns + local_radius, high)
        )

    windows = [window(seed)]
    if sweep.uniform():
        return windows  # Every exact alias yields the same sampled pole problem.
    for other in _competing_delay_seeds(coherence, low, high):
        if all(abs(other - branch.seed) >= local_radius for branch in windows):
            windows.append(window(other))
    return windows


def _competing_delay_seeds(
    coherence: AdjacentPhase, low: float, high: float
) -> list[float]:
    """Nominate other nonuniform-grid branches from adjacent phase coherence.

    Coherence only scouts branches. Compare them by re-optimizing the same
    complex objective, not by treating a phase-score tie as ambiguous poles.
    """
    turns = np.linspace(low, high, int(np.ceil(8 * (high - low))) + 1)
    scores = coherence.score(turns, chunk_size=256)
    # Include the endpoints. For ties keep the last point of a leveling
    # shoulder as well as a flat peak; find_peaks omits flat shoulders.
    padded = np.r_[-np.inf, scores, -np.inf]
    if np.any(scores[1:] == scores[:-1]):
        peaks = np.flatnonzero((scores >= padded[:-2]) & (scores > padded[2:]))
    else:
        peaks, _ = find_peaks(padded)
        peaks -= 1
    ranked = sorted(peaks, key=lambda index: (-scores[index], turns[index]))
    return [float(turns[index]) for index in ranked[:8]]


def _validate_options(options: TwoPoleOptions) -> None:
    if options.model not in ("hm", "t"):
        raise ValueError("two-pole model must be 'hm' (hanger) or 't' (transmission)")
    if not all(
        type(flag) is bool
        for flag in (options.fit_bg_amp_slope, options.fit_bg_phase_curvature)
    ):
        raise ValueError("two-pole background switches must be boolean")
    seed, radius = options.edelay_branch_seed, options.edelay_max_search_radius
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, Real) or not isfinite(seed)
    ):
        raise ValueError("electrical-delay seed must be a finite real number")
    if radius is not None and (
        isinstance(radius, bool)
        or not isinstance(radius, Real)
        or not isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("electrical-delay search radius must be positive and finite")
    if seed is not None and radius is not None:
        raise ValueError(
            "electrical-delay seed and search radius are mutually exclusive"
        )


def fit_two_pole(
    freqs: NDArray[np.float64],
    signals: NDArray[np.complex128],
    options: TwoPoleOptions,
) -> TwoPoleFit:
    """Fit the selected response model by minimizing unweighted complex IQ error.

    Pass equal 1-D arrays of finite raw complex IQ and strictly monotonic MHz
    coordinates (at least nine points, in either order). All supplied samples
    are used; neither input is modified. `options` selects an explicit response
    and background controls, not the pole count. A seed limits refinement to
    its local branch but leaves delay free. Automatic search uses the sampled
    phase to seed the branch; an optional radius caps the displacement from
    the rough sampled delay. Proven grid aliases are reduced after fitting, so
    canonicalization does not change the allowed search or sampled predictions.

    Return a raw IQ predictor even if the data do not support separate poles.
    Compare the single-effective-pole null and alternate centers/weights after
    profiling the shared nuisance parameters, using noise estimated from the
    total IQ residual. Raise ValueError for invalid options, unusable samples,
    an unavailable delay search, or no usable complex fit.
    """
    _validate_options(options)
    sweep = _Sweep.from_iq(freqs, signals)
    profile = _Profile(
        sweep, options.model, options.fit_bg_amp_slope, options.fit_bg_phase_curvature
    )
    candidates = sorted(
        (
            fit
            for window in _delay_windows(sweep, options)
            for fit in profile.fit(window)
        ),
        key=lambda candidate: candidate.rss,
    )
    for candidate in candidates:
        try:
            total = profile.restore(candidate.coordinates)
        except ValueError:
            continue
        if np.all(np.isfinite(total.predict(freqs))):
            if profile.is_direct_path_only(total):
                raise ValueError(
                    "no usable two-pole fit: the direct path explains IQ to roundoff"
                )
            if profile.is_resolved(
                candidate, candidates, fitted_reals=options.fitted_reals
            ):
                return replace(total, resolved=True)
            return total
    raise ValueError("no usable two-pole fit: no finite complex resonance solution")
