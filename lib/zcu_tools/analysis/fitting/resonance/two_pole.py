"""Fit two shared-width resonances to a single complex IQ sweep (ADR-0085)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product
from math import isfinite
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.stats import chi2

from .base import find_edelay_branch, get_rough_edelay

TwoPoleModel = Literal["hm", "t"]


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
        """Evaluate with the low (0) or high (1) pole at 100% weight, without refitting."""
        if not self.resolved:
            raise ValueError("cannot predict an individual pole of an unresolved fit")
        return self._raw_iq(
            freqs,
            self.resonant_gain
            * _lorentzian(freqs, self._centers_mhz[pole], self.fwhm_mhz),
        )

    def _raw_iq(
        self, freqs: NDArray[np.float64], resonant_iq: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        return self._envelope(freqs) * (resonant_iq + (self.direct_path or 0j))

    def correct_iq(
        self, freqs: NDArray[np.float64], raw_iq: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """Remove the common envelope from raw IQ at the matching MHz samples.

        Transmission divides out the complex gain. Hanger subtracts the
        direct path, uses its phase as the reference, and divides by the
        magnitude of the coupling, retaining the shared mismatch rotation.
        """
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
            (freqs - reference) / span,
            signals / scale,
            reference,
            span,
            scale,
            tolerance,
        )

    def on_grid(self, ticks: NDArray[np.float64], period: float) -> bool:
        """Validate one proposed alias lattice on all samples, not just its gaps."""
        error = np.abs((self.xs - self.xs[0]) - ticks / period)
        return bool(
            np.all(error <= self.grid_tolerance) and np.max(error) * period <= 1e-8
        )

    def uniform(self) -> bool:
        return self.on_grid(np.arange(len(self.xs), dtype=np.float64), len(self.xs) - 1)

    def canonical_delay(self, turns: float) -> tuple[float, complex]:
        """Return equivalent delay and coefficient rotation, in the sweep basis."""
        offsets = self.xs - self.xs[0]
        shortest = float(np.min(np.diff(self.xs)))
        # A useful alias period cannot exceed 2|turns|. Its phase across the
        # shortest gap must be an integer. Only accept a verified lattice.
        trials = int(min((shortest + self.grid_tolerance) * 2 * abs(turns) + 1, 4096))
        for multiplier in range(1, trials + 1):
            ticks = np.rint(offsets * (multiplier / shortest))
            period = float(ticks[-1] / offsets[-1])
            if not self.on_grid(ticks, period):
                continue
            half = 0.5 * period
            shift = np.floor(turns / period + 0.5) * period
            canonical = turns - shift
            rounding = 32 * np.finfo(float).eps * max(abs(turns), period)
            if abs(canonical - half) <= rounding:
                shift += period  # An exact half-period tie uses the negative alias.
                canonical = turns - shift
            phase_error = np.abs(shift * offsets - np.rint(shift * offsets))
            if np.max(phase_error) > 1e-8:
                return turns, 1 + 0j
            rotation = complex(
                np.exp(-2j * np.pi * np.remainder(shift * self.xs[0], 1))
            )
            return float(canonical), rotation
        return turns, 1 + 0j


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
        slope = float(coordinates[5]) if self.fit_slope else 0.0
        curvature = float(coordinates[-1]) if self.fit_curvature else 0.0
        return slope, curvature

    def project(
        self, coordinates: NDArray[np.float64]
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Solve the linear IQ coefficients for fixed nonlinear coordinates."""
        low, high, width, weight, turns = map(float, coordinates[:5])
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
                if xs[0] > xs[1]:
                    xs[0], xs[1], xs[3] = xs[1], xs[0], 1 - xs[3]
                converged.append(_Solution(xs, 2 * float(candidate.cost), delay))
        return converged

    def null_rss(self, solution: _Solution) -> float:
        """Profile the coincident and one-effective-pole null (the same response)."""
        lower, upper = self.bounds(solution.delay)
        coords = solution.coordinates
        start = np.r_[
            (1 - coords[3]) * coords[0] + coords[3] * coords[1], coords[2], coords[4:]
        ]
        free = [0, 2, *range(4, len(coords))]

        def residual(values: NDArray[np.float64]) -> NDArray[np.float64]:
            return self.residual(
                np.r_[values[0], values[0], values[1], 0.5, values[2:]]
            )

        candidate = least_squares(
            residual,
            np.clip(start, lower[free], upper[free]),
            bounds=(lower[free], upper[free]),
            max_nfev=300,
        )
        return 2 * float(candidate.cost) if candidate.success else float("nan")

    def boundary_rss(self, solution: _Solution, index: int, value: float) -> float:
        """Refit all nuisance coordinates at one boundary of the pole region."""
        lower, upper = self.bounds(solution.delay)
        if not lower[index] < value < upper[index]:
            return float("inf")  # This boundary is outside the fit domain.
        start = solution.coordinates.copy()
        if index == 0:
            lower[1] = value
        elif index == 1:
            upper[0] = value
        else:
            # Parameterize the second center as a fraction of the available
            # interval above the first. A fixed weight must refer to the high pole.
            start[1] = (start[1] - start[0]) / max(0.5 - start[0], np.finfo(float).eps)
            lower[1], upper[1] = 0, 1
        free = [i for i in range(len(start)) if i != index]

        def residual(values: NDArray[np.float64]) -> NDArray[np.float64]:
            coords = np.insert(values, index, value)
            if index == 3:
                coords[1] = coords[0] + (0.5 - coords[0]) * coords[1]
            return self.residual(coords)

        candidate = least_squares(
            residual,
            np.clip(start[free], lower[free], upper[free]),
            bounds=(lower[free], upper[free]),
            max_nfev=300,
        )
        return 2 * float(candidate.cost) if candidate.success else float("nan")

    def is_resolved(self, best: _Solution, alternatives: list[_Solution]) -> bool:
        """Check the null, disconnected minima, and local profile boundaries."""
        # IQ has two scalar observations per sample. Count the complex projected
        # coefficients as well as the nonlinear coordinates in the variance estimate.
        fitted_reals = len(best.coordinates) + (4 if self.model == "hm" else 2)
        dof = 2 * len(self.sweep.xs) - fitted_reals
        sigma2 = max(best.rss / dof, (64 * np.finfo(float).eps) ** 2)
        cutoff = best.rss + float(chi2.ppf(0.99, df=3)) * sigma2
        low, high, _, weight = map(float, best.coordinates[:4])
        if not low < high or not 0 < weight < 1:
            return False
        # To label two centers, each must stay in its own neighborhood. The
        # weight must be useful beyond just excluding zero and one.
        limits = (
            (0, low, (high - low) / 4),
            (1, high, (high - low) / 4),
            (3, weight, 0.15),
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

    def restore(self, coordinates: NDArray[np.float64]) -> TwoPoleFit:
        """Convert a nonlinear solution and its projected gains back to MHz and IQ."""
        first, second, width, weight, turns = map(float, coordinates[:5])
        _, coefficients = self.project(coordinates)
        direct = complex(coefficients[0]) if self.model == "hm" else None
        gain = complex(coefficients[-1])
        floor = 64.0 * np.finfo(np.float64).eps
        if abs(gain) <= floor or (direct is not None and abs(direct) <= floor):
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
            _centers_mhz=(ref + span * first, ref + span * second),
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
    seed = find_edelay_branch(sweep.xs, sweep.iq, search_radius=radius)
    low, high = rough - radius, rough + radius

    def window(turns: float) -> _DelayWindow:
        return _DelayWindow(
            turns, max(turns - local_radius, low), min(turns + local_radius, high)
        )

    windows = [window(seed)]
    if sweep.uniform():
        return windows  # Every exact alias yields the same sampled pole problem.
    for other in _competing_delay_seeds(sweep, low, high):
        if all(abs(other - branch.seed) >= local_radius for branch in windows):
            windows.append(window(other))
    return windows


def _competing_delay_seeds(sweep: _Sweep, low: float, high: float) -> list[float]:
    """Nominate other nonuniform-grid branches from adjacent phase coherence.

    Coherence only scouts branches. Compare them by re-optimizing the same
    complex objective, not by treating a phase-score tie as ambiguous poles.
    """
    magnitude = np.abs(sweep.iq)
    units = np.divide(
        sweep.iq, magnitude, out=np.zeros_like(sweep.iq), where=magnitude > 1e-12
    )
    cross = units[1:] * units[:-1].conj()
    turns = np.linspace(low, high, int(np.ceil(8 * (high - low))) + 1)
    steps = np.diff(sweep.xs)
    scores = np.empty_like(turns)
    for start in range(0, len(turns), 256):
        grid = turns[start : start + 256, None]
        scores[start : start + len(grid)] = np.real(
            np.exp(2j * np.pi * grid * steps) @ cross
        )
    peaks = np.flatnonzero(
        (scores >= np.r_[float("-inf"), scores[:-1]])
        & (scores > np.r_[scores[1:], float("-inf")])
    )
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
            if profile.is_resolved(candidate, candidates):
                return replace(total, resolved=True)
            return total
    raise ValueError("no usable two-pole fit: no finite complex resonance solution")
