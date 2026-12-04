"""Fit two shared-width resonances to a single complex IQ sweep (ADR-0085)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isfinite
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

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
    """Two-pole point estimates, not a claim that the poles are identifiable.

    `model` is hanger (hm) or transmission (t). `centers_mhz` and `weights`
    are in ascending frequency order, not labeled by physical state. The two
    weights are in [0, 1] and sum to one. `fwhm_mhz` is the shared positive
    FWHM. The envelope about `reference_mhz` has `edelay_us` as signed delay,
    `bg_amp_slope` in 1/MHz, and `bg_phase_curvature` in rad/MHz² (zero when
    the corresponding background term is disabled). `direct_path` is the
    complex hanger baseline at the reference, or None for transmission.
    `resonant_gain` multiplies the complex mixture before the common envelope.
    """

    model: TwoPoleModel
    centers_mhz: tuple[float, float]
    weights: tuple[float, float]
    fwhm_mhz: float
    reference_mhz: float
    edelay_us: float
    bg_amp_slope: float
    bg_phase_curvature: float
    direct_path: complex | None
    resonant_gain: complex

    @property
    def mismatch_rad(self) -> float | None:
        """Return the hanger coupling relative to the direct path, or None."""
        if self.direct_path is None:
            return None
        return float(np.angle(-self.resonant_gain / self.direct_path))

    def predict(self, freqs: NDArray[np.float64]) -> NDArray[np.complex128]:
        """Evaluate the raw complex mixture at the supplied MHz coordinates."""
        resonant_iq = self.resonant_gain * _mixture(
            freqs, self.centers_mhz, self.fwhm_mhz, self.weights[1]
        )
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
        return cls((freqs - reference) / span, signals / scale, reference, span, scale)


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

    def fit(self, delay: _DelayWindow) -> TwoPoleFit:
        """Refine the best IQ starts, with delay free inside its local branch."""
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
        starts = [np.clip(start, lower, upper) for start in self.starts(delay.seed)]
        ranked = sorted(starts, key=lambda start: np.linalg.norm(self.residual(start)))
        converged = []
        for start in ranked[:6]:
            candidate = least_squares(
                self.residual, start, bounds=(lower, upper), max_nfev=300
            )
            if candidate.success and np.isfinite(candidate.cost):
                converged.append(candidate)
        if not converged:
            raise ValueError(
                "no usable two-pole fit: complex least squares did not converge"
            )
        return self.restore(min(converged, key=lambda candidate: candidate.cost).x)

    def restore(self, coordinates: NDArray[np.float64]) -> TwoPoleFit:
        """Convert a nonlinear solution and its projected gains back to MHz and IQ."""
        first, second, width, weight, turns = map(float, coordinates[:5])
        if first > second:
            first, second, weight = second, first, 1 - weight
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
        fit = TwoPoleFit(
            model=self.model,
            centers_mhz=(ref + span * first, ref + span * second),
            weights=(1 - weight, weight),
            fwhm_mhz=span * width,
            reference_mhz=ref,
            edelay_us=turns / span,
            bg_amp_slope=slope / span,
            bg_phase_curvature=curvature / span / span,
            direct_path=None if direct is None else scale * direct,
            resonant_gain=scale * gain,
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


def _delay_window(sweep: _Sweep, options: TwoPoleOptions) -> _DelayWindow:
    """Set the branch's start and free-delay bounds in turns per sweep span."""
    local_radius = 1.25
    if options.edelay_branch_seed is not None:
        seed = options.edelay_branch_seed * sweep.span_mhz
        return _DelayWindow(seed, seed - local_radius, seed + local_radius)

    rough = get_rough_edelay(sweep.xs, sweep.iq)
    radius = float(2 * (len(sweep.xs) - 1))
    if options.edelay_max_search_radius is not None:
        radius = min(radius, options.edelay_max_search_radius * sweep.span_mhz)
    seed = find_edelay_branch(sweep.xs, sweep.iq, search_radius=radius)
    return _DelayWindow(
        seed,
        max(seed - local_radius, rough - radius),
        min(seed + local_radius, rough + radius),
    )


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
    the rough sampled delay. Uniform-grid aliases are indistinguishable at the measured samples.

    Return point estimates and a raw IQ predictor, without testing whether
    the individual poles are resolved. Raise ValueError for invalid options,
    unusable samples, an unavailable delay search, or no usable complex fit.
    """
    _validate_options(options)
    sweep = _Sweep.from_iq(freqs, signals)
    profile = _Profile(
        sweep, options.model, options.fit_bg_amp_slope, options.fit_bg_phase_curvature
    )
    return profile.fit(_delay_window(sweep, options))
