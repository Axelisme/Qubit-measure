"""Numerical FAST-DRAG pulse design and caller-owned plots (ADR-0072)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import fsum
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial import chebyshev, legendre
from numpy.typing import ArrayLike, NDArray
from scipy import optimize

from zcu_tools.core.waveform_format import MAX_ARB_WAVEFORM_SAMPLES, validate_samples
from zcu_tools.core.waveform_format import WaveformSamples as AssetWaveformSamples

from .failure import AnalysisFailed

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_FloatArray = NDArray[np.float64]
_MAX_HARMONICS = 7
_ASSET_SAMPLES_PER_US = 10_000
_PARAMETER_BOUND_TOLERANCE = 1e-8
_ONE_PHOTON_POWER_RATIO = 10 ** (-0.2 / 10)
_WINDOW_NODES, _WINDOW_WEIGHTS = legendre.leggauss(32)


@dataclass(frozen=True)
class AvoidLine:
    """One spectral window to suppress.

    freq_mhz: Finite RF center in MHz; a signed offset if the carrier is zero.
    half_width_mhz: Finite nonnegative RF half-width in MHz; zero is a point.
    weight: Finite nonnegative relative priority; zero removes its score term
        but does not disable a one-photon constraint.
    photons: 1 for the envelope or 2 for its square.

    Raise ValueError for values outside these ranges.
    """

    freq_mhz: float
    half_width_mhz: float
    weight: float
    photons: int

    def __post_init__(self) -> None:
        if not np.isfinite(self.freq_mhz):
            raise ValueError("freq_mhz must be finite")
        if not np.isfinite(self.half_width_mhz) or self.half_width_mhz < 0:
            raise ValueError("half_width_mhz must be finite and nonnegative")
        if not np.isfinite(self.weight) or self.weight < 0:
            raise ValueError("weight must be finite and nonnegative")
        _validate_photons(self.photons)


@dataclass(frozen=True)
class DesignRequest:
    """Inputs shared by optimization, spectroscopy and plotting.

    duration_ns: Positive finite pulse length in ns.
    carrier_mhz: Finite RF carrier in MHz; use zero to work in signed offsets.
    n_harmonics: Integer from 1 to 7, including the fundamental.
    avoid: Windows in display order, possibly empty.

    Raise ValueError for a duration, carrier or harmonic count outside
    these ranges.
    """

    duration_ns: float
    carrier_mhz: float
    n_harmonics: int
    avoid: tuple[AvoidLine, ...]

    def __post_init__(self) -> None:
        _validate_duration(self.duration_ns)
        if not np.isfinite(self.carrier_mhz):
            raise ValueError("carrier_mhz must be finite")
        if (
            type(self.n_harmonics) is not int
            or not 1 <= self.n_harmonics <= _MAX_HARMONICS
        ):
            raise ValueError("n_harmonics must be an integer from one to seven")


@dataclass(frozen=True)
class FastDragShape:
    """Fourier coefficients for the I quadrature and derivative scaling for Q.

    i_weights: One to seven finite, unitless coefficients in harmonic order
        starting with the fundamental. Manual weights need not sum to one.
    beta_ns: Finite derivative coefficient in ns, with sign setting the Q polarity.

    Raise ValueError for nonfinite values or a coefficient count outside 1–7.
    """

    i_weights: tuple[float, ...]
    beta_ns: float

    def __post_init__(self) -> None:
        if not 1 <= len(self.i_weights) <= _MAX_HARMONICS:
            raise ValueError("i_weights must contain one to seven coefficients")
        if not np.all(np.isfinite(self.i_weights)):
            raise ValueError("i_weights must be finite")
        if not np.isfinite(self.beta_ns):
            raise ValueError("beta_ns must be finite")


@dataclass(frozen=True)
class DesignResult:
    """Accepted output of the FAST-DRAG solver.

    shape: The requested number of I coefficients with unit sum and beta_ns
        bounded by ±duration_ns.
    score: Nonnegative weighted power relative to cosine carrier power at
        each order, using the request's original weights; not a leakage rate.
    warning: Message advising the caller to check for unlisted strong
        one-photon lines, or None. Present when |beta_ns| / duration_ns
        reaches one (within 1e-8), or when there are at least two harmonics
        and the highest harmonic has a maximum absolute I weight, including
        ties. This diagnostic does not change the optimized shape or score.
    """

    shape: FastDragShape
    score: float
    warning: str | None


@dataclass(frozen=True)
class DesignEvaluation:
    """Score and window powers for a supplied shape.

    score: Nonnegative weighted power relative to cosine carrier power at
        each order, after normalizing I area. None if the I-weight sum is
        nonpositive. This is not a leakage probability.
    window_dbc: Mean window powers in request.avoid order, in dBc relative to
        the shape's carrier at the corresponding photon order. NaN for a
        zero carrier reference and -inf for zero power with a nonzero reference.
    """

    score: float | None
    window_dbc: tuple[float, ...]


@dataclass(frozen=True)
class WaveformSamples:
    """Peak-normalized samples, in the same shape as the input times.

    i: Real quadrature samples in [-1, 1].
    q: Imaginary quadrature samples in [-1, 1].
    magnitude: Magnitude of I+iQ, in [0, 1].
    """

    i: _FloatArray
    q: _FloatArray
    magnitude: _FloatArray


def design(request: DesignRequest) -> DesignResult:
    """Design a unit-I-area FAST-DRAG pulse for the supplied request.

    Search the higher I weights and beta/duration_ns in [-1, 1], starting
    at zero (cosine). The fundamental makes the I weights sum to one.
    Limit each one-photon window power to 10**(-0.2/10) times the power
    of an equal-I-area cosine (beta=0). For N=1, I stays cosine and only
    beta varies. Return the optimized shape, weighted score and any warning
    that the solution may shift energy outside the avoid list (see DesignResult).

    Recheck feasibility for SLSQP success and status 8; status 8 also
    requires first-order KKT stationarity and complementarity for the
    weight-rescaled objective. Raise AnalysisFailed with the solver's
    status and the reason when a candidate cannot be accepted.
    """
    windows = _windows(request)
    score_weights = np.array(
        [line.weight / _cosine_carrier_power(line.photons) for line in request.avoid]
    )
    # Keep the stopping tolerances independent of the user's weight units.
    largest_weight = max((line.weight for line in request.avoid), default=0.0)
    weights = score_weights / (largest_weight or 1.0)

    n = request.n_harmonics
    start = np.zeros(n)

    @lru_cache(maxsize=1)
    def window_powers(parameters: tuple[float, ...]) -> _WindowPowers:
        return _power_and_jacobian(np.asarray(parameters), windows)

    one_photon = np.array([window.line.photons == 1 for window in windows], dtype=bool)
    cosine_powers = window_powers(tuple(start)).values[one_photon]
    ceiling = _ONE_PHOTON_POWER_RATIO * cosine_powers
    # At an exact cosine null the limit is zero; use cosine's carrier power
    # as the residual scale rather than divide by the zero window power.
    scale = np.where(cosine_powers > 0, cosine_powers, 1.0)

    def objective(parameters: _FloatArray) -> tuple[float, _FloatArray]:
        powers = window_powers(tuple(parameters))
        return float(weights @ powers.values), weights @ powers.jacobian

    def constraint_values(parameters: _FloatArray) -> _FloatArray:
        return (ceiling - window_powers(tuple(parameters)).values[one_photon]) / scale

    def constraint_jacobian(parameters: _FloatArray) -> _FloatArray:
        return -window_powers(tuple(parameters)).jacobian[one_photon] / scale[:, None]

    constraints = (
        ({"type": "ineq", "fun": constraint_values, "jac": constraint_jacobian},)
        if np.any(one_photon)
        else ()
    )
    result = optimize.minimize(
        objective,
        start,
        jac=True,
        method="SLSQP",
        bounds=[(-1.0, 1.0)] * n,
        constraints=constraints,
        options={"ftol": 1e-11, "maxiter": 115 if n <= 3 else 160},
    )
    window_powers.cache_clear()
    parameters = _accepted_parameters(
        result, objective, constraint_values, constraint_jacobian
    )
    shape = FastDragShape(
        tuple(float(c) for c in _area_weights(parameters)),
        float(parameters[-1]) * request.duration_ns,
    )
    score = score_weights @ window_powers(tuple(parameters)).values
    warning = _design_warning(shape.i_weights, float(parameters[-1]))
    return DesignResult(shape, float(score), warning)


def _design_warning(i_weights: tuple[float, ...], beta_fraction: float) -> str | None:
    beta_at_bound = abs(beta_fraction) >= 1 - _PARAMETER_BOUND_TOLERANCE
    highest_harmonic_dominates = len(i_weights) > 1 and abs(i_weights[-1]) == max(
        map(abs, i_weights)
    )
    if beta_at_bound or highest_harmonic_dominates:
        return "能量可能移到清單外，請列齊強一光子線"
    return None


def _accepted_parameters(
    result: optimize.OptimizeResult,
    objective: Callable[[_FloatArray], tuple[float, _FloatArray]],
    constraint_values: Callable[[_FloatArray], _FloatArray],
    constraint_jacobian: Callable[[_FloatArray], _FloatArray],
) -> _FloatArray:
    failure = (
        f"Design did not complete (SLSQP status {result.status}: {result.message})"
    )
    if not (result.status == 8 or (result.status == 0 and result.success)):
        raise AnalysisFailed(failure)

    parameters = np.asarray(result.x, dtype=np.float64)
    if not np.all(np.isfinite(parameters)):
        raise AnalysisFailed(f"{failure}: nonfinite parameters")

    box_slack = np.r_[1 + parameters, 1 - parameters]
    if np.min(box_slack) < -_PARAMETER_BOUND_TOLERANCE:
        raise AnalysisFailed(f"{failure}: parameter bounds violated")

    spectral_slack = constraint_values(parameters)
    min_slack = np.min(spectral_slack, initial=0.0)
    if not np.isfinite(min_slack) or min_slack < -1e-8:
        raise AnalysisFailed(
            f"{failure}: one-photon constraint violated (minimum slack {min_slack:.3g})"
        )

    if result.status == 8:
        _, objective_gradient = objective(parameters)
        eye = np.eye(parameters.size)
        _certify_kkt(
            objective_gradient,
            np.r_[spectral_slack, box_slack],
            np.vstack((constraint_jacobian(parameters), eye, -eye)),
            failure,
        )
    return parameters


def _certify_kkt(
    gradient: _FloatArray, slack: _FloatArray, jacobian: _FloatArray, failure: str
) -> None:
    active = slack <= 1e-6
    active_jac = jacobian[active]
    if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(active_jac)):
        raise AnalysisFailed(f"{failure}: nonfinite KKT derivatives")
    scale = max(1.0, float(np.linalg.norm(gradient, ord=np.inf)))
    residual = gradient
    complementarity = 0.0
    if np.any(active):
        try:
            multipliers, _ = optimize.nnls(
                active_jac.T, gradient, maxiter=50 * len(active_jac)
            )
        except RuntimeError as exc:
            raise AnalysisFailed(
                f"{failure}: could not estimate KKT multipliers"
            ) from exc
        residual = gradient - active_jac.T @ multipliers
        complementarity = (
            float(np.linalg.norm(multipliers * slack[active], ord=np.inf)) / scale
        )

    stationarity = float(np.linalg.norm(residual, ord=np.inf)) / scale
    if not stationarity <= 1e-6 or not complementarity <= 1e-6:
        raise AnalysisFailed(
            f"{failure}: KKT stationarity residual {stationarity:.3g}, "
            f"complementarity residual {complementarity:.3g} (limit 1e-6)"
        )


def _area_weights(parameters: _FloatArray) -> _FloatArray:
    higher = parameters[:-1]
    return np.r_[1 - np.sum(higher), higher]


@dataclass(frozen=True)
class _WindowPowers:
    values: _FloatArray
    jacobian: _FloatArray  # One row per RF window, one column per parameter.


def _power_and_jacobian(
    parameters: _FloatArray, windows: tuple[_Window, ...]
) -> _WindowPowers:
    weights = _area_weights(parameters)
    beta = float(parameters[-1])
    envelope = _coefficients(weights, beta)
    # A higher harmonic takes the same weight away from the fundamental.
    basis = np.eye(weights.size)
    dcoeffs_dweights = _coefficients(basis[1:] - basis[0], beta)
    dcoeffs_dbeta = _coefficients(weights, 1) - _coefficients(weights, 0)
    jac = np.vstack((dcoeffs_dweights, dcoeffs_dbeta))

    coeffs_by_order = {1: envelope}
    jac_by_order = {1: jac}
    if any(window.line.photons == 2 for window in windows):
        coeffs_by_order[2] = np.convolve(envelope, envelope)
        jac_by_order[2] = np.array(
            [2 * np.convolve(envelope, row) for row in jac], dtype=np.float64
        )

    values = np.empty(len(windows))
    jacobian = np.empty((len(windows), parameters.size))
    for i, window in enumerate(windows):
        order = window.line.photons
        amplitudes = window.kernel @ coeffs_by_order[order]
        values[i] = amplitudes @ amplitudes
        jacobian[i] = 2 * (amplitudes @ window.kernel) @ jac_by_order[order].T
    return _WindowPowers(values, jacobian)


def sample_waveform(
    duration_ns: float, shape: FastDragShape, time_ns: ArrayLike
) -> WaveformSamples:
    """Evaluate I, Q and |I+iQ| at finite times in [0, duration_ns] (ns).

    Use the harmonic weights and beta from shape, dividing by the peak of
    |I+iQ| over the full pulse, independently of the sample grid. An all-zero
    shape remains zero. Raise ValueError for a nonpositive or nonfinite
    duration, an invalid shape, or times outside the pulse.
    """
    _validate_duration(duration_ns)
    times = np.asarray(time_ns, dtype=np.float64)
    if not np.all(np.isfinite(times) & (times >= 0) & (times <= duration_ns)):
        raise ValueError("time_ns must be finite and inside [0, duration_ns]")
    coeffs = _shape_coefficients(duration_ns, shape)
    phase = np.exp(2j * np.pi * (times / duration_ns)[..., None] * _modes(coeffs))
    envelope = (phase @ coeffs) / _peak(coeffs)
    envelope = np.where((times == 0) | (times == duration_ns), 0j, envelope).astype(
        np.complex128, copy=False
    )
    return WaveformSamples(envelope.real, envelope.imag, np.abs(envelope))


def sample_asset_waveform(
    duration_ns: float, shape: FastDragShape
) -> AssetWaveformSamples:
    """Sample a shape for raw arb playback, without reading or writing files.

    duration_ns is the positive finite pulse length in ns. Evaluate shape at
    0.1 ns intervals from zero, including the exact endpoint (a shorter final
    interval if needed). Return time in µs and I/Q with unit sampled magnitude
    peak to float64 precision; qdata is None if Q is entirely zero.

    Raise ValueError if the duration exceeds the arb sample limit or no
    finite nonzero sample peak can be normalized.
    """
    _validate_duration(duration_ns)
    duration_us = duration_ns / 1000
    if duration_us > (MAX_ARB_WAVEFORM_SAMPLES - 1) / _ASSET_SAMPLES_PER_US:
        raise ValueError("duration_ns exceeds the raw arb sample limit")
    steps = int(np.ceil(duration_us * _ASSET_SAMPLES_PER_US))
    time_us = np.arange(steps, dtype=np.float64) / _ASSET_SAMPLES_PER_US
    time_us = np.append(time_us[time_us < duration_us], duration_us)
    time_ns = time_us * 1000
    time_ns[-1] = duration_ns
    samples = sample_waveform(duration_ns, shape, time_ns)
    peak = np.max(np.hypot(samples.i, samples.q))
    if not np.isfinite(peak) or peak == 0.0:
        raise ValueError("raw arb samples must have a finite nonzero peak")
    idata, qdata = samples.i / peak, samples.q / peak
    if np.max(np.hypot(idata, qdata)) > 1.0:
        # Rounding during division can put the sampled peak just above one.
        peak = np.nextafter(peak, np.inf)
        idata, qdata = samples.i / peak, samples.q / peak
    return validate_samples(time=time_us, idata=idata, qdata=qdata)


def evaluate(request: DesignRequest, shape: FastDragShape) -> DesignEvaluation:
    """Calculate the score and each RF-window dBc for the supplied shape.

    Use the request's duration, carrier and avoid lines, with point
    evaluation at zero half-width. Normalize positive I area for the score;
    dBc does not require positive area. Raise ValueError if the shape's
    coefficient count differs from request.n_harmonics.
    """
    _validate_harmonics(request, shape)
    envelope = _shape_coefficients(request.duration_ns, shape)
    area = envelope[request.n_harmonics]
    coeffs_by_order = {1: envelope, 2: np.convolve(envelope, envelope)}
    window_dbc: list[float] = []
    score = 0.0
    for window in _windows(request):
        line = window.line
        coeffs = coeffs_by_order[line.photons]
        power = window.power(coeffs)
        window_dbc.append(float(_dbc(power, coeffs).item()))
        if area > 0 and line.weight:
            area_normalized_power = power / area ** (2 * line.photons)
            score += (
                line.weight
                * area_normalized_power
                / _cosine_carrier_power(line.photons)
            )
    return DesignEvaluation(float(score) if area > 0 else None, tuple(window_dbc))


@dataclass(frozen=True)
class _Window:
    line: AvoidLine
    kernel: _FloatArray

    def power(self, coeffs: _FloatArray) -> float:
        amplitudes = self.kernel @ coeffs
        return float(amplitudes @ amplitudes)


def _windows(request: DesignRequest) -> tuple[_Window, ...]:
    windows: list[_Window] = []
    for line in request.avoid:
        offsets = (
            line.freq_mhz - request.carrier_mhz
        ) + line.half_width_mhz * _WINDOW_NODES
        detuning = _detuning(request, offsets, line.photons)
        n_modes = 2 * request.n_harmonics * line.photons + 1
        # Gauss–Legendre weights sum to two; a mean uses half that weight.
        kernel = np.sqrt(_WINDOW_WEIGHTS[:, None] / 2) * _fourier_kernel(
            detuning, n_modes
        )
        windows.append(_Window(line, kernel))
    return tuple(windows)


def _cosine_carrier_power(photons: int) -> float:
    # Cosine's mean envelope and squared envelope are 1 and 3/2.
    return 1.0 if photons == 1 else 2.25


def spectrum(
    request: DesignRequest, shape: FastDragShape, rf_mhz: ArrayLike, *, photons: int
) -> _FloatArray:
    """Return envelope (photons=1) or squared-envelope (photons=2) power in dBc.

    Evaluate at finite RF coordinates in MHz (signed offsets for a zero
    carrier), with the same array shape as rf_mhz. The reference is the
    shape's power at request.carrier_mhz for the chosen order; return NaN
    for a zero reference and -inf for zero power with a nonzero reference.
    Raise ValueError for invalid coordinates, photon order or harmonic count.
    """
    _validate_photons(photons)
    _validate_harmonics(request, shape)
    rf = np.asarray(rf_mhz, dtype=np.float64)
    if not np.all(np.isfinite(rf)):
        raise ValueError("rf_mhz must be finite")
    coeffs = _shape_coefficients(request.duration_ns, shape)
    if photons == 2:
        coeffs = np.convolve(coeffs, coeffs)
    detuning = _detuning(request, rf - request.carrier_mhz, photons)
    return _dbc((_fourier_kernel(detuning, coeffs.size) @ coeffs) ** 2, coeffs)


def render(
    request: DesignRequest,
    shape: FastDragShape,
    *,
    waveform_ax: Axes,
    envelope_ax: Axes,
    squared_envelope_ax: Axes,
) -> DesignEvaluation:
    """Clear and redraw the three caller-supplied Matplotlib axes.

    Draw peak-normalized I, Q and magnitude on waveform_ax, and RF power
    in carrier-relative dBc on envelope_ax (one photon) and
    squared_envelope_ax (two photons). Both spectra show a same-length
    cosine reference and their own order's annotated windows.
    Return the score and dBc used for the annotations even when the
    score is undefined. The caller owns the figure and its redraw.
    Raise ValueError if the harmonic count does not match the request.
    """
    assessment = evaluate(request, shape)
    times = np.linspace(0, request.duration_ns, 1025)
    samples = sample_waveform(request.duration_ns, shape, times)
    waveform_ax.clear()
    waveform_ax.plot(times, samples.i, label="I")
    waveform_ax.plot(times, samples.q, label="Q")
    waveform_ax.plot(times, samples.magnitude, ":", label="|I+iQ|")
    waveform_ax.set(
        title="Normalized waveform (peak |I+iQ| = 1)",
        xlabel="Time (ns)",
        ylabel="Amplitude",
        xlim=(0, request.duration_ns),
    )
    waveform_ax.legend()

    rf = _spectrum_grid(request)
    _render_spectrum(request, shape, envelope_ax, rf, assessment, photons=1)
    _render_spectrum(request, shape, squared_envelope_ax, rf, assessment, photons=2)
    return assessment


def _spectrum_grid(request: DesignRequest) -> _FloatArray:
    carrier = request.carrier_mhz
    half_span = (request.n_harmonics + 2) * (1000 / request.duration_ns)
    edges = [carrier - half_span, carrier + half_span]
    for line in request.avoid:
        edges.extend(
            (line.freq_mhz - line.half_width_mhz, line.freq_mhz + line.half_width_mhz)
        )
    lo, hi = min(edges), max(edges)
    margin = 0.05 * (hi - lo)
    return np.unique(np.r_[np.linspace(lo - margin, hi + margin, 2401), carrier])


def _render_spectrum(
    request: DesignRequest,
    shape: FastDragShape,
    ax: Axes,
    rf: _FloatArray,
    assessment: DesignEvaluation,
    *,
    photons: int,
) -> None:
    cosine = FastDragShape((1.0,) + (0.0,) * (request.n_harmonics - 1), beta_ns=0.0)
    floor_dbc = -100.0  # Display floor only; annotations use the actual window powers.
    ax.clear()
    ax.plot(
        rf,
        np.maximum(spectrum(request, shape, rf, photons=photons), floor_dbc),
        label="Preview",
    )
    ax.plot(
        rf,
        np.maximum(spectrum(request, cosine, rf, photons=photons), floor_dbc),
        "--",
        color="0.5",
        label="Cosine",
    )
    title = (
        r"Envelope spectrum $|\mathrm{FT}(E)|^2$"
        if photons == 1
        else r"Squared-envelope spectrum $|\mathrm{FT}(E^2)|^2$"
    )
    ax.set(title=title, xlabel="RF (MHz)", ylabel="Power (dBc)", xlim=(rf[0], rf[-1]))
    ax.set_ylim(bottom=floor_dbc)
    ax.legend(loc="lower right")
    windows = sorted(
        (
            (line, dbc)
            for line, dbc in zip(request.avoid, assessment.window_dbc, strict=True)
            if line.photons == photons
        ),
        key=lambda item: item[0].freq_mhz,
    )
    for row, (line, dbc) in enumerate(windows):
        _annotate_window(ax, line, dbc, row)


def _annotate_window(ax: Axes, line: AvoidLine, dbc: float, row: int) -> None:
    color = "C2"
    center, width = line.freq_mhz, line.half_width_mhz
    if width:
        ax.axvspan(center - width, center + width, color=color, alpha=0.18, lw=0)
    else:
        ax.axvline(center, color=color, alpha=0.5, lw=1)
    label = "undefined dBc" if np.isnan(dbc) else f"{dbc:.1f} dBc"
    ax.text(
        center,
        0.96 - 0.15 * (row % 4),
        label,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize="small",
    )


def _detuning(
    request: DesignRequest, offset_mhz: _FloatArray, photons: int
) -> _FloatArray:
    # Convert MHz × ns to cycles across the full pulse.
    return offset_mhz * (request.duration_ns / 1000 * photons)


def _fourier_kernel(detuning: _FloatArray, n_modes: int) -> _FloatArray:
    # Integral on unit time for mode m is sinc(detuning-m) exp(-iπ(detuning-m)).
    # Drop the common phase exp(-iπ detuning) before taking power.
    n = n_modes // 2
    modes = np.arange(-n, n + 1)
    delta = detuning[..., None] - modes
    # np.sinc is not exactly zero at nonzero integers.
    sinc = np.where((delta == np.rint(delta)) & (delta != 0), 0.0, np.sinc(delta))
    return sinc * np.where(modes % 2, -1, 1)


def _dbc(power: _FloatArray | float, coeffs: _FloatArray) -> _FloatArray:
    dc = abs(coeffs[coeffs.size // 2])
    if dc == 0:
        return np.full(np.shape(power), np.nan)
    with np.errstate(divide="ignore"):
        return np.asarray(10 * np.log10(power) - 20 * np.log10(dc))


def _validate_harmonics(request: DesignRequest, shape: FastDragShape) -> None:
    if len(shape.i_weights) != request.n_harmonics:
        raise ValueError("shape.i_weights must match request.n_harmonics")


def _validate_photons(photons: int) -> None:
    if type(photons) is not int or photons not in (1, 2):
        raise ValueError("photons must be 1 or 2")


def _validate_duration(duration_ns: float) -> None:
    if not np.isfinite(duration_ns) or duration_ns <= 0:
        raise ValueError("duration_ns must be positive and finite")


def _shape_coefficients(duration_ns: float, shape: FastDragShape) -> _FloatArray:
    # Scale by a power of two so rescaling cannot round a zero area positive.
    weights = np.asarray(shape.i_weights, dtype=np.float64)
    _, exponent = np.frexp(np.max(np.abs(weights)))
    scaled = np.ldexp(weights, -int(exponent))
    coeffs = _coefficients(scaled, shape.beta_ns / duration_ns)
    coeffs[weights.size] = fsum(scaled)
    return coeffs


def _coefficients(weights: _FloatArray, beta_fraction: float) -> _FloatArray:
    """Return E's real Fourier coefficients in mode order -N .. N on the last axis."""
    drag = (beta_fraction * np.arange(1, weights.shape[-1] + 1)) * weights
    return np.concatenate(
        (
            (-weights - drag)[..., ::-1] / 2,
            np.sum(weights, axis=-1, keepdims=True),
            (-weights + drag) / 2,
        ),
        axis=-1,
    )


def _modes(coeffs: _FloatArray) -> NDArray[np.int64]:
    n = coeffs.size // 2
    return np.arange(-n, n + 1, dtype=np.int64)


def _peak(coeffs: _FloatArray) -> float:
    # Autocorrelation gives the cosine series for |E|². As a Chebyshev
    # polynomial in cos(2πt/T), its maximum is at an endpoint or stationary root.
    if not np.any(coeffs):
        return 1.0
    corr = np.correlate(coeffs, coeffs, mode="full")[coeffs.size - 1 :]
    corr[1:] *= 2
    roots = chebyshev.chebroots(chebyshev.chebder(corr))
    interior = roots.real[(roots.imag == 0) & (np.abs(roots.real) < 1)]
    return float(np.sqrt(np.max(chebyshev.chebval(np.r_[-1.0, interior, 1.0], corr))))
