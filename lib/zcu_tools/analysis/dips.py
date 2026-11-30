"""Width-sensitive dip selection on magnitude spectra, without plotting or I/O."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths


@dataclass(frozen=True)
class DipFinderOptions:
    """Controls for magnitude dip selection.

    smoothing_sigma is Gaussian sigma in samples; zero disables smoothing.
    prominence_factor multiplies the adjacent-difference robust noise estimate.
    max_fwhm is the largest accepted half-prominence width in MHz.
    min_separation is the minimum selected center spacing in MHz.
    max_dips limits the score-ranked selection; None selects all separated dips.
    Numeric controls must be finite; sigma and prominence_factor are nonnegative,
    widths and spacing positive, and max_dips a positive integer or None.
    Invalid controls raise ValueError on construction; booleans are rejected.
    """

    smoothing_sigma: float = 0.0
    prominence_factor: float = 5.0
    max_fwhm: float = 25.0
    min_separation: float = 1.0
    max_dips: int | None = None

    def __post_init__(self) -> None:
        _validate_controls(
            (
                ("smoothing_sigma", self.smoothing_sigma, True),
                ("prominence_factor", self.prominence_factor, True),
                ("max_fwhm", self.max_fwhm, False),
                ("min_separation", self.min_separation, False),
            ),
            self.max_dips,
        )


def _validate_controls(
    controls: tuple[tuple[str, object, bool], ...], max_dips: object
) -> None:
    # Editors and JSON callers can supply runtime types outside the annotations.
    for name, value, allow_zero in controls:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value < 0
            or (not allow_zero and value == 0)
        ):
            raise ValueError(
                f"{name} must be finite and {'>= 0' if allow_zero else '> 0'}"
            )
    if max_dips is not None and (
        isinstance(max_dips, bool) or not isinstance(max_dips, int) or max_dips <= 0
    ):
        raise ValueError("max_dips must be a positive integer or None")


@dataclass(frozen=True)
class SpectrumDip:
    """One interior minimum, measured on the background-subtracted spectrum.

    freq is the sampled center in MHz. depth is prominence in magnitude units.
    fwhm is the half-prominence width in MHz, at least the local mean sample step.
    score is depth / fwhm in magnitude units per MHz.
    """

    freq: float
    depth: float
    fwhm: float
    score: float


_DipGate = Literal["snr", "fwhm", "separation"]
_DipEdge = Literal["low", "high"]


@dataclass(frozen=True)
class SurveyDip:
    """An accepted minimum on the background-subtracted spectrum.

    freq is the sampled center in MHz. snr is the dimensionless prominence-to-noise
    ratio. fwhm is the half-prominence width in MHz, floored at the local mean step.
    """

    freq: float
    snr: float
    fwhm: float


@dataclass(frozen=True)
class RejectedDip:
    """A minimum excluded by its first failed gate.

    freq is the sampled center in MHz, snr is dimensionless, and fwhm is the
    half-prominence width in MHz, floored at the local mean step. gate is 'snr',
    'fwhm', or 'separation'. value and limit are the measured quantity and its
    threshold: dimensionless for 'snr', MHz for 'fwhm' and 'separation'. For
    'separation', value is the distance to neighbor, the blocking candidate's
    frequency in MHz. Otherwise neighbor is None.
    """

    freq: float
    snr: float
    fwhm: float
    gate: _DipGate
    value: float
    limit: float
    neighbor: float | None = None


@dataclass(frozen=True)
class DipSurvey:
    """Candidates, rejections and diagnostics for a single magnitude spectrum.

    candidates contains every passing dip, ranked by descending SNR / FWHM,
    with ties broken by ascending frequency. rejected groups up to three dips
    per gate in 'snr', 'fwhm', 'separation' order; each group is sorted by descending
    SNR, then ascending frequency. edges lists 'low' and/or 'high' (in that order)
    if a point within the corresponding outer three samples falls below the
    negative SNR threshold on the residual. noise is the estimated noise in
    magnitude units; it is zero when the fallback SNR denominator was used.
    """

    candidates: tuple[SurveyDip, ...]
    rejected: tuple[RejectedDip, ...]
    edges: tuple[_DipEdge, ...]
    noise: float


def survey_spectrum_dips(
    freqs: NDArray[np.float64],
    magnitude: NDArray[np.float64],
    *,
    min_snr: float,
    max_fwhm: float,
    min_separation: float,
) -> DipSurvey:
    """Survey interior magnitude minima and report the first gate each fails.

    freqs and magnitude must be matching finite 1-D arrays with >= 11 points,
    distinct frequencies in MHz (any order), and nonnegative magnitude. Inputs
    are not modified. All three thresholds must be finite and positive, excluding
    booleans. Invalid spectra or thresholds raise ValueError.

    Subtract the line through the outer 10% medians (at least two points per
    side). Estimate noise as adjacent-difference MAD / 0.67449 / sqrt(2). If noise
    is zero, use max(1e-6 * magnitude range, machine epsilon) as the denominator
    for SNR and as the noise scale for edge flags. Flag a side if any of its outer
    three residuals is below -min_snr times that scale.

    Reject minima with prominence / noise below min_snr or with half-prominence
    width above max_fwhm (MHz), in that order. For the rest, reject any center
    less than min_separation (MHz) from an already accepted center, in descending
    SNR / FWHM order (lower frequency first on ties).
    """
    _validate_controls(
        (
            ("min_snr", min_snr, False),
            ("max_fwhm", max_fwhm, False),
            ("min_separation", min_separation, False),
        ),
        None,
    )
    freqs, corrected, noise, floor = _prepare_spectrum(freqs, magnitude)
    noise_scale = float(noise or floor)
    centers, depths, widths = _measure_dips(freqs, corrected, threshold=0.0)
    dips = tuple(
        SurveyDip(float(freq), float(depth) / noise_scale, float(width))
        for freq, depth, width in zip(centers, depths, widths, strict=True)
    )
    candidates, rejected = _apply_gates(dips, min_snr, max_fwhm, min_separation)
    edges = _flag_edges(corrected, min_snr * noise_scale)
    return DipSurvey(candidates, rejected, edges, float(noise))


def _apply_gates(
    dips: tuple[SurveyDip, ...], min_snr: float, max_fwhm: float, min_separation: float
) -> tuple[tuple[SurveyDip, ...], tuple[RejectedDip, ...]]:
    """Keep passing dips in score order and the three highest-SNR misses per gate."""
    candidates: list[SurveyDip] = []
    rejected: dict[_DipGate, list[RejectedDip]] = {
        "snr": [],
        "fwhm": [],
        "separation": [],
    }
    for dip in sorted(dips, key=lambda dip: (-dip.snr / dip.fwhm, dip.freq)):
        if dip.snr < min_snr:
            rejected["snr"].append(
                RejectedDip(dip.freq, dip.snr, dip.fwhm, "snr", dip.snr, min_snr)
            )
            continue
        if dip.fwhm > max_fwhm:
            rejected["fwhm"].append(
                RejectedDip(dip.freq, dip.snr, dip.fwhm, "fwhm", dip.fwhm, max_fwhm)
            )
            continue
        neighbor = next(
            (
                other.freq
                for other in candidates
                if abs(other.freq - dip.freq) < min_separation
            ),
            None,
        )
        if neighbor is None:
            candidates.append(dip)
        else:
            rejected["separation"].append(
                RejectedDip(
                    dip.freq,
                    dip.snr,
                    dip.fwhm,
                    "separation",
                    abs(neighbor - dip.freq),
                    min_separation,
                    neighbor,
                )
            )
    return tuple(candidates), tuple(
        dip
        for group in rejected.values()
        for dip in sorted(group, key=lambda dip: (-dip.snr, dip.freq))[:3]
    )


def _flag_edges(
    corrected: NDArray[np.float64], threshold: float
) -> tuple[_DipEdge, ...]:
    """Report each side whose outer three samples reach below -threshold."""
    edges: list[_DipEdge] = []
    if np.any(corrected[:3] < -threshold):
        edges.append("low")
    if np.any(corrected[-3:] < -threshold):
        edges.append("high")
    return tuple(edges)


def find_spectrum_dips(
    freqs: NDArray[np.float64],
    magnitude: NDArray[np.float64],
    options: DipFinderOptions | None = None,
) -> tuple[SpectrumDip, ...]:
    """Select dips by descending depth / FWHM, with stable low-frequency ties.

    freqs and magnitude are matching finite 1-D arrays with >= 11 points.
    Frequencies are distinct absolute MHz, in any order; magnitude is nonnegative.
    Inputs are not modified. Invalid arrays raise ValueError. options=None uses
    DipFinderOptions defaults.

    Background joins the median frequency and magnitude in each outer 10% of
    sorted points (at least two per edge). Noise is adjacent-difference MAD /
    0.67449 / sqrt(2), before optional smoothing. Prominence must exceed the larger
    of prominence_factor * noise, 1e-6 of the magnitude range and machine epsilon.
    FWHM is interpolated at half prominence, floored at the mean of the two steps
    adjacent to the minimum. Width filtering precedes greedy spacing and count
    selection. Edge minima are excluded. No candidates returns an empty tuple.
    """
    if options is None:
        options = DipFinderOptions()
    freqs, corrected, noise, floor = _prepare_spectrum(freqs, magnitude)
    threshold = max(options.prominence_factor * noise, floor)
    return _select_dips(freqs, corrected, options, threshold)


def estimate_prominence_factor(
    freqs: NDArray[np.float64],
    magnitude: NDArray[np.float64],
    options: DipFinderOptions | None = None,
    *,
    expected_dips: int,
) -> float:
    """Estimate a noise multiplier separating the requested prominence ranks.

    freqs and magnitude follow find_spectrum_dips: matching finite 1-D arrays
    with >= 11 points, distinct frequencies in MHz and nonnegative magnitude.
    Inputs are not modified. options=None uses DipFinderOptions defaults.
    expected_dips must be a positive integer, excluding bool. Invalid counts or
    arrays raise ValueError.

    options.prominence_factor and options.max_dips are ignored while collecting
    candidates with the same background, noise, smoothing, width and spacing rules.
    Candidates are then ranked by prominence / noise, not depth / FWHM.
    With more than N candidates, return the midpoint of ranks N and N+1, where
    N=expected_dips. For example, ratios 12, 8 and 4 with N=2 give factor 6.
    Otherwise return max(1e-6 * ptp(magnitude), machine epsilon) / noise, retaining
    all candidates. Zero noise returns 0.0, leaving that same floor in effect.

    Apply the factor with max_dips=N in find_spectrum_dips to select N dips (or
    all candidates if fewer exist). This count guarantee includes max_dips, not
    just thresholding: equal boundary prominences still use their midpoint, and
    zero noise cannot separate prominences. The finder resolves excess candidates
    by its existing depth / FWHM score and stable low-frequency ties.
    """
    _validate_expected_dips(expected_dips)
    if options is None:
        options = DipFinderOptions()
    freqs, corrected, noise, floor = _prepare_spectrum(freqs, magnitude)
    if noise == 0:
        return 0.0
    candidates = _select_dips(freqs, corrected, replace(options, max_dips=None), floor)
    if len(candidates) <= expected_dips:
        return floor / noise
    ratios = sorted((dip.depth / noise for dip in candidates), reverse=True)
    return (ratios[expected_dips - 1] + ratios[expected_dips]) / 2


def _validate_expected_dips(expected_dips: object) -> None:
    # Runtime callers can supply counts outside the public integer annotation.
    if (
        isinstance(expected_dips, bool)
        or not isinstance(expected_dips, int)
        or expected_dips <= 0
    ):
        raise ValueError("expected_dips must be a positive integer")


def _prepare_spectrum(
    freqs: NDArray[np.float64], magnitude: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Validate, sort and detrend, returning frequencies, residual, noise and floor."""
    freqs = np.asarray(freqs, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    if freqs.ndim != 1 or magnitude.shape != freqs.shape or freqs.size < 11:
        raise ValueError("Dip selection needs matching (P,) arrays with P >= 11")
    if not np.all(np.isfinite(freqs)) or not np.all(np.isfinite(magnitude)):
        raise ValueError("Dip selection needs a complete finite spectrum")
    if np.any(magnitude < 0):
        raise ValueError("magnitude must be nonnegative")
    order = np.argsort(freqs)
    freqs, magnitude = freqs[order], magnitude[order]
    if np.any(np.diff(freqs) <= 0):
        raise ValueError("Dip selection needs distinct frequencies")
    edge = max(2, freqs.size // 10)
    x0, x1 = np.median(freqs[:edge]), np.median(freqs[-edge:])
    y0, y1 = np.median(magnitude[:edge]), np.median(magnitude[-edge:])
    corrected = magnitude - (y0 + (y1 - y0) * (freqs - x0) / (x1 - x0))
    difference = np.diff(corrected)
    noise = float(np.median(np.abs(difference - np.median(difference)))) / (
        0.67449 * np.sqrt(2)
    )
    floor = max(1e-6 * float(np.ptp(magnitude)), np.finfo(float).eps)
    return freqs, corrected, noise, floor


def _select_dips(
    freqs: NDArray[np.float64],
    corrected: NDArray[np.float64],
    options: DipFinderOptions,
    threshold: float,
) -> tuple[SpectrumDip, ...]:
    """Apply smoothing, prominence, width and greedy score selection to a residual."""
    if options.smoothing_sigma > 0:
        corrected = gaussian_filter1d(corrected, sigma=options.smoothing_sigma)
    centers, depths, widths = _measure_dips(freqs, corrected, threshold)
    dips = tuple(
        SpectrumDip(float(freq), float(depth), float(width), float(depth / width))
        for freq, depth, width in zip(centers, depths, widths, strict=True)
        if width <= options.max_fwhm
    )
    selected: list[SpectrumDip] = []
    for dip in sorted(dips, key=lambda dip: -dip.score):
        if all(
            abs(dip.freq - other.freq) >= options.min_separation for other in selected
        ):
            selected.append(dip)
            if len(selected) == options.max_dips:
                break
    return tuple(selected)


def _measure_dips(
    freqs: NDArray[np.float64], corrected: NDArray[np.float64], threshold: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return centers (MHz), prominences (magnitude), and floored widths (MHz)."""
    indices, properties = find_peaks(-corrected, prominence=threshold)
    _, _, left, right = peak_widths(
        -corrected,
        indices,
        rel_height=0.5,
        prominence_data=(
            properties["prominences"],
            properties["left_bases"],
            properties["right_bases"],
        ),
    )
    sample_indices = np.arange(freqs.size)
    widths = np.interp(right, sample_indices, freqs) - np.interp(
        left, sample_indices, freqs
    )
    steps = (freqs[indices + 1] - freqs[indices - 1]) / 2
    return freqs[indices], properties["prominences"], np.maximum(widths, steps)
