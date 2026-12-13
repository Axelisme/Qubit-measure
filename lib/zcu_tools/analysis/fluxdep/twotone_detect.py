"""Find TwoTone resonance points in a device-by-frequency IQ spectrum.

Quadratic Savitzky–Golay smoothing suppresses noise faster than a line; a
truncated running median removes baselines slower than a line without padding
the band edges. Per-trace whitening estimates the IQ noise ellipse from lagged
differences, assuming noise a median window apart is nearly uncorrelated.
The densest IQ neighborhood estimates the background E, assuming background
samples dominate a trace. A broad line can fill a trace and leave no samples
for the refinement; in that case E keeps its first neighborhood estimate.
The resulting z stays complex until peak scoring. A zero-width principal
axis stays unscaled so that roundoff is not amplified. A constant trace
contributes no points.
See docs/discussions/2026-12-08-twotone-line-signal-complex.md and
2026-12-08-twotone-coherent-average-spectrum.md for the IQ model and band-pass.

Source 1 scores per-trace peaks of |z|. Under the whitened Gaussian noise
model, |z| has tail exp(-height**2), so the expected number of false alarms
(NFA) sets the height across all searched cells. Prominence rejects small
bumps on broad structure, and width is measured at half the prominence.
See docs/discussions/2026-12-10-twotone-candidate-nfa.md for the test count.

Source 2 smooths z along frequency to accumulate weak lines, estimates a
noise scale over the whole interior, then clips the normalized IQ cells.
The line scan sums them coherently without reading any source-1 result. Its
NFA is nominal: it counts distinct windows across cells and slopes using a
fixed unit-noise model. Only merging reads the source-1 line footprints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral
from threading import Lock

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from ._twotone_front import whiten_twotone
from ._twotone_source2 import (
    GAUSSIAN_RADIUS_SIGMAS,
    ScanResult,
    ScoredPeak,
    merge_peaks,
    scan_source2,
    score_peaks,
    source1_extents,
)
from ._twotone_windows import count_window_tests
from .line_state import FluxPickInputs


@dataclass(frozen=True)
class SignalProcessingParams:
    """Widths in MHz, rounded to odd counts using the frequency spacing.

    ``sg_window_mhz`` smooths over five bins by default (None).
    ``median_window_mhz`` subtracts slower baselines and sets the whitening lag.
    Its default (None) is max(50 MHz, 5% of the frequency span). Explicit
    widths must round to at least three bins. This is checked before shrinking SG to
    fit the trace and the median window to at most half a trace.
    """

    sg_window_mhz: float | None = None
    median_window_mhz: float | None = None


@dataclass(frozen=True)
class PeakSourceParams:
    """Peak acceptance for either source, validated by ``detect_twotone``.

    ``nfa`` defaults to one expected false alarm per spectrum and must be
    finite and positive. When the test count is nonzero, NFA cannot exceed it.
    ``prominence`` is a minimum
    rise above the surrounding valleys, in the source's noise units. Set it
    to a nonnegative value or leave None (height threshold minus noise level).
    ``max_fwhm_mhz`` rejects peaks wider than this positive width (20 MHz by
    default), measured at half prominence.
    """

    nfa: float = 1.0
    prominence: float | None = None
    max_fwhm_mhz: float = 20.0


@dataclass(frozen=True)
class Source2Params:
    """Source-2 scan and peak options, validated by ``detect_twotone``.

    ``peaks`` sets the height, prominence and width requirements.
    ``min_cell_amplitude`` is the minimum mean amplitude along a window
    (nonnegative, in noise sigma, default 1.5). ``max_slope_mhz_per_trace``
    limits the change per trace (positive, or None to use the larger of
    100 MHz/trace and eight times the diagonal slope). ``clip`` caps the cell
    amplitude after normalization (positive, default 3 noise units).
    ``smoothing_sigma_mhz`` is the positive finite Gaussian standard deviation
    along frequency, in MHz. None uses two frequency bins. If there is a
    searchable interior, the kernel half-width (floor of three σ in bins)
    must be smaller than the number of frequency bins.
    """

    peaks: PeakSourceParams = PeakSourceParams()
    min_cell_amplitude: float = 1.5
    max_slope_mhz_per_trace: float | None = None
    clip: float = 3.0
    smoothing_sigma_mhz: float | None = None


@dataclass(frozen=True)
class MergeParams:
    """Controls how source-2 points compete with stronger points.

    ``min_spacing_mhz`` sets the minimum spacing on one trace (nonnegative,
    default 10 MHz). ``extent_traces`` expands source-1 exclusion regions by
    this many traces on each side (nonnegative integer, default 2).
    """

    min_spacing_mhz: float = 10.0
    extent_traces: int = 2


@dataclass(frozen=True)
class TwoToneDetectorParams:
    """Complete detector settings. Each group defaults to its own defaults.

    ``signal`` sets the shared preprocessing; ``source1`` sets |z| peak
    acceptance; ``source2`` sets the coherent scan and its peak acceptance;
    ``merge`` sets exclusion and spacing criteria for source-2 points.
    """

    signal: SignalProcessingParams = SignalProcessingParams()
    source1: PeakSourceParams = PeakSourceParams()
    source2: Source2Params = Source2Params()
    merge: MergeParams = MergeParams()


@dataclass(frozen=True)
class SourcePoints:
    """Parallel arrays of detected points for one source (possibly empty).

    ``trace`` and ``freq_index`` are row and column indices in the input.
    ``dev_values`` and ``freqs`` are the matching native device values and GHz.
    """

    trace: NDArray[np.int64]
    freq_index: NDArray[np.int64]
    dev_values: NDArray[np.float64]
    freqs: NDArray[np.float64]


@dataclass(frozen=True)
class SourceDetection:
    """Applied peak criteria and the surviving points for one source.

    ``threshold`` is the height in noise units, ``prominence`` is the applied
    minimum rise, and ``noise_level`` is the interior median |z| for source 1
    or the noise floor of S for source 2. An unavailable threshold, prominence,
    or noise level is NaN. ``tests`` counts eligible cells (source 1) or distinct
    windows (source 2). With nothing to test, ``tests`` is zero, the other three
    numbers are NaN, and ``points`` is empty. A positive count is the upper bound
    on NFA. ``points`` excludes frequency edges and, for source 2, points lost in
    merging.
    """

    threshold: float
    prominence: float
    noise_level: float
    tests: float
    points: SourcePoints

    def threshold_for_nfa(self, nfa: float) -> float:
        """Convert positive NFA to a noise-unit threshold using this test count.

        Raise ValueError for nonfinite/nonpositive NFA or NFA above a positive
        test count. Return NaN if there are no tests.
        """
        return _nfa_threshold(nfa, self.tests, "source")

    def nfa_for_threshold(self, threshold: float) -> float:
        """Convert a noise-unit threshold to a positive representable NFA.

        Zero returns the test count. Raise ValueError if there are no tests
        or the threshold is outside the representable range, given in noise
        units in the error message.
        """
        if self.tests <= 0:
            raise ValueError("Threshold is unavailable without tests")
        maximum = self.threshold_for_nfa(math.ulp(0.0))
        if not 0 <= threshold <= maximum:
            raise ValueError(f"Enter a threshold in [0, {maximum}] σ")
        if threshold == 0:
            return self.tests
        log_nfa = math.log(self.tests) - threshold * threshold
        return min(self.tests, math.exp(log_nfa))


@dataclass(frozen=True)
class TwoToneDetection:
    """Detector settings, spectra and points for one run.

    ``params`` is the requested settings. ``sg_window_points`` and
    ``median_window_points`` are the actual odd widths in frequency bins;
    ``edge_points`` is the number of excluded bins at each frequency end.
    ``max_slope_points`` is the scan limit in frequency bins per trace.
    ``z_magnitude`` and ``source2_signal`` are |z| and S in noise units on the
    input grid (device, frequency). Unavailable scores are NaN, including S
    at the frequency edges, unless the interior Gaussian noise power is zero,
    in which case all of S is zero.
    ``source2_candidates`` gives the source-2 points before merge spacing and
    source-1 exclusion. ``source1`` and ``source2`` give the applied criteria and
    surviving points by source. ``points`` combines those survivors, sorted
    by native device value, as a pair of arrays (native device values, GHz).
    """

    params: TwoToneDetectorParams
    sg_window_points: int
    median_window_points: int
    edge_points: int
    max_slope_points: int
    z_magnitude: NDArray[np.float32]
    source2_signal: NDArray[np.float32]
    source1: SourceDetection
    source2: SourceDetection
    points: tuple[NDArray[np.float64], NDArray[np.float64]]
    source2_candidates: SourcePoints


@dataclass(frozen=True)
class _PeakCandidates:
    """All source-1 peaks, including those excluded from the published points."""

    trace: NDArray[np.int64]
    freq_index: NDArray[np.int64]
    left: NDArray[np.float64]
    right: NDArray[np.float64]
    wide: NDArray[np.bool_]

    def extents(self, magnitude: NDArray[np.float32]) -> NDArray[np.bool_]:
        return source1_extents(
            magnitude, self.trace, self.freq_index, (self.left, self.right), self.wide
        )


@dataclass(frozen=True)
class _SignalGrid:
    step_mhz: float
    sg: int
    median: int


@dataclass(frozen=True)
class _DetectionCriteria:
    grid: _SignalGrid
    slope: int
    sigma_bins: float
    source1: tuple[float, float]
    source2: tuple[float, float]


@dataclass(frozen=True)
class _Front:
    grid: _SignalGrid
    z: NDArray[np.complex64]
    magnitude: NDArray[np.float32]
    noise: float


@dataclass(frozen=True)
class _Source1Stage:
    params: PeakSourceParams
    candidates: _PeakCandidates
    extents: NDArray[np.bool_]
    detection: SourceDetection


@dataclass(frozen=True)
class _ScanStage:
    slope: int
    clip: float
    sigma_bins: float
    result: ScanResult


@dataclass
class _DetectorCache:
    """The latest stages of one immutable spectrum, updated under one lock."""

    lock: Lock = field(default_factory=Lock)
    front: _Front | None = None
    source1: _Source1Stage | None = None
    scan: _ScanStage | None = None
    geometry_lock: Lock = field(default_factory=Lock)
    scan_tests: tuple[int, int, float] | None = None


@dataclass(frozen=True)
class TwoToneInputs:
    """Owned read-only spectrum in native device units and GHz.

    ``spectrum`` supplies device-major finite complex signals, with exactly one
    column per frequency. Construction rejects mismatched or nonfinite signals
    with ValueError and captures data independently of caller-owned arrays.
    ``stage_cache`` remembers the latest results for each detector stage.
    Concurrent calls are safe and agree with fresh computations. Callers
    do not read or write this internal field.
    """

    spectrum: FluxPickInputs
    stage_cache: _DetectorCache = field(
        default_factory=_DetectorCache, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        spectrum = self.spectrum
        if spectrum.signals.shape != (spectrum.dev_values.size, spectrum.freqs.size):
            raise ValueError("signals shape must match device and frequency axes")
        if not np.isfinite(spectrum.signals).all():
            raise ValueError("signals must contain only finite complex values")
        object.__setattr__(
            self,
            "spectrum",
            FluxPickInputs(spectrum.signals, spectrum.dev_values, spectrum.freqs),
        )


_DEFAULT_PARAMS = TwoToneDetectorParams()
_DEFAULT_SG_POINTS = 5
# The scan and its controls use the same effective width for an implicit request.
DEFAULT_SOURCE2_SIGMA_BINS = 2.0


def frequency_step_mhz(inputs: TwoToneInputs) -> float:
    """Return the frequency-bin spacing the detector uses for a captured spectrum.

    Supply TwoToneInputs with evenly spaced GHz bins. The median adjacent
    spacing is returned in MHz, regardless of axis direction. Raise ValueError
    if the spacing is not finite and positive.
    """
    step_mhz = abs(float(np.median(np.diff(inputs.spectrum.freqs * 1000.0))))
    _require_positive(step_mhz, "frequency spacing")
    return step_mhz


def _default_median_mhz(spectrum: FluxPickInputs) -> float:
    return max(50.0, 0.05 * float(np.ptp(spectrum.freqs * 1000.0)))


def _window_points(mhz: float, step_mhz: float, name: str) -> int:
    """Convert a requested MHz window to an odd bin count, before shrinking."""
    if not math.isfinite(mhz):
        raise ValueError(f"{name} window must be finite")
    return 2 * (round(max(0.0, mhz / step_mhz)) // 2) + 1


def _frequency_windows(
    spectrum: FluxPickInputs, signal: SignalProcessingParams, step_mhz: float
) -> tuple[int, int]:
    sg = (
        _DEFAULT_SG_POINTS
        if signal.sg_window_mhz is None
        else _window_points(signal.sg_window_mhz, step_mhz, "SG")
    )
    width_mhz = signal.median_window_mhz
    if width_mhz is None:
        width_mhz = _default_median_mhz(spectrum)
    median = _window_points(width_mhz, step_mhz, "median")
    if sg < 3 or (signal.median_window_mhz is not None and median < 3):
        raise ValueError(
            f"SG {sg} and median {median} points: both windows must be at least 3 points"
        )
    cols = spectrum.freqs.size
    max_sg = 2 * ((cols - 1) // 2) + 1
    max_median = 2 * ((cols // 2 - 1) // 2) + 1
    return min(sg, max_sg), min(median, max_median)


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _require_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _nfa_threshold(nfa: float, tests: float, source: str) -> float:
    if not math.isfinite(nfa) or nfa <= 0 or (tests > 0 and nfa > tests):
        raise ValueError(
            f"{source} nfa must be > 0 and at most the test count ({tests:.0f})"
        )
    # Separate logs avoid overflowing 1 / nfa for a tiny positive NFA.
    return math.sqrt(math.log(tests) - math.log(nfa)) if tests else math.nan


def _threshold(peaks: PeakSourceParams, tests: float, source: str) -> float:
    threshold = _nfa_threshold(peaks.nfa, tests, source)
    if peaks.prominence is not None:
        _require_nonnegative(peaks.prominence, f"{source} prominence")
    _require_positive(peaks.max_fwhm_mhz, f"{source} max_fwhm_mhz")
    return threshold


def _validate_scan_options(params: TwoToneDetectorParams) -> None:
    source = params.source2
    _require_positive(source.clip, "source2 clip")
    _require_nonnegative(source.min_cell_amplitude, "source2 min_cell_amplitude")
    if source.max_slope_mhz_per_trace is not None:
        _require_positive(
            source.max_slope_mhz_per_trace, "source2 max_slope_mhz_per_trace"
        )
    _require_nonnegative(params.merge.min_spacing_mhz, "merge min_spacing_mhz")
    extent = params.merge.extent_traces
    if isinstance(extent, bool) or not isinstance(extent, Integral) or extent < 0:
        raise ValueError("merge extent_traces must be a nonnegative integer")


def _smoothing_sigma_bins(
    source: Source2Params, step_mhz: float, frequency_bins: int, *, has_interior: bool
) -> float:
    """Resolve σ and bound the kernel allocation only when smoothing can run."""
    sigma_mhz = source.smoothing_sigma_mhz
    if sigma_mhz is None:
        sigma_mhz = DEFAULT_SOURCE2_SIGMA_BINS * step_mhz
    _require_positive(sigma_mhz, "source2 smoothing_sigma_mhz")
    sigma_bins = sigma_mhz / step_mhz
    # Floor(half_width) >= frequency_bins iff half_width >= frequency_bins.
    if has_interior and GAUSSIAN_RADIUS_SIGMAS * sigma_bins >= frequency_bins:
        raise ValueError(
            f"source2 smoothing_sigma_mhz: σ {sigma_mhz:g} MHz ({sigma_bins:g} bins); "
            f"Gaussian kernel half-width must be at most {frequency_bins - 1} bins"
        )
    return sigma_bins


def _slope_points(
    source: Source2Params, spectrum: FluxPickInputs, step_mhz: float
) -> int:
    slope_mhz = source.max_slope_mhz_per_trace
    if slope_mhz is not None:
        return math.ceil(slope_mhz / step_mhz)
    rows, cols = spectrum.signals.shape
    return max(math.ceil(100.0 / step_mhz), math.ceil(8 * cols / rows))


def _source1_candidates(
    magnitude: NDArray[np.float32],
    threshold: float,
    prominence: float,
    width_cap: float,
) -> _PeakCandidates:
    traces, indices, left, right, wide = [], [], [], [], []
    for i, amp in enumerate(magnitude):
        peaks, props = find_peaks(
            amp,
            height=threshold,
            prominence=prominence,
            width=(None, None),
            rel_height=0.5,
        )
        traces.append(np.full(peaks.size, i, dtype=np.int64))
        indices.append(peaks)
        left.append(props["left_ips"])
        right.append(props["right_ips"])
        wide.append(props["widths"] > width_cap)
    return _PeakCandidates(
        np.concatenate(traces),
        np.concatenate(indices).astype(np.int64, copy=False),
        np.concatenate(left),
        np.concatenate(right),
        np.concatenate(wide),
    )


def _source_points(
    spectrum: FluxPickInputs, traces: NDArray[np.int64], indices: NDArray[np.int64]
) -> SourcePoints:
    dev_values, freqs = spectrum.dev_values[traces], spectrum.freqs[indices]
    for values in (traces, indices, dev_values, freqs):
        values.setflags(write=False)
    return SourcePoints(traces, indices, dev_values, freqs)


def _empty_points(spectrum: FluxPickInputs) -> SourcePoints:
    empty = np.empty(0, dtype=np.int64)
    return _source_points(spectrum, empty, empty)


def _front_for(inputs: TwoToneInputs, grid: _SignalGrid) -> _Front:
    """Reuse the front end for the same grid; caller holds the cache lock."""
    cache = inputs.stage_cache
    front = cache.front
    if front is None or front.grid != grid:
        signals = inputs.spectrum.signals
        usable = grid.sg >= 3 and grid.median >= 3
        z = (
            whiten_twotone(signals, grid.sg, grid.median)
            if usable
            else np.full(signals.shape, np.nan, dtype=np.complex64)
        )
        magnitude = np.abs(z)
        interior = magnitude[:, grid.sg : -grid.sg]
        noise = float(np.median(interior)) if usable and interior.size else math.nan
        magnitude.setflags(write=False)
        front = cache.front = _Front(grid, z, magnitude, noise)
        cache.source1 = None
        cache.scan = None
    return front


def _source1_for(
    inputs: TwoToneInputs,
    front: _Front,
    peaks: PeakSourceParams,
    tests: float,
    threshold: float,
) -> _Source1Stage:
    """Reuse source 1 for the same peak settings and front; caller holds the lock."""
    cached = inputs.stage_cache.source1
    if cached is not None and cached.params == peaks:
        return cached
    prominence = (
        threshold - front.noise if peaks.prominence is None else peaks.prominence
    )
    candidates = _source1_candidates(
        front.magnitude, threshold, prominence, peaks.max_fwhm_mhz / front.grid.step_mhz
    )
    # Merge exclusions use even the source-1 candidates not emitted as points.
    edge = front.grid.sg
    cols = candidates.freq_index
    inside = (cols >= edge) & (cols < front.magnitude.shape[1] - edge)
    keep = inside & ~candidates.wide
    points = _source_points(inputs.spectrum, candidates.trace[keep], cols[keep])
    detection = SourceDetection(threshold, prominence, front.noise, tests, points)
    stage = _Source1Stage(
        peaks, candidates, candidates.extents(front.magnitude), detection
    )
    inputs.stage_cache.source1 = stage
    return stage


def _scan_for(
    cache: _DetectorCache, front: _Front, slope: int, clip: float, sigma_bins: float
) -> ScanResult:
    """Reuse the scan for the same front, slope, clip and σ; caller holds the lock."""
    stage = cache.scan
    if stage is None or (stage.slope, stage.clip, stage.sigma_bins) != (
        slope,
        clip,
        sigma_bins,
    ):
        scan = scan_source2(front.z, front.grid.sg, slope, clip, sigma_bins)
        stage = cache.scan = _ScanStage(slope, clip, sigma_bins, scan)
    return stage.result


def _scan_test_count(inputs: TwoToneInputs, edge: int, slope: int) -> float:
    """Count tests from grid geometry without waiting for running detection."""
    cache = inputs.stage_cache
    with cache.geometry_lock:
        record = cache.scan_tests
        if record is not None and record[:2] == (edge, slope):
            return record[2]
        rows, cols = inputs.spectrum.signals.shape
        count = float(count_window_tests(rows, cols - 2 * edge, slope))
        cache.scan_tests = (edge, slope, count)
        return count


def _score_source2(
    scan: ScanResult, source: Source2Params, step_mhz: float, threshold: float
) -> tuple[list[list[ScoredPeak]], float]:
    """Return ranked peaks by trace and the applied prominence, before merging."""
    peaks = source.peaks
    prominence = (
        threshold - scan.noise if peaks.prominence is None else peaks.prominence
    )
    if not math.isfinite(scan.noise) or scan.noise == 0:
        return [], prominence
    return score_peaks(
        scan,
        threshold,
        prominence,
        peaks.max_fwhm_mhz / step_mhz,
        source.min_cell_amplitude,
    ), prominence


def _interior_points(
    spectrum: FluxPickInputs,
    edge: int,
    traces: NDArray[np.int64],
    indices: NDArray[np.int64],
) -> SourcePoints:
    # Refinement can move a peak into an edge bin next to the scan interior.
    interior = (indices >= edge) & (indices < spectrum.freqs.size - edge)
    return _source_points(spectrum, traces[interior], indices[interior])


def _merge_source2(
    spectrum: FluxPickInputs,
    grid: _SignalGrid,
    source1: _Source1Stage,
    candidates: list[list[ScoredPeak]],
    merge: MergeParams,
) -> SourcePoints:
    """Apply source-1 exclusion and spacing to the ranked source-2 candidates."""
    original = source1.candidates
    narrow = ~original.wide
    traces, indices = merge_peaks(
        candidates,
        (original.trace[narrow], original.freq_index[narrow]),
        source1.extents,
        merge.extent_traces,
        merge.min_spacing_mhz,
        grid.step_mhz,
    )
    return _interior_points(spectrum, grid.sg, traces, indices)


def _combined_points(
    source1: SourcePoints, source2: SourcePoints
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    device = np.concatenate((source1.dev_values, source2.dev_values))
    freq = np.concatenate((source1.freqs, source2.freqs))
    order = np.argsort(device, kind="stable")
    return device[order], freq[order]


def _validated_criteria(
    inputs: TwoToneInputs, params: TwoToneDetectorParams
) -> _DetectionCriteria:
    spectrum = inputs.spectrum
    n_traces, n_freq = spectrum.signals.shape
    step_mhz = frequency_step_mhz(inputs)
    sg, median = _frequency_windows(spectrum, params.signal, step_mhz)
    interior = max(0, n_freq - 2 * sg) if median >= 3 else 0
    tests = float(n_traces * interior)
    threshold = _threshold(params.source1, tests, "source1")
    _validate_scan_options(params)
    sigma_bins = _smoothing_sigma_bins(
        params.source2, step_mhz, n_freq, has_interior=interior > 0
    )
    slope = _slope_points(params.source2, spectrum, step_mhz)
    tests2 = _scan_test_count(inputs, sg, slope) if interior else 0.0
    threshold2 = _threshold(params.source2.peaks, tests2, "source2")
    return _DetectionCriteria(
        _SignalGrid(step_mhz, sg, median),
        slope,
        sigma_bins,
        (tests, threshold),
        (tests2, threshold2),
    )


def default_twotone_params(inputs: TwoToneInputs) -> TwoToneDetectorParams:
    """Return the detector's starting settings for a captured TwoTone spectrum.

    Supply ``TwoToneInputs`` with evenly spaced GHz frequency bins. The SG and
    median requests are in MHz, before shrinking. The source-2 slope cap is
    in MHz per trace, and its Gaussian σ is two frequency bins in MHz.
    On coarse, short scans where explicit windows would
    fail validation, both widths stay None. Both prominences also stay None
    so they follow their thresholds. All other settings use dataclass defaults.

    Pass the result to ``detect_twotone(inputs, params)`` for the same points,
    thresholds, prominences, noise levels and effective windows as omitting
    ``params``. This function does not detect points and raises ``ValueError``
    if the frequency spacing is not finite and positive.
    """
    spectrum = inputs.spectrum
    step_mhz = frequency_step_mhz(inputs)
    signal = SignalProcessingParams(
        sg_window_mhz=_DEFAULT_SG_POINTS * step_mhz,
        median_window_mhz=_default_median_mhz(spectrum),
    )
    try:
        _frequency_windows(spectrum, signal, step_mhz)
    except ValueError:
        # A coarse, short scan can be usable only with implicit windows.
        signal = _DEFAULT_PARAMS.signal

    slope_points = _slope_points(_DEFAULT_PARAMS.source2, spectrum, step_mhz)
    slope_mhz = slope_points * step_mhz
    if slope_mhz / step_mhz > slope_points:
        # The explicit MHz-to-bin conversion rounds up, so stay inside the cap.
        slope_mhz = math.nextafter(slope_mhz, 0.0)
    return TwoToneDetectorParams(
        signal=signal,
        source2=Source2Params(
            max_slope_mhz_per_trace=slope_mhz,
            smoothing_sigma_mhz=DEFAULT_SOURCE2_SIGMA_BINS * step_mhz,
        ),
    )


def validate_twotone_params(
    inputs: TwoToneInputs, params: TwoToneDetectorParams
) -> None:
    """Raise ValueError if settings are invalid for the captured spectrum.

    Use the same rules as detect_twotone, including each positive test count
    as an upper bound on NFA. Source 2 limits the Gaussian kernel half-width to
    less than the frequency point count only if there is a searchable interior.
    Only grid geometry is needed: no IQ processing, scan or peak detection runs,
    and no detector stage is replaced.
    """
    _validated_criteria(inputs, params)


def detect_twotone(
    inputs: TwoToneInputs,
    params: TwoToneDetectorParams = _DEFAULT_PARAMS,
) -> TwoToneDetection:
    """Detect TwoTone starting points from one captured complex spectrum.

    ``inputs`` supplies native device values and evenly spaced GHz bins;
    ``params`` defaults to the four standard parameter groups. Invalid
    parameters raise ``ValueError``. Window errors name both point counts if
    an explicit width is below three points before shrinking. Invalid NFA
    errors give the test count; the upper bound applies only when it is positive.

    Reuses the latest compatible stages on inputs. Call order can change
    the amount of work, never the result. To reuse the stages for particular
    settings, run those settings last when comparing several configurations.

    Data limitations do not raise. Whitening leaves a zero-width IQ axis
    unscaled. A constant trace yields no points. Source 2 yields no points
    if its global Gaussian noise power is zero or no S floor can be estimated.
    If the median window shrinks below three points or no cells remain after excluding
    both frequency edges, the affected sources have zero tests and no points.
    """
    spectrum = inputs.spectrum
    criteria = _validated_criteria(inputs, params)
    grid, slope = criteria.grid, criteria.slope
    tests, threshold = criteria.source1
    tests2, threshold2 = criteria.source2
    with inputs.stage_cache.lock:
        front = _front_for(inputs, grid)
        stage1 = (
            _source1_for(inputs, front, params.source1, tests, threshold)
            if tests
            else None
        )
        scan = (
            _scan_for(
                inputs.stage_cache,
                front,
                slope,
                params.source2.clip,
                criteria.sigma_bins,
            )
            if tests
            else None
        )

    source1 = (
        stage1.detection
        if stage1 is not None
        else SourceDetection(
            threshold, math.nan, front.noise, tests, _empty_points(spectrum)
        )
    )
    premerge = merged = _empty_points(spectrum)
    if scan is None:
        prominence = noise = math.nan
        signal = np.full(spectrum.signals.shape, np.nan, dtype=np.float32)
        signal.setflags(write=False)
    else:
        candidates, prominence = _score_source2(
            scan, params.source2, grid.step_mhz, threshold2
        )
        noise, signal = scan.noise, scan.signal
        cells = np.array(
            [(row, col) for row, peaks in enumerate(candidates) for _, col in peaks],
            dtype=np.int64,
        ).reshape(-1, 2)
        premerge = _interior_points(spectrum, grid.sg, cells[:, 0], cells[:, 1])
        if stage1 is not None and candidates:
            merged = _merge_source2(spectrum, grid, stage1, candidates, params.merge)
    source2 = SourceDetection(threshold2, prominence, noise, tests2, merged)
    return TwoToneDetection(
        params,
        grid.sg,
        grid.median,
        grid.sg,
        slope,
        front.magnitude,
        signal,
        source1,
        source2,
        _combined_points(source1.points, source2.points),
        premerge,
    )
