"""Find TwoTone resonance points in a device-by-frequency IQ spectrum.

Per-trace zero-phase AR(2) whitening reduces noise correlation along
frequency without adding phase delay. Quadratic Savitzky–Golay smoothing
stabilizes line shapes, then a truncated running median removes slow
baselines. Per-trace IQ whitening uses trimmed lagged differences to
equalize the noise axes and set the complex noise power to one. Neither
whitening step borrows estimates from neighboring traces, and there is no
further IQ offset subtraction. The resulting z stays complex until peak
scoring. A zero-width axis stays unscaled to avoid amplifying roundoff.
A constant trace contributes no points.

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
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from numbers import Integral
from threading import Lock, RLock

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from ._twotone_front import (
    IQAxes,
    smooth_iq,
    subtract_baseline,
    whiten_frequency,
    whiten_iq,
)
from ._twotone_source2 import (
    GAUSSIAN_RADIUS_SIGMAS,
    GaussianCells,
    ScanResult,
    ScoredPeak,
    gaussian_cells,
    gaussian_smooth,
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
    """Controls how candidates from both sources are merged.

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
    ``merge`` sets source-2 exclusion and spacing for the combined points.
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
    on NFA. ``points`` excludes frequency edges. The standalone detectors return
    candidates; ``TwoToneDetection.source1`` and ``.source2`` contain survivors.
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
class TwoToneSignal:
    """Shared signal processing result on the (device, frequency) input grid.

    ``sg_window_points`` and ``median_window_points`` are the effective odd
    widths in frequency bins. ``edge_points`` counts the bins excluded from
    peak detection at each frequency end. ``z_magnitude`` is the read-only
    magnitude of the final whitened and SG-smoothed signal, in noise units.
    It is NaN when the spectrum is too short for preprocessing.
    """

    sg_window_points: int
    median_window_points: int
    edge_points: int
    z_magnitude: NDArray[np.float32]


@dataclass(frozen=True)
class Source2Scan:
    """Source-2 coherent scan on the (device, frequency) input grid.

    ``smoothing_sigma_points`` is the applied Gaussian σ in frequency bins.
    ``max_slope_points`` is the scan limit in bins per trace. Read-only ``score``
    is the best-window score S in noise units. Interior bins without a winning
    window contain the estimated noise floor, or NaN if no floor is available.
    Excluded frequency edges are NaN. If the interior Gaussian noise power is
    zero, S is zero everywhere instead.
    """

    smoothing_sigma_points: float
    max_slope_points: int
    score: NDArray[np.float32]


@dataclass(frozen=True)
class TwoToneDetection:
    """Detector settings, stage results and merged points for one run.

    ``params`` is the requested settings. ``signal`` is the shared preprocessing
    result; ``scan`` is the coherent score before source-2 peak detection.
    ``source1`` and ``source2`` give the criteria and surviving points by source.
    ``source1_candidates`` and ``source2_candidates`` are the pre-merge point
    sets returned by ``detect_source1`` and ``detect_source2``, respectively.
    ``points`` combines the survivors, sorted by native device value, as paired
    native-device and GHz arrays.
    """

    params: TwoToneDetectorParams
    signal: TwoToneSignal
    scan: Source2Scan
    source1: SourceDetection
    source2: SourceDetection
    source1_candidates: SourcePoints
    source2_candidates: SourcePoints
    points: tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class _PeakCandidates:
    """All source-1 peaks, including those excluded from the published points."""

    trace: NDArray[np.int64]
    freq_index: NDArray[np.int64]
    left: NDArray[np.float64]
    right: NDArray[np.float64]
    widths: NDArray[np.float64]


@dataclass(frozen=True)
class _SignalGrid:
    step_mhz: float
    sg: int
    median: int


@dataclass(frozen=True)
class _ScanKey:
    grid: _SignalGrid
    slope: int
    sigma_bins: float
    clip: float


@dataclass(frozen=True)
class _Front:
    grid: _SignalGrid
    z: NDArray[np.complex64]
    signal: TwoToneSignal
    noise: float


@dataclass(frozen=True)
class _Source1Stage:
    heights: NDArray[np.float32]
    extents: NDArray[np.bool_]
    detection: SourceDetection


@dataclass(frozen=True)
class _ScanStage:
    scan: Source2Scan
    result: ScanResult | None


@dataclass(frozen=True)
class _Source2Stage:
    candidates: list[list[ScoredPeak]]
    detection: SourceDetection


@dataclass(frozen=True)
class _MergedStage:
    source1_points: SourcePoints
    source2_points: SourcePoints
    points: tuple[NDArray[np.float64], NDArray[np.float64]]


type _Source1Key = tuple[_SignalGrid, PeakSourceParams]
type _Source2Key = tuple[_ScanKey, PeakSourceParams, float]
type _GaussianKey = tuple[_SignalGrid, float]


@dataclass
class _Latest[K, V]:
    """Retain one result; the owner synchronizes access to all stage entries."""

    entry: tuple[K, V] | None = None

    def get(self, key: K, compute: Callable[[], V]) -> V:
        entry = self.entry
        if entry is None or entry[0] != key:
            entry = self.entry = (key, compute())
        return entry[1]


@dataclass
class _DetectorCache:
    """The latest stages of one immutable spectrum, updated under one lock."""

    # Full detection holds the lock across the public stage calls and merge.
    lock: RLock = field(default_factory=RLock)
    ar: _Latest[int, NDArray[np.complex64]] = field(default_factory=_Latest)
    sg: _Latest[_SignalGrid, IQAxes] = field(default_factory=_Latest)
    baseline: _Latest[_SignalGrid, IQAxes] = field(default_factory=_Latest)
    front: _Latest[_SignalGrid, _Front] = field(default_factory=_Latest)
    source1_peaks: _Latest[tuple[_SignalGrid, float, float | None], _PeakCandidates] = (
        field(default_factory=_Latest)
    )
    source1: _Latest[_Source1Key, _Source1Stage] = field(default_factory=_Latest)
    gaussian: _Latest[_GaussianKey, NDArray[np.complex128]] = field(
        default_factory=_Latest
    )
    gaussian_noise: _Latest[_GaussianKey, GaussianCells] = field(
        default_factory=_Latest
    )
    scan: _Latest[_ScanKey, _ScanStage] = field(default_factory=_Latest)
    source2: _Latest[_Source2Key, _Source2Stage] = field(default_factory=_Latest)
    merged: _Latest[tuple[_Source1Key, _Source2Key, MergeParams], _MergedStage] = field(
        default_factory=_Latest
    )
    # Geometry-only validation can run while a worker holds the stage lock.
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


def _validate_merge_options(merge: MergeParams) -> None:
    _require_nonnegative(merge.min_spacing_mhz, "merge min_spacing_mhz")
    extent = merge.extent_traces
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
        _require_positive(slope_mhz, "source2 max_slope_mhz_per_trace")
        return math.ceil(slope_mhz / step_mhz)
    rows, cols = spectrum.signals.shape
    return max(math.ceil(100.0 / step_mhz), math.ceil(8 * cols / rows))


def _source1_candidates(
    magnitude: NDArray[np.float32], threshold: float, prominence: float
) -> _PeakCandidates:
    traces, indices, left, right, widths = [], [], [], [], []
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
        widths.append(props["widths"])
    return _PeakCandidates(
        np.concatenate(traces),
        np.concatenate(indices).astype(np.int64, copy=False),
        np.concatenate(left),
        np.concatenate(right),
        np.concatenate(widths),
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


def _preprocess(inputs: TwoToneInputs, grid: _SignalGrid) -> _Front:
    cache = inputs.stage_cache
    signals = inputs.spectrum.signals
    usable = grid.sg >= 3 and grid.median >= 3
    if usable:
        ar = cache.ar.get(grid.median, lambda: whiten_frequency(signals, grid.median))
        sg = cache.sg.get(grid, lambda: smooth_iq(ar, grid.sg))
        baseline = cache.baseline.get(grid, lambda: subtract_baseline(sg, grid.median))
        z = whiten_iq(baseline, grid.median)
    else:
        z = np.full(signals.shape, np.nan, dtype=np.complex64)
    magnitude = np.abs(z)
    interior = magnitude[:, grid.sg : -grid.sg]
    noise = float(np.median(interior)) if usable and interior.size else math.nan
    magnitude.setflags(write=False)
    signal = TwoToneSignal(grid.sg, grid.median, grid.sg, magnitude)
    return _Front(grid, z, signal, noise)


def _signal_grid(inputs: TwoToneInputs, params: SignalProcessingParams) -> _SignalGrid:
    step = frequency_step_mhz(inputs)
    sg, median = _frequency_windows(inputs.spectrum, params, step)
    return _SignalGrid(step, sg, median)


def twotone_signal(
    inputs: TwoToneInputs, params: TwoToneDetectorParams
) -> TwoToneSignal:
    """Process a captured TwoTone spectrum without detecting any peaks.

    Use native device coordinates and evenly spaced GHz bins in ``inputs``.
    Read only ``params.signal`` and reuse compatible preprocessing on ``inputs``.
    Raise ValueError for invalid windows or frequency spacing. A spectrum too
    short for either filter returns NaN magnitudes on the input grid.
    """
    grid = _signal_grid(inputs, params.signal)
    with inputs.stage_cache.lock:
        return _front_for(inputs, grid).signal


def _front_for(inputs: TwoToneInputs, grid: _SignalGrid) -> _Front:
    """Return the final signal for this grid with the cache lock held."""
    return inputs.stage_cache.front.get(grid, lambda: _preprocess(inputs, grid))


def _interior_width(grid: _SignalGrid, columns: int) -> int:
    return max(0, columns - 2 * grid.sg) if grid.median >= 3 else 0


def _source1_criteria(
    grid: _SignalGrid, shape: tuple[int, int], peaks: PeakSourceParams
) -> tuple[float, float]:
    rows, columns = shape
    tests = float(rows * _interior_width(grid, columns))
    return tests, _threshold(peaks, tests, "source1")


def detect_source1(
    inputs: TwoToneInputs, params: TwoToneDetectorParams
) -> SourceDetection:
    """Find source-1 points and applied criteria on a captured TwoTone spectrum.

    Use native device coordinates and evenly spaced GHz bins in ``inputs``.
    Read only ``params.signal`` and ``params.source1``. Reuse compatible
    preprocessing and peaks; do not scan source 2 or merge the sources.
    Raise ValueError for invalid signal or source-1 settings. If there are no
    searchable frequency bins, return empty points and a zero test count.
    """
    grid = _signal_grid(inputs, params.signal)
    peaks = params.source1
    tests, threshold = _source1_criteria(grid, inputs.spectrum.signals.shape, peaks)
    cache = inputs.stage_cache
    with cache.lock:
        front = _front_for(inputs, grid)
        return cache.source1.get(
            (grid, peaks),
            lambda: _filter_source1(inputs, front, peaks, tests, threshold),
        ).detection


def _filter_source1(
    inputs: TwoToneInputs,
    front: _Front,
    peaks: PeakSourceParams,
    tests: float,
    threshold: float,
) -> _Source1Stage:
    magnitude = front.signal.z_magnitude
    if not tests:
        points = _empty_points(inputs.spectrum)
        return _Source1Stage(
            np.empty(0, dtype=np.float32),
            np.zeros(magnitude.shape, dtype=bool),
            SourceDetection(threshold, math.nan, front.noise, tests, points),
        )
    prominence = (
        threshold - front.noise if peaks.prominence is None else peaks.prominence
    )
    candidates = inputs.stage_cache.source1_peaks.get(
        (front.grid, peaks.nfa, peaks.prominence),
        lambda: _source1_candidates(magnitude, threshold, prominence),
    )
    wide = candidates.widths > peaks.max_fwhm_mhz / front.grid.step_mhz
    traces, cols = candidates.trace, candidates.freq_index
    edge = front.grid.sg
    keep = (cols >= edge) & (cols < magnitude.shape[1] - edge) & ~wide
    points = _source_points(inputs.spectrum, traces[keep], cols[keep])
    detection = SourceDetection(threshold, prominence, front.noise, tests, points)
    # Merge exclusions use even the source-1 candidates not emitted as points.
    extents = source1_extents(
        magnitude, traces, cols, (candidates.left, candidates.right), wide
    )
    return _Source1Stage(magnitude[points.trace, points.freq_index], extents, detection)


def _scan_key(
    inputs: TwoToneInputs, grid: _SignalGrid, source: Source2Params
) -> _ScanKey:
    spectrum = inputs.spectrum
    columns = spectrum.freqs.size
    _require_positive(source.clip, "source2 clip")
    slope = _slope_points(source, spectrum, grid.step_mhz)
    sigma = _smoothing_sigma_bins(
        source, grid.step_mhz, columns, has_interior=_interior_width(grid, columns) > 0
    )
    return _ScanKey(grid, slope, sigma, source.clip)


def twotone_source2_scan(
    inputs: TwoToneInputs, params: TwoToneDetectorParams
) -> Source2Scan:
    """Return source 2's coherent score grid without picking or merging peaks.

    Use native device coordinates and evenly spaced GHz bins in ``inputs``.
    Read ``params.signal`` and the smoothing, clip and slope options in
    ``params.source2``. Reuse compatible preprocessing and scan results.
    Invalid signal or scan options raise ValueError. If no frequency bins
    are searchable, return an all-NaN score grid.
    """
    key = _scan_key(inputs, _signal_grid(inputs, params.signal), params.source2)
    with inputs.stage_cache.lock:
        return _scan_for(inputs, key).scan


def _scan_for(inputs: TwoToneInputs, key: _ScanKey) -> _ScanStage:
    """Return the coherent scan for this key with the cache lock held."""
    return inputs.stage_cache.scan.get(key, lambda: _run_scan(inputs, key))


def _run_scan(inputs: TwoToneInputs, key: _ScanKey) -> _ScanStage:
    front = _front_for(inputs, key.grid)
    if not _interior_width(key.grid, front.z.shape[1]):
        score = np.full(front.z.shape, np.nan, dtype=np.float32)
        score.setflags(write=False)
        return _ScanStage(Source2Scan(key.sigma_bins, key.slope, score), None)
    cache = inputs.stage_cache
    gaussian_key = (key.grid, key.sigma_bins)
    g = cache.gaussian.get(
        gaussian_key, lambda: gaussian_smooth(front.z, key.sigma_bins)
    )
    gaussian = cache.gaussian_noise.get(
        gaussian_key, lambda: gaussian_cells(g, key.grid.sg)
    )
    result = scan_source2(gaussian, key.grid.sg, key.slope, key.clip)
    return _ScanStage(Source2Scan(key.sigma_bins, key.slope, result.signal), result)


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


def _source2_criteria(
    inputs: TwoToneInputs, key: _ScanKey, source: Source2Params
) -> tuple[float, float]:
    _require_nonnegative(source.min_cell_amplitude, "source2 min_cell_amplitude")
    columns = inputs.spectrum.freqs.size
    tests = (
        _scan_test_count(inputs, key.grid.sg, key.slope)
        if _interior_width(key.grid, columns)
        else 0.0
    )
    return tests, _threshold(source.peaks, tests, "source2")


def detect_source2(
    inputs: TwoToneInputs, params: TwoToneDetectorParams
) -> SourceDetection:
    """Find source-2 candidates and criteria before cross-source exclusion or spacing.

    Use native device coordinates and evenly spaced GHz bins in ``inputs``.
    Read only ``params.signal`` and ``params.source2``. Reuse compatible
    preprocessing, scan and peak scoring. Invalid settings raise ValueError.
    Only a peak with a winning window before position refinement can become
    a candidate. Return no points without searchable bins or an estimable
    scan noise floor.
    """
    source = params.source2
    key = _scan_key(inputs, _signal_grid(inputs, params.signal), source)
    tests, threshold = _source2_criteria(inputs, key, source)
    with inputs.stage_cache.lock:
        return inputs.stage_cache.source2.get(
            (key, source.peaks, source.min_cell_amplitude),
            lambda: _score_source2(inputs, key, source, tests, threshold),
        ).detection


def _score_source2(
    inputs: TwoToneInputs,
    key: _ScanKey,
    source: Source2Params,
    tests: float,
    threshold: float,
) -> _Source2Stage:
    scan = _scan_for(inputs, key).result
    spectrum = inputs.spectrum
    if scan is None:
        return _Source2Stage(
            [],
            SourceDetection(
                threshold, math.nan, math.nan, tests, _empty_points(spectrum)
            ),
        )
    peaks = source.peaks
    prominence = (
        threshold - scan.noise if peaks.prominence is None else peaks.prominence
    )
    candidates = (
        score_peaks(
            scan,
            threshold,
            prominence,
            peaks.max_fwhm_mhz / key.grid.step_mhz,
            source.min_cell_amplitude,
            key.grid.sg,
        )
        if math.isfinite(scan.noise) and scan.noise != 0
        else []
    )
    cells = np.array(
        [
            (row, col)
            for row, row_peaks in enumerate(candidates)
            for _, col in row_peaks
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    points = _source_points(spectrum, cells[:, 0], cells[:, 1])
    return _Source2Stage(
        candidates, SourceDetection(threshold, prominence, scan.noise, tests, points)
    )


def _combined_points(
    source1: SourcePoints, source2: SourcePoints
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    device = np.concatenate((source1.dev_values, source2.dev_values))
    freq = np.concatenate((source1.freqs, source2.freqs))
    order = np.argsort(device, kind="stable")
    return device[order], freq[order]


def _merge_for(inputs: TwoToneInputs, merge: MergeParams) -> _MergedStage:
    """Merge the just-computed sources with the cache lock still held."""
    cache = inputs.stage_cache
    first, second = cache.source1.entry, cache.source2.entry
    assert first is not None and second is not None
    first_key, source1 = first
    second_key, source2 = second
    grid, _ = first_key
    return cache.merged.get(
        (first_key, second_key, merge),
        lambda: _merge_sources(inputs.spectrum, grid, source1, source2, merge),
    )


def _has_spacing(col: int, kept: list[int], spacing_bins: float) -> bool:
    # Source-2 refinement can move multiple peaks onto the same frequency bin.
    return all(col != other and abs(col - other) >= spacing_bins for other in kept)


def _space_source1(
    spectrum: FluxPickInputs, stage: _Source1Stage, spacing_bins: float
) -> SourcePoints:
    points = stage.detection.points
    keep = np.zeros(points.trace.size, dtype=bool)
    kept_by_trace: dict[int, list[int]] = {}
    for index in np.argsort(-stage.heights, kind="stable"):
        trace, col = int(points.trace[index]), int(points.freq_index[index])
        kept = kept_by_trace.setdefault(trace, [])
        if _has_spacing(col, kept, spacing_bins):
            kept.append(col)
            keep[index] = True
    return _source_points(spectrum, points.trace[keep], points.freq_index[keep])


def _merge_sources(
    spectrum: FluxPickInputs,
    grid: _SignalGrid,
    source1: _Source1Stage,
    source2: _Source2Stage,
    merge: MergeParams,
) -> _MergedStage:
    spacing_bins = merge.min_spacing_mhz / grid.step_mhz
    first = _space_source1(spectrum, source1, spacing_bins)
    if not source2.candidates:
        second = source2.detection.points
        return _MergedStage(first, second, _combined_points(first, second))

    rows = source1.extents.shape[0]
    radius = min(merge.extent_traces, rows - 1)
    excluded = source1.extents
    if radius:
        excluded = maximum_filter1d(excluded, 2 * radius + 1, axis=0, mode="constant")

    kept_by_trace: list[list[int]] = [[] for _ in range(rows)]
    for trace, col in zip(first.trace, first.freq_index, strict=True):
        kept_by_trace[trace].append(int(col))

    traces, indices = [], []
    for trace, ranked in enumerate(source2.candidates):
        kept = kept_by_trace[trace]
        for _, col in ranked:
            if not excluded[trace, col] and _has_spacing(col, kept, spacing_bins):
                kept.append(col)
                traces.append(trace)
                indices.append(col)
    second = _source_points(
        spectrum,
        np.asarray(traces, dtype=np.int64),
        np.asarray(indices, dtype=np.int64),
    )
    return _MergedStage(first, second, _combined_points(first, second))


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
    grid = _signal_grid(inputs, params.signal)
    _source1_criteria(grid, inputs.spectrum.signals.shape, params.source1)
    _validate_merge_options(params.merge)
    key = _scan_key(inputs, grid, params.source2)
    _source2_criteria(inputs, key, params.source2)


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
    validate_twotone_params(inputs, params)
    with inputs.stage_cache.lock:
        signal = twotone_signal(inputs, params)
        source1 = detect_source1(inputs, params)
        scan = twotone_source2_scan(inputs, params)
        source2 = detect_source2(inputs, params)
        merged = _merge_for(inputs, params.merge)
    devs, freqs = merged.points
    return TwoToneDetection(
        params=params,
        signal=signal,
        scan=scan,
        source1=replace(source1, points=merged.source1_points),
        source2=replace(source2, points=merged.source2_points),
        source1_candidates=source1.points,
        source2_candidates=source2.points,
        # Keep the published combined arrays writable without modifying the cache.
        points=(devs.copy(), freqs.copy()),
    )
