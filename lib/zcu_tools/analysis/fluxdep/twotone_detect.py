"""Find TwoTone resonance points in a device-by-frequency IQ spectrum.

Quadratic Savitzky–Golay smoothing suppresses noise faster than a line; a
truncated running median removes baselines slower than a line without padding
the band edges. Per-trace whitening estimates the IQ noise ellipse from lagged
differences, assuming noise a median window apart is nearly uncorrelated.
The densest IQ neighborhood estimates the background E, assuming background
samples dominate a trace. A broad line can fill a trace and leave no samples
for the refinement; in that case E keeps its first neighborhood estimate.
The resulting z stays complex until peak scoring.
See docs/discussions/2026-12-08-twotone-line-signal-complex.md and
2026-12-08-twotone-coherent-average-spectrum.md for the IQ model and band-pass.

Source 1 scores per-trace peaks of |z|. Under the whitened Gaussian noise
model, |z| has tail exp(-height**2), so the expected number of false alarms
(NFA) sets the height across all searched cells. Prominence rejects small
bumps on broad structure, and width is measured at half the prominence.
See docs/discussions/2026-12-10-twotone-candidate-nfa.md for the test count.

Source 2 combines neighboring IQ samples along locally straight lines.
The NFA union bound counts distinct clipped windows across cells and slopes.
Background calibration fits the power scale from full windows, away from
strong source-1 peaks. See docs/discussions/2026-12-09-twotone-source2-pipeline.md
and 2026-12-10-twotone-direction-weighted-coherent-average.md for those models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral
from threading import Lock

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from ._twotone_calibration import validate_calibration_size
from ._twotone_front import whiten_twotone
from ._twotone_source2 import (
    ScanResult,
    gauss_scale,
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

    ``sg_window_mhz`` smooths over five bins by default (None); at least three
    bins are required. ``median_window_mhz`` subtracts slower baselines and
    sets the whitening lag. Its default (None) is max(50 MHz, 5% of the
    frequency span). A large median window is shrunk to at most half a trace.
    The resulting median window must also contain at least three bins.
    """

    sg_window_mhz: float | None = None
    median_window_mhz: float | None = None


@dataclass(frozen=True)
class PeakSourceParams:
    """Peak acceptance for either source, validated by ``detect_twotone``.

    ``nfa`` defaults to one expected false alarm per spectrum and must be
    positive and at most the source's test count. ``prominence`` is a minimum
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
    100 MHz/trace and eight times the diagonal slope). ``clip`` caps the
    amplitude of each contributing cell (positive, default 3 noise units).
    """

    peaks: PeakSourceParams = PeakSourceParams()
    min_cell_amplitude: float = 1.5
    max_slope_mhz_per_trace: float | None = None
    clip: float = 3.0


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
    or the noise floor of S for source 2. ``tests`` counts searched cells
    (source 1) or distinct windows (source 2) and is the upper bound on NFA.
    ``points`` excludes frequency edges and, for source 2, points lost in merging.
    """

    threshold: float
    prominence: float
    noise_level: float
    tests: float
    points: SourcePoints


@dataclass(frozen=True)
class TwoToneDetection:
    """Detector settings, spectra and points for one run.

    ``params`` is the requested settings. ``sg_window_points`` and
    ``median_window_points`` are the actual odd widths in frequency bins;
    ``edge_points`` is the number of excluded bins at each frequency end.
    ``max_slope_points`` is the scan limit in frequency bins per trace.
    ``z_magnitude`` and ``source2_signal`` are |z| and S in noise units on the
    input grid (device, frequency); S is NaN at the frequency edges.
    ``source1`` and ``source2`` give the criteria and points by source;
    ``points`` combines the sources, sorted by native device value, as a pair
    of arrays (native device values, GHz).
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
class _Front:
    grid: _SignalGrid
    z: NDArray[np.complex64]
    magnitude: NDArray[np.float32]
    noise: float
    gauss_scale: float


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
    result: ScanResult


@dataclass
class _DetectorCache:
    """The latest stages of one immutable spectrum, updated under one lock."""

    lock: Lock = field(default_factory=Lock)
    front: _Front | None = None
    source1: _Source1Stage | None = None
    scan: _ScanStage | None = None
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


def _window_points(mhz: float, step_mhz: float, upper: int, name: str) -> int:
    """Round a MHz window to an odd bin count, up to a saturation bound."""
    if not math.isfinite(mhz):
        raise ValueError(f"{name} window must be finite")
    bins = max(0.0, min(mhz / step_mhz, upper))
    odd = 2 * (round(bins) // 2) + 1
    if odd < 3:
        raise ValueError(f"{name} window must be at least 3 points")
    return odd


def _frequency_windows(
    spectrum: FluxPickInputs, signal: SignalProcessingParams, step_mhz: float
) -> tuple[int, int]:
    sg = (
        5
        if signal.sg_window_mhz is None
        else _window_points(signal.sg_window_mhz, step_mhz, spectrum.freqs.size, "SG")
    )
    width_mhz = signal.median_window_mhz
    if width_mhz is None:
        width_mhz = max(50.0, 0.05 * float(np.ptp(spectrum.freqs * 1000.0)))
    half = spectrum.freqs.size // 2
    max_median = 2 * ((half - 1) // 2) + 1
    return sg, _window_points(width_mhz, step_mhz, max_median, "median")


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _require_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _threshold(peaks: PeakSourceParams, tests: float, source: str) -> float:
    if not 0 < peaks.nfa <= tests:
        raise ValueError(
            f"{source} nfa must be > 0 and at most the test count ({tests:.0f})"
        )
    if peaks.prominence is not None:
        _require_nonnegative(peaks.prominence, f"{source} prominence")
    _require_positive(peaks.max_fwhm_mhz, f"{source} max_fwhm_mhz")
    # Separate logs avoid overflowing 1 / nfa for a tiny positive NFA.
    return math.sqrt(math.log(tests) - math.log(peaks.nfa))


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


def _front_for(inputs: TwoToneInputs, grid: _SignalGrid) -> _Front:
    """Reuse the front end for the same grid; caller holds the cache lock."""
    cache = inputs.stage_cache
    front = cache.front
    if front is None or front.grid != grid:
        scale = gauss_scale(grid.sg, grid.median)
        z = whiten_twotone(inputs.spectrum.signals, grid.sg, grid.median)
        magnitude = np.abs(z)
        noise = float(np.median(magnitude[:, grid.sg : -grid.sg]))
        magnitude.setflags(write=False)
        front = cache.front = _Front(grid, z, magnitude, noise, scale)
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
    # Keep all candidates available for the source-2 exclusion regions.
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
    inputs.stage_cache.scan = None
    return stage


def _scan_for(
    cache: _DetectorCache,
    front: _Front,
    source1: _Source1Stage,
    slope: int,
    clip: float,
) -> ScanResult:
    """Reuse the scan until any of its inputs change; caller holds the lock."""
    stage = cache.scan
    if stage is None or stage.slope != slope or stage.clip != clip:
        scan = scan_source2(
            front.z, source1.extents, front.gauss_scale, front.grid.sg, slope, clip
        )
        stage = cache.scan = _ScanStage(slope, clip, scan)
    return stage.result


def _scan_test_count(inputs: TwoToneInputs, edge: int, slope: int) -> float:
    """Count tests once for each scan geometry; caller holds the cache lock."""
    cache = inputs.stage_cache
    record = cache.scan_tests
    if record is not None and record[:2] == (edge, slope):
        return record[2]
    rows, cols = inputs.spectrum.signals.shape
    count = float(count_window_tests(rows, cols - 2 * edge, slope))
    cache.scan_tests = (edge, slope, count)
    return count


def _source2_detection(
    spectrum: FluxPickInputs,
    params: TwoToneDetectorParams,
    grid: _SignalGrid,
    source1: _Source1Stage,
    scan: ScanResult,
    criterion: tuple[float, float],
) -> SourceDetection:
    tests, threshold = criterion
    peaks = params.source2.peaks
    prominence = (
        threshold - scan.noise if peaks.prominence is None else peaks.prominence
    )
    candidates = score_peaks(
        scan,
        threshold,
        prominence,
        peaks.max_fwhm_mhz / grid.step_mhz,
        params.source2.min_cell_amplitude,
    )
    original = source1.candidates
    narrow = ~original.wide
    traces, indices = merge_peaks(
        candidates,
        (original.trace[narrow], original.freq_index[narrow]),
        source1.extents,
        params.merge.extent_traces,
        params.merge.min_spacing_mhz,
        grid.step_mhz,
    )
    interior = (indices >= grid.sg) & (indices < spectrum.freqs.size - grid.sg)
    points = _source_points(spectrum, traces[interior], indices[interior])
    return SourceDetection(threshold, prominence, scan.noise, tests, points)


def _combined_points(
    source1: SourcePoints, source2: SourcePoints
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    device = np.concatenate((source1.dev_values, source2.dev_values))
    freq = np.concatenate((source1.freqs, source2.freqs))
    order = np.argsort(device, kind="stable")
    return device[order], freq[order]


def detect_twotone(
    inputs: TwoToneInputs,
    params: TwoToneDetectorParams = _DEFAULT_PARAMS,
) -> TwoToneDetection:
    """Detect TwoTone starting points from one captured complex spectrum.

    ``inputs`` supplies native device values and evenly spaced GHz bins;
    ``params`` defaults to the four standard parameter groups. Invalid
    parameters raise ``ValueError``. Invalid NFA errors give the spectrum's
    test count, which is also the maximum NFA. Both principal axes of the
    band-passed IQ noise need nonzero width. A degenerate trace raises
    ``ValueError`` naming the trace and axis. Source 2 needs at least 400
    sampled background windows of five cells at slope zero, and at least
    one positive background score. Before masking and sampling, a grid of
    R traces and C frequency bins supplies (R - 4) × (C - 2 × edge) eligible
    windows if both factors are positive. The median window also needs to
    give a positive Gaussian noise variance relative to the SG window.
    Failed background or Gaussian-scale estimates raise ``ValueError``.
    """
    spectrum = inputs.spectrum
    n_traces, n_freq = spectrum.signals.shape
    step_mhz = abs(float(np.median(np.diff(spectrum.freqs * 1000.0))))
    _require_positive(step_mhz, "frequency spacing")
    sg, median = _frequency_windows(spectrum, params.signal, step_mhz)
    validate_calibration_size(n_traces, n_freq, sg)
    tests = float(n_traces * (n_freq - 2 * sg))
    threshold = _threshold(params.source1, tests, "source1")
    _validate_scan_options(params)
    slope = _slope_points(params.source2, spectrum, step_mhz)
    grid = _SignalGrid(step_mhz, sg, median)
    with inputs.stage_cache.lock:
        tests2 = _scan_test_count(inputs, sg, slope)
        threshold2 = _threshold(params.source2.peaks, tests2, "source2")
        front = _front_for(inputs, grid)
        source1 = _source1_for(inputs, front, params.source1, tests, threshold)
        scan = _scan_for(inputs.stage_cache, front, source1, slope, params.source2.clip)

    source2 = _source2_detection(
        spectrum, params, grid, source1, scan, (tests2, threshold2)
    )
    return TwoToneDetection(
        params,
        sg,
        median,
        sg,
        slope,
        front.magnitude,
        scan.signal,
        source1.detection,
        source2,
        _combined_points(source1.detection.points, source2.points),
    )
