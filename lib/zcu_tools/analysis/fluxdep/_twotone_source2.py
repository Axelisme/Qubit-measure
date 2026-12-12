"""Prepare source 2's IQ cells and locate peaks on its coherent score S.

Gaussian smoothing (σ = 2 bins) increases phase coherence for a narrow line.
A fixed clip at 3 noise units keeps isolated strong cells from spreading
through the smoothing kernel. The closed-form noise scale propagates the
SG autocorrelation and a linear
approximation to the running median, valid in the band interior. Tracewise
median power then corrects residual noise correlation. Known source-1 lines
are omitted from that estimate unless fewer than 200 bins would remain.

Cells without a qualifying scan window receive the noise floor f in S.
When the height threshold h is at or below f, a filled plateau can be picked;
the strength filter uses the longest window's cell count for these peaks.
Otherwise, peaks on S need both a high score and sufficient mean strength
per cell, so long, faint structures do not pass on length alone. Width is
measured at half prominence on S. A strong local maximum on unclipped
Gaussian magnitude is more accurate than the score peak, which can shift
under clipping. Weak peaks stay put rather than moving onto a noise spike.
At merge, a source-1 peak masks its estimated footprint and the same
frequencies on nearby traces. That prior includes wide peaks and frequency
edges, even if they cannot be emitted. On each trace, source-2 candidates
compete by score; surviving source-1 peaks also reserve their neighborhood.
See docs/discussions/2026-12-09-twotone-source2-pipeline.md and
2026-12-10-twotone-candidate-nfa.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, convolve1d, maximum_filter1d
from scipy.signal import find_peaks, savgol_coeffs

from ._twotone_scan import scan_windows
from ._twotone_windows import WINDOW_SIDES

_GAUSS_SIGMA = 2.0
_GAUSS_RADIUS = int(3 * _GAUSS_SIGMA)
_GAUSS_AXIS = np.arange(-_GAUSS_RADIUS, _GAUSS_RADIUS + 1, dtype=np.float64)
_GAUSS_ENVELOPE = np.exp(-0.5 * (_GAUSS_AXIS / _GAUSS_SIGMA) ** 2)
_GAUSS_WEIGHTS = _GAUSS_ENVELOPE / np.sqrt((_GAUSS_ENVELOPE**2).sum())
_PRE_SMOOTH_CLIP = 3.0
_MIN_TRACE_NOISE_BINS = 200
_REFINE_MIN = 3.0
_EXTENT_LEVEL = 0.7
_SIDES = np.array(WINDOW_SIDES, dtype=np.int64)


@dataclass(frozen=True)
class ScanResult:
    """Full-grid score (NaN at frequency edges), winning windows and refinement data."""

    signal: NDArray[np.float32]
    windows: NDArray[np.int8]
    unclipped: NDArray[np.float64]
    noise: float


def gauss_scale(sg_points: int, median_points: int) -> float:
    """Return the Gaussian noise scale for the given odd filter widths."""
    sg = savgol_coeffs(sg_points, polyorder=2)
    corr = np.correlate(sg, sg, mode="full")
    center = sg_points - 1
    rho = np.clip(corr / corr[center], -1.0, 1.0)
    g = _GAUSS_WEIGHTS
    offsets = np.arange(g.size) - np.arange(g.size)[:, None]
    cov = np.where(
        np.abs(offsets) <= center, rho[np.clip(center + offsets, 0, 2 * center)], 0.0
    )
    correction = float(2 * rho.sum() - np.arcsin(rho).sum()) / median_points
    numerator = float(g @ cov @ g) - float(g.sum() ** 2) * correction
    # The median approximation must give positive variance before and after smoothing.
    if correction >= 1 or numerator <= 0:
        raise ValueError(
            f"source2 gauss2 scale is undefined for SG {sg_points} and median "
            f"{median_points} points: the median window is too narrow relative to SG"
        )
    return math.sqrt(numerator / (1 - correction))


def source1_extents(
    magnitude: NDArray[np.float32],
    traces: NDArray[np.int64],
    peaks: NDArray[np.int64],
    half_height: tuple[NDArray[np.float64], NDArray[np.float64]],
    too_wide: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Model every peak's 0.7-sigma Lorentzian footprint, including edge/wide peaks."""
    extents = np.zeros(magnitude.shape, dtype=bool)
    cols = magnitude.shape[1]
    for row, peak, lo, hi, wide in zip(
        traces, peaks, *half_height, too_wide, strict=True
    ):
        if wide:
            left, right = max(0, math.floor(lo)), min(cols, math.ceil(hi) + 1)
            peak = np.int64(left + np.argmax(magnitude[row, left:right]))
        half_width = max(0.5, float(hi - lo) / 2)
        height = float(magnitude[row, peak])
        radius = half_width * math.sqrt(max(height / _EXTENT_LEVEL - 1, 0.0))
        extents[
            row, max(0, int(peak - radius) - 1) : min(cols, int(peak + radius) + 2)
        ] = True
    return extents


def _clip(z: NDArray[np.complex64], limit: float) -> NDArray[np.complex64]:
    return z * np.minimum(1.0, limit / np.maximum(np.abs(z), 1e-12))


def _gauss(z: NDArray[np.complex64]) -> NDArray[np.complex128]:
    re = convolve1d(z.real.astype(np.float64), _GAUSS_WEIGHTS, axis=1, mode="nearest")
    im = convolve1d(z.imag.astype(np.float64), _GAUSS_WEIGHTS, axis=1, mode="nearest")
    return np.asarray(re + 1j * im, dtype=np.complex128)


def _normalize_cells(
    g: NDArray[np.complex64], line_mask: NDArray[np.bool_], clip: float
) -> NDArray[np.complex64]:
    power = np.abs(g) ** 2
    medians = np.empty(g.shape[0], dtype=np.float32)
    for i, mask in enumerate(line_mask):
        background = power[i, ~mask]
        if background.size < _MIN_TRACE_NOISE_BINS:
            background = power[i]
        medians[i] = np.median(background)
    noise = medians / np.float32(math.log(2))
    if not np.all(noise > 0):
        rows = np.flatnonzero(~(noise > 0)).tolist()
        raise ValueError(
            f"source2 cannot normalize nonpositive Gaussian noise power in traces {rows}"
        )
    return _clip((g / np.sqrt(noise)[:, None]).astype(np.complex64), clip)


def scan_source2(
    z: NDArray[np.complex64],
    extents: NDArray[np.bool_],
    scale: float,
    edge: int,
    max_slope: int,
    clip: float,
) -> ScanResult:
    """Exclude line footprints padded by the Gaussian radius from noise estimates."""
    interior = slice(edge, -edge)
    line_mask = np.asarray(
        binary_dilation(extents, structure=np.ones((1, 2 * _GAUSS_RADIUS + 1), bool)),
        dtype=np.bool_,
    )
    cropped_mask = line_mask[:, interior]
    g = (_gauss(_clip(z, _PRE_SMOOTH_CLIP))[:, interior] / scale).astype(np.complex64)
    cells = _normalize_cells(g, cropped_mask, clip)
    scores, winners, noise = scan_windows(cells, cropped_mask, max_slope, edge)
    signal = np.full(z.shape, np.nan, dtype=np.float32)
    signal[:, interior] = scores
    signal.setflags(write=False)
    windows = np.full(z.shape, -1, dtype=np.int8)
    windows[:, interior] = winners
    return ScanResult(signal, windows, np.abs(_gauss(z)), noise)


# Tuples retain the ranking key even when a point moves away from the S peak.
ScoredPeak = tuple[float, int]


def score_peaks(
    scan: ScanResult,
    threshold: float,
    prominence: float,
    max_width: float,
    min_amplitude: float,
) -> list[list[ScoredPeak]]:
    """Return per-trace candidates (power, frequency bin) in strength order."""
    rows, cols = scan.signal.shape
    candidates: list[list[ScoredPeak]] = []
    for i, row in enumerate(scan.signal):
        # Zero padding gives peaks next to the excluded edge their reference valleys.
        score = np.nan_to_num(row, nan=0.0)
        peaks, props = find_peaks(
            score,
            height=threshold,
            prominence=prominence,
            width=(None, None),
            rel_height=0.5,
        )
        winning = scan.windows[i, peaks]
        windows = np.where(winning == -1, _SIDES.size**2 - 1, winning)
        # The strength rule uses window length clipped at the first and last trace.
        cells = (
            1
            + np.minimum(_SIDES[windows // 4], i)
            + np.minimum(_SIDES[windows % 4], rows - 1 - i)
        )
        keep = score[peaks] / np.sqrt(cells) >= min_amplitude
        keep &= props["widths"] <= max_width
        trace: list[ScoredPeak] = []
        unc = scan.unclipped[i]
        for k in np.flatnonzero(keep):
            left = max(0, math.floor(props["left_ips"][k]))
            right = min(cols, math.ceil(props["right_ips"][k]) + 1)
            peak = int(peaks[k])
            refined = left + int(np.argmax(unc[left:right]))
            trace.append(
                (
                    float(score[peak] ** 2),
                    refined if unc[refined] >= _REFINE_MIN else peak,
                )
            )
        candidates.append(sorted(trace, reverse=True))
    return candidates


def merge_peaks(
    candidates: list[list[ScoredPeak]],
    source1: tuple[NDArray[np.int64], NDArray[np.int64]],
    extents: NDArray[np.bool_],
    extent_traces: int,
    spacing_mhz: float,
    step_mhz: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Deduplicate source 2 by strength, then apply source-1 extent and spacing."""
    rows, _ = extents.shape
    radius = min(extent_traces, rows - 1)
    excluded = (
        np.asarray(
            maximum_filter1d(extents, 2 * radius + 1, axis=0, mode="constant"),
            dtype=bool,
        )
        if radius
        else extents
    )
    source1_on_trace: list[list[int]] = [[] for _ in range(rows)]
    for trace, col in zip(*source1, strict=True):
        source1_on_trace[trace].append(int(col))
    traces, indices = [], []
    for trace, row in enumerate(candidates):
        kept: list[int] = []
        for _, col in row:
            if any(col == q or abs(col - q) * step_mhz < spacing_mhz for q in kept):
                continue
            # Source-2 spacing is decided before source-1 exclusion, even if a
            # nearer and stronger candidate will itself be dropped by source 1.
            kept.append(col)
            if not excluded[trace, col] and all(
                abs(col - q) * step_mhz >= spacing_mhz for q in source1_on_trace[trace]
            ):
                traces.append(trace)
                indices.append(col)
    return np.array(traces, dtype=np.int64), np.array(indices, dtype=np.int64)
