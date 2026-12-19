"""Prepare source 2's IQ cells and locate peaks on its coherent score S.

Gaussian smoothing along frequency increases phase coherence for a narrow
line. Interior median power estimates one noise scale for the whole spectrum,
so signal-rich traces do not each lower their own scores. Clip after scaling
to limit the contribution of each cell to the coherent sum.

Cells without a qualifying scan window receive the noise floor f in S.
When the height threshold h is at or below f, a filled plateau can be picked;
the strength filter uses the longest window's cell count for these peaks.
Otherwise, peaks on S need both a high score and sufficient mean strength
per cell, so long, faint structures do not pass on length alone. Width is
measured at half prominence on S. A strong local maximum on unclipped
Gaussian magnitude in noise units is more accurate than the score peak,
which can shift under clipping. Weak peaks stay put rather than moving onto a noise spike.
At merge, a source-1 peak masks its estimated footprint and the same
frequencies on nearby traces. That prior includes wide peaks and frequency
edges, even if they cannot be emitted. On each trace, source-2 candidates
compete by score; surviving source-1 peaks also reserve their neighborhood.
See docs/discussions/2026-12-10-twotone-candidate-nfa.md for peak criteria.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve1d
from scipy.signal import find_peaks

from ._twotone_scan import scan_windows
from ._twotone_windows import WINDOW_SIDES

# Kernel support is limited to three standard deviations on either side.
GAUSSIAN_RADIUS_SIGMAS = 3
_REFINE_MIN = 3.0
_EXTENT_LEVEL = 0.7
_SIDES = np.array(WINDOW_SIDES, dtype=np.int64)


@dataclass(frozen=True)
class ScanResult:
    """Full-grid score, winning window indices and unclipped magnitude in noise units.

    S excludes frequency edges (NaN), except it is all zero when the interior
    Gaussian noise estimate vanishes. Unavailable window indices are -1.
    """

    signal: NDArray[np.float32]
    windows: NDArray[np.int8]
    unclipped: NDArray[np.float64]
    noise: float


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


def gaussian_smooth(
    z: NDArray[np.complex64], sigma_bins: float
) -> NDArray[np.complex128]:
    """Accumulate nearby complex samples along frequency with σ in bins."""
    radius = int(GAUSSIAN_RADIUS_SIGMAS * sigma_bins)
    if radius == 0:
        return z.astype(np.complex128)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / sigma_bins) ** 2)
    weights /= np.linalg.norm(weights)
    re = convolve1d(z.real.astype(np.float64), weights, axis=1, mode="nearest")
    im = convolve1d(z.imag.astype(np.float64), weights, axis=1, mode="nearest")
    return np.asarray(re + 1j * im, dtype=np.complex128)


@dataclass(frozen=True)
class GaussianCells:
    """Smoothed IQ, its global noise scale, and unclipped magnitude in noise units."""

    iq: NDArray[np.complex128]
    noise_scale: float
    magnitude: NDArray[np.float64]


def gaussian_cells(iq: NDArray[np.complex128], edge: int) -> GaussianCells:
    """Estimate a global noise scale from the interior and normalize |g|.

    ``edge`` bins at each frequency end are excluded from the estimate. A
    zero scale produces zero magnitude because noise units are undefined.
    """
    magnitude = np.abs(iq)
    scale = math.sqrt(float(np.median(magnitude[:, edge:-edge] ** 2)) / math.log(2.0))
    if scale == 0:
        magnitude.fill(0)
    else:
        magnitude /= scale
    return GaussianCells(iq, scale, magnitude)


def scan_source2(
    gaussian: GaussianCells, edge: int, max_slope: int, clip: float
) -> ScanResult:
    """Clip IQ in noise units and scan the interior for coherent windows.

    ``edge`` cuts both frequency ends; ``max_slope`` is in bins per trace.
    A zero Gaussian noise scale skips scanning and returns zero scores.
    """
    interior = slice(edge, -edge)
    magnitude = gaussian.magnitude
    signal = np.full(magnitude.shape, np.nan, dtype=np.float32)
    windows = np.full(magnitude.shape, -1, dtype=np.int8)
    if gaussian.noise_scale == 0:
        # A zero median cannot supply noise units. Do not scan isolated nonzero cells.
        signal.fill(0)
        noise = 0.0
    else:
        # Clip radially to preserve phase. Keep the full unclipped magnitude
        # for peak refinement, including bins next to each edge.
        cells = (gaussian.iq[:, interior] / gaussian.noise_scale) * (
            clip / np.maximum(magnitude[:, interior], clip)
        )
        scores, winners, noise = scan_windows(cells.astype(np.complex64), max_slope)
        signal[:, interior] = scores
        windows[:, interior] = winners
    signal.setflags(write=False)
    return ScanResult(signal, windows, magnitude, noise)


# Tuples retain the ranking key even when a point moves away from the S peak.
ScoredPeak = tuple[float, int]


def score_peaks(
    scan: ScanResult,
    threshold: float,
    prominence: float,
    max_width: float,
    min_amplitude: float,
    edge: int,
) -> list[list[ScoredPeak]]:
    """Return per-trace (power, frequency bin) candidates in descending strength.

    Require a winning window at the original peak. Exclude the first and
    last ``edge`` bins after refining peak positions.
    """
    rows, cols = scan.signal.shape
    candidates: list[list[ScoredPeak]] = []
    for i, row in enumerate(scan.signal):
        unc = scan.unclipped[i]
        if not unc.any():
            # Neighbors or the filled noise floor must not seed a silent trace.
            candidates.append([])
            continue
        # Zero padding gives peaks next to the excluded edge their reference valleys.
        score = np.nan_to_num(row, nan=0.0)
        peaks, props = find_peaks(
            score,
            height=threshold,
            prominence=prominence,
            width=(None, None),
            rel_height=0.5,
        )
        # Floor fills contribute to peak widths but cannot seed a peak.
        winning = scan.windows[i, peaks]
        eligible = np.flatnonzero((winning != -1) & (props["widths"] <= max_width))
        windows = winning[eligible]
        # The strength rule uses window length clipped at the first and last trace.
        cells = (
            1
            + np.minimum(_SIDES[windows // _SIDES.size], i)
            + np.minimum(_SIDES[windows % _SIDES.size], rows - 1 - i)
        )
        amplitudes = score[peaks[eligible]] / np.sqrt(cells)
        trace: list[ScoredPeak] = []
        for k in eligible[amplitudes >= min_amplitude]:
            left = max(0, math.floor(props["left_ips"][k]))
            right = min(cols, math.ceil(props["right_ips"][k]) + 1)
            peak = int(peaks[k])
            refined = left + int(np.argmax(unc[left:right]))
            col = refined if unc[refined] >= _REFINE_MIN else peak
            if edge <= col < cols - edge:
                trace.append((float(score[peak] ** 2), col))
        candidates.append(sorted(trace, reverse=True))
    return candidates
