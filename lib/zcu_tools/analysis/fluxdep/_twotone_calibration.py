"""Calibrate source-2 window power against the spectrum's own IQ background.

For independent complex Gaussian noise, window power divided by its cell
count is exponential. The median of full, unweighted windows divided by ln 2
estimates its mean, κ, accounting for correlation and background structure.
Known lines are excluded as sample centers unless too little background
remains. Near fast slopes or long windows, sparse estimates are filled from
smaller slopes of the same sign, then smoothed along slope.
"""

from __future__ import annotations

import math

import numpy as np
from numba import get_num_threads, njit, prange
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d

from ._twotone_windows import WINDOW_SIDES

_BACKGROUND_SAMPLES = 8000
_MIN_SAMPLES = 400
_SMOOTH_SLOPES = 9
_MAX_SIDE = WINDOW_SIDES[-1]
_WINDOW_COUNT = len(WINDOW_SIDES) ** 2


@njit(cache=True, inline="always")
def _cumulative_side(
    iq: tuple[NDArray[np.float32], NDArray[np.float32]],
    cell: tuple[int, int],
    step: tuple[int, int],
    sums_r: NDArray[np.float32],
    sums_i: NDArray[np.float32],
) -> int:
    zr, zi = iq
    rows, cols = zr.shape
    row, col = cell
    dr, dc = step
    ar = np.float32(0)
    ai = np.float32(0)
    steps = 0
    for k in range(1, _MAX_SIDE + 1):
        r, c = row + dr * k, col + dc * k
        if r < 0 or r >= rows or c < 0 or c >= cols:
            break
        ar += zr[r, c]
        ai += zi[r, c]
        sums_r[k], sums_i[k] = ar, ai
        steps = k
    return steps


@njit(cache=True)
def _background_for_slope(
    iq: tuple[NDArray[np.float32], NDArray[np.float32]],
    sample_rows: NDArray[np.int64],
    sample_cols: NDArray[np.int64],
    slope: int,
    min_samples: int,
) -> NDArray[np.float32]:
    zr, zi = iq
    rows, cols = zr.shape
    values = np.empty((_WINDOW_COUNT, sample_rows.size), np.float32)
    counts = np.zeros(_WINDOW_COUNT, np.int64)
    before_r = np.empty(_MAX_SIDE + 1, np.float32)
    before_i = np.empty_like(before_r)
    after_r = np.empty_like(before_r)
    after_i = np.empty_like(before_r)
    pad = 2 * abs(slope)
    for p in range(sample_rows.size):
        row, col = sample_rows[p], sample_cols[p]
        # All full windows require at least two valid steps on either side.
        if row < 2 or row >= rows - 2 or col < pad or col >= cols - pad:
            continue
        before = _cumulative_side(iq, (row, col), (-1, -slope), before_r, before_i)
        after = _cumulative_side(iq, (row, col), (1, slope), after_r, after_i)
        for b, back in enumerate(WINDOW_SIDES):
            if back > before:
                break
            for f, forward in enumerate(WINDOW_SIDES):
                if forward > after:
                    break
                sr = zr[row, col] + before_r[back] + after_r[forward]
                si = zi[row, col] + before_i[back] + after_i[forward]
                w = b * len(WINDOW_SIDES) + f
                values[w, counts[w]] = (sr * sr + si * si) / np.float32(
                    1 + back + forward
                )
                counts[w] += 1
    medians = np.full(_WINDOW_COUNT, np.nan, np.float32)
    for w in range(_WINDOW_COUNT):
        if counts[w] >= min_samples:
            medians[w] = np.median(values[w, : counts[w]])
    return medians


@njit(cache=True)
def _background_chunk(
    iq: tuple[NDArray[np.float32], NDArray[np.float32]],
    samples: tuple[NDArray[np.int64], NDArray[np.int64]],
    medians: NDArray[np.float32],
    min_samples: int,
    chunk: tuple[int, int],
) -> None:
    start, stride = chunk
    sample_rows, sample_cols = samples
    num_slopes = medians.shape[0]
    max_slope = num_slopes // 2
    for q in range(np.int64(start), num_slopes, stride):
        medians[q] = _background_for_slope(
            iq, sample_rows, sample_cols, q - max_slope, min_samples
        )


@njit(cache=True, parallel=True)
def _background_medians(
    iq: tuple[NDArray[np.float32], NDArray[np.float32]],
    samples: tuple[NDArray[np.int64], NDArray[np.int64]],
    max_slope: int,
    min_samples: int,
    chunks: int,
) -> NDArray[np.float32]:
    medians = np.empty((2 * max_slope + 1, _WINDOW_COUNT), np.float32)
    # Interleave slopes: windows at shallow slopes are more expensive than at steep ones.
    for chunk in prange(chunks):
        _background_chunk(iq, samples, medians, min_samples, (chunk, chunks))
    return medians


def calibrate_windows(
    iq: tuple[NDArray[np.float32], NDArray[np.float32]],
    max_slope: int,
    excluded: NDArray[np.bool_],
) -> NDArray[np.float32]:
    """Return κ by slope and window, using sparse samples if the grid lacks 400.

    Prefer well-sampled medians when the zero-slope baseline has enough
    samples. Use the white-noise scale 1 where no positive estimate exists.
    """
    rows, cols = excluded.shape
    unmasked = ~excluded
    rng = np.random.default_rng(0)
    if unmasked.mean() >= 0.25:
        available = np.flatnonzero(unmasked)
        flat = rng.choice(
            available, size=min(_BACKGROUND_SAMPLES, available.size), replace=False
        )
    else:
        size = rows * cols
        flat = rng.choice(size, size=min(_BACKGROUND_SAMPLES, size), replace=False)
    # Sorting preserves the sample and medians while visiting windows in memory order.
    flat.sort()
    sampled_rows = flat // cols
    actual = int(np.count_nonzero((sampled_rows >= 2) & (sampled_rows < rows - 2)))
    if actual == 0:
        return np.ones((2 * max_slope + 1, _WINDOW_COUNT), dtype=np.float32)
    min_samples = _MIN_SAMPLES if actual >= _MIN_SAMPLES else 1
    chunks = min(2 * max_slope + 1, get_num_threads())
    medians = _background_medians(
        iq, (sampled_rows, flat % cols), max_slope, min_samples, chunks
    )
    kappa = np.where(medians > 0, medians / np.float32(math.log(2)), np.float32(np.nan))
    if not np.isfinite(kappa[max_slope, 0]):
        kappa[max_slope, 0] = 1.0
    for w in range(_WINDOW_COUNT):
        for sign in (1, -1):
            last = kappa[max_slope, w]
            for offset in range(max_slope + 1):
                q = max_slope + sign * offset
                if np.isfinite(kappa[q, w]):
                    last = kappa[q, w]
                else:
                    kappa[q, w] = last
    kappa = np.where(np.isfinite(kappa), kappa, kappa[:, :1])
    return np.asarray(
        uniform_filter1d(kappa, _SMOOTH_SLOPES, axis=0, mode="nearest"),
        dtype=np.float32,
    )
