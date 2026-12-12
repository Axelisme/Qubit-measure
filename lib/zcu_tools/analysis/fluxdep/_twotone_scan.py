"""Score coherent local lines using clipped, background-calibrated IQ cells.

Each candidate path is locally straight. The four neighbors of a cell
estimate a direction without counting the cell itself. If that estimate is
confident, a neighbor's contribution is weighted by the cube of its relative
power along the candidate slope. The target cell is never downweighted.

Before summing any long window, the direction-weighted central five cells
must have calibrated power at least 5. The center must also project above
that threshold onto the phase of the full window. The before/after window
lengths vary independently so they can stop at a bend or end of a line.
See docs/discussions/2026-12-10-twotone-direction-weighted-coherent-average.md.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import get_num_threads, njit, prange
from numpy.typing import NDArray

from ._twotone_calibration import calibrate_windows
from ._twotone_windows import MIN_CELLS, WINDOW_SIDES

_IQ = tuple[NDArray[np.float32], NDArray[np.float32]]
_CELL = tuple[int, int]
_MAX_SIDE = WINDOW_SIDES[-1]
_SIDE_COUNT = len(WINDOW_SIDES)
_WINDOW_COUNT = _SIDE_COUNT**2
_CENTER_FACTOR = np.float32(5)
_NOISE_CENTER_FACTOR = np.float32(2)
_NOISE_SAMPLES = 4000


class _ScanField(NamedTuple):
    iq: _IQ
    max_power: NDArray[np.float32]
    confident: NDArray[np.bool_]
    kappa: NDArray[np.float32]
    max_slope: int


class _Path(NamedTuple):
    row: int
    col: int
    slope: int
    before: int
    after: int


@njit(cache=True, inline="always")
def _neighbor_power(iq: _IQ, cell: _CELL, slope: int) -> np.float32:
    zr, zi = iq
    i, j = cell
    ar = (
        zr[i - 2, j - 2 * slope]
        + zr[i - 1, j - slope]
        + zr[i + 1, j + slope]
        + zr[i + 2, j + 2 * slope]
    )
    ai = (
        zi[i - 2, j - 2 * slope]
        + zi[i - 1, j - slope]
        + zi[i + 1, j + slope]
        + zi[i + 2, j + 2 * slope]
    )
    return (ar * ar + ai * ai) / np.float32(4)


@njit(cache=True)
def _direction_power_row(
    iq: _IQ, max_slope: int, power: NDArray[np.float32], i: int
) -> None:
    zr, zi = iq
    cols = zr.shape[1]
    for s in range(-max_slope, max_slope + 1):
        lo, hi = 2 * abs(s), cols - 2 * abs(s)
        if hi <= lo:
            continue
        a2r = zr[i - 2, lo - 2 * s : hi - 2 * s]
        a1r = zr[i - 1, lo - s : hi - s]
        b1r = zr[i + 1, lo + s : hi + s]
        b2r = zr[i + 2, lo + 2 * s : hi + 2 * s]
        a2i = zi[i - 2, lo - 2 * s : hi - 2 * s]
        a1i = zi[i - 1, lo - s : hi - s]
        b1i = zi[i + 1, lo + s : hi + s]
        b2i = zi[i + 2, lo + 2 * s : hi + 2 * s]
        out = power[i, lo:hi]
        # Contiguous paths let LLVM vectorize the per-slope comparison.
        for j in range(hi - lo):
            ar = a2r[j] + a1r[j] + b1r[j] + b2r[j]
            ai = a2i[j] + a1i[j] + b1i[j] + b2i[j]
            score = (ar * ar + ai * ai) / np.float32(4)
            out[j] = score if score > out[j] else out[j]


@njit(cache=True, parallel=True)
def _direction_power(iq: _IQ, max_slope: int) -> NDArray[np.float32]:
    rows, cols = iq[0].shape
    power = np.zeros((rows, cols), np.float32)
    for i in prange(2, rows - 2):
        _direction_power_row(iq, max_slope, power, i)
    return power


@njit(cache=True, inline="always")
def _weighted_value(
    field: _ScanField, cell: _CELL, s: int
) -> tuple[np.float32, np.float32]:
    zr, zi = field.iq
    i, j = cell
    if not field.confident[i, j]:
        return zr[i, j], zi[i, j]
    ratio = np.float32(0)
    if 0 <= j - 2 * s < zr.shape[1] and 0 <= j + 2 * s < zr.shape[1]:
        # Confident cells already have two neighbors on either side in trace.
        power = _neighbor_power(field.iq, cell, s)
        ratio = power / max(field.max_power[i, j], np.float32(1e-12))
    w = ratio * ratio * ratio
    return zr[i, j] * w, zi[i, j] * w


@njit(cache=True, inline="always")
def _frequency_step_limits(col: int, slope: int, cols: int) -> tuple[int, int]:
    if slope > 0:
        return col // slope, (cols - 1 - col) // slope
    if slope < 0:
        return (cols - 1 - col) // -slope, col // -slope
    return _MAX_SIDE, _MAX_SIDE


@njit(cache=True, inline="always")
def _side_sums(
    field: _ScanField,
    weighted: _IQ | None,
    path: _Path,
    step: int,
    sums: NDArray[np.float32],
) -> None:
    """Accumulate one side, using precomputed weights or computing on demand."""
    count = path.before if step == -1 else path.after
    ar = ai = 0.0
    k = 0
    for w, window in enumerate(WINDOW_SIDES):
        for offset in range(k + 1, min(window, count) + 1):
            r = path.row + step * offset
            c = path.col + step * offset * path.slope
            if weighted is None:
                vr, vi = _weighted_value(field, (r, c), path.slope)
            else:
                wr, wi = weighted
                vr, vi = wr[r, c], wi[r, c]
            ar += vr
            ai += vi
        k = min(window, count)
        sums[w, 0], sums[w, 1] = ar, ai


@njit(cache=True, inline="always")
def _best_window(
    path: _Path,
    center: tuple[np.float32, np.float32, np.float32],
    target: tuple[np.float32, np.float32],
    inv_kappa: NDArray[np.float32],
    before: NDArray[np.float32],
    after: NDArray[np.float32],
) -> tuple[np.float32, int]:
    inr, ini, threshold = center
    tr, ti = target
    best, window = np.float32(-np.inf), -1
    for b, back in enumerate(WINDOW_SIDES):
        if b > 0 and path.before <= WINDOW_SIDES[b - 1]:
            break
        br, bi = tr + before[b, 0], ti + before[b, 1]
        nc = 1 + min(back, path.before)
        for f, forward in enumerate(WINDOW_SIDES):
            if f > 0 and path.after <= WINDOW_SIDES[f - 1]:
                break
            count = nc + min(forward, path.after)
            r, i = br + after[f, 0], bi + after[f, 1]
            power = r * r + i * i
            dot = inr * r + ini * i
            w = b * _SIDE_COUNT + f
            score = power / np.float32(count) * inv_kappa[w]
            if (
                (count >= MIN_CELLS)
                & (power > 0)
                & (dot >= 0)
                & (dot * dot >= threshold * power)
                & (score > best)
            ):
                best, window = score, w
    return best, window


@njit(cache=True)
def _fill_center_row(iq: _IQ, weighted: _IQ, row: int, slope: int, center: _IQ) -> None:
    zr, zi = iq
    wr, wi = weighted
    ir, ii = center
    rows, cols = zr.shape
    ir[:] = zr[row]
    ii[:] = zi[row]
    for step in (-1, -2, 1, 2):
        r, shift = row + step, slope * step
        lo, hi = max(0, -shift), min(cols, cols - shift)
        if 0 <= r < rows and lo < hi:
            ir_window = ir[lo:hi]
            ii_window = ii[lo:hi]
            wr_window = wr[r, lo + shift : hi + shift]
            wi_window = wi[r, lo + shift : hi + shift]
            for j in range(hi - lo):
                ir_window[j] += wr_window[j]
                ii_window[j] += wi_window[j]


@njit(cache=True)
def _scan_slope(
    field: _ScanField,
    weighted: _IQ,
    slope: int,
    best: NDArray[np.float32],
    windows: NDArray[np.int8],
    slopes: NDArray[np.int32],
) -> None:
    zr, zi = field.iq
    rows, cols = zr.shape
    kappa = field.kappa[slope + field.max_slope]
    inv_kappa = np.float32(1) / kappa
    col_back = np.empty(cols, np.int64)
    col_forward = np.empty_like(col_back)
    bulk_threshold = np.empty(cols, np.float32)
    for j in range(cols):
        cb, cf = _frequency_step_limits(j, slope, cols)
        col_back[j], col_forward[j] = cb, cf
        bulk_threshold[j] = (
            _CENTER_FACTOR * np.float32(1 + min(2, cb) + min(2, cf)) * kappa[0]
        )
    before = np.empty((_SIDE_COUNT, 2), np.float32)
    after = np.empty_like(before)
    ir = np.empty(cols, np.float32)
    ii = np.empty_like(ir)
    thresholds = np.empty_like(bulk_threshold)
    passes = np.empty(cols, np.bool_)
    for i in range(rows):
        _fill_center_row(field.iq, weighted, i, slope, (ir, ii))
        if 2 <= i < rows - 2:
            thresholds = bulk_threshold
        else:
            thresholds = np.empty_like(bulk_threshold)
            for j in range(cols):
                kb, kf = min(i, col_back[j]), min(rows - 1 - i, col_forward[j])
                count = 1 + min(2, kb) + min(2, kf)
                thresholds[j] = _CENTER_FACTOR * np.float32(count) * kappa[0]
        for j in range(cols):
            passes[j] = ir[j] * ir[j] + ii[j] * ii[j] >= thresholds[j]
        for j in range(cols):
            if not passes[j]:
                continue
            kb, kf = min(i, col_back[j]), min(rows - 1 - i, col_forward[j])
            threshold = thresholds[j]
            path = _Path(i, j, slope, kb, kf)
            _side_sums(field, weighted, path, -1, before)
            _side_sums(field, weighted, path, 1, after)
            score, window = _best_window(
                path,
                (ir[j], ii[j], threshold),
                (zr[i, j], zi[i, j]),
                inv_kappa,
                before,
                after,
            )
            if score > best[i, j]:
                best[i, j], windows[i, j], slopes[i, j] = score, window, slope


@njit(cache=True, parallel=True)
def _scan_chunks(
    field: _ScanField,
    confident_indices: NDArray[np.int64],
    scores: NDArray[np.float32],
    windows: NDArray[np.int8],
    slopes: NDArray[np.int32],
) -> None:
    """Each worker scans interleaved slopes to share the cost of shallow slopes."""
    zr, zi = field.iq
    power, confident, kappa, max_slope = (
        field.max_power,
        field.confident,
        field.kappa,
        field.max_slope,
    )
    cols = zr.shape[1]
    chunks = scores.shape[0]
    for chunk in prange(chunks):
        # The Numba parallel wrapper cannot pass the nested tuple of IQ arrays.
        local = _ScanField((zr, zi), power, confident, kappa, max_slope)
        start = -max_slope + np.int64(chunk)
        wr, wi = zr.copy(), zi.copy()
        for slope in range(start, max_slope + 1, chunks):
            for flat in confident_indices:
                i, j = flat // cols, flat % cols
                wr[i, j], wi[i, j] = _weighted_value(local, (i, j), slope)
            _scan_slope(
                local, (wr, wi), slope, scores[chunk], windows[chunk], slopes[chunk]
            )


@njit(cache=True)
def _noise_cell(field: _ScanField, cell: _CELL) -> np.float32:
    zr, zi = field.iq
    rows, cols = zr.shape
    i, j = cell
    before = np.empty((_SIDE_COUNT, 2), np.float32)
    after = np.empty_like(before)
    best = np.float32(-np.inf)
    for slope in range(-field.max_slope, field.max_slope + 1):
        cb, cf = _frequency_step_limits(j, slope, cols)
        kb, kf = min(i, cb), min(rows - 1 - i, cf)
        ir, ii = zr[i, j], zi[i, j]
        for step in (-1, -2, 1, 2):
            if -kb <= step <= kf:
                ir += zr[i + step, j + slope * step]
                ii += zi[i + step, j + slope * step]
        kappa = field.kappa[slope + field.max_slope]
        count = 1 + min(2, kb) + min(2, kf)
        threshold = _NOISE_CENTER_FACTOR * np.float32(count) * kappa[0]
        if ir * ir + ii * ii < threshold:
            continue
        path = _Path(i, j, slope, kb, kf)
        _side_sums(field, None, path, -1, before)
        _side_sums(field, None, path, 1, after)
        score, _ = _best_window(
            path,
            (ir, ii, threshold),
            (zr[i, j], zi[i, j]),
            np.float32(1) / kappa,
            before,
            after,
        )
        best = max(best, score)
    return best


@njit(cache=True, parallel=True)
def _noise_sample(field: _ScanField, flat: NDArray[np.int64]) -> NDArray[np.float32]:
    zr, zi = field.iq
    power, confident, kappa, max_slope = (
        field.max_power,
        field.confident,
        field.kappa,
        field.max_slope,
    )
    cols = zr.shape[1]
    sample = np.empty(flat.size, np.float32)
    for p in prange(flat.size):
        # The Numba parallel wrapper cannot pass the nested tuple of IQ arrays.
        local = _ScanField((zr, zi), power, confident, kappa, max_slope)
        sample[p] = _noise_cell(local, (flat[p] // cols, flat[p] % cols))
    return sample


def _noise_floor(field: _ScanField) -> float:
    rows, cols = field.iq[0].shape
    count = min(_NOISE_SAMPLES, rows * cols)
    flat = np.random.default_rng(0).choice(rows * cols, size=count, replace=False)
    sample = _noise_sample(field, flat)
    positive = sample[np.isfinite(sample) & (sample > 0)]
    if not positive.size:
        return math.nan
    return float(np.median(np.sqrt(positive)))


def scan_windows(
    z: NDArray[np.complex64],
    exclude: NDArray[np.bool_],
    max_slope: int,
) -> tuple[NDArray[np.float32], NDArray[np.int8], float]:
    """Return interior sqrt(power), winning window indices and the noise floor.

    Cells without a qualifying window are filled with the noise floor and
    have window index -1. The floor is the median positive sqrt(power) from
    up to 4,000 sampled cells, using the looser unweighted center check.
    With no positive scores, the floor and unfilled cells are NaN.
    """
    iq = (np.ascontiguousarray(z.real), np.ascontiguousarray(z.imag))
    rows, cols = z.shape
    # Larger slopes can never fit a valid window, but the confidence threshold
    # still reflects the requested number of slopes.
    slope = min(max_slope, (cols - 1) // (MIN_CELLS - 1))
    kappa = calibrate_windows(iq, slope, exclude)
    power = _direction_power(iq, slope)
    confident = power > np.float32(math.log(1000 * (2 * max_slope + 1)))
    field = _ScanField(iq, power, confident, kappa, slope)
    noise = _noise_floor(field)
    chunks = min(get_num_threads(), 2 * slope + 1)
    scores = np.full((chunks, rows, cols), -np.inf, np.float32)
    windows = np.full((chunks, rows, cols), -1, np.int8)
    slopes = np.zeros((chunks, rows, cols), np.int32)
    _scan_chunks(field, np.flatnonzero(confident), scores, windows, slopes)
    best, win, winner_slope = scores[0], windows[0], slopes[0]
    for chunk in range(1, chunks):
        # Match ascending slope order when two windows score exactly the same.
        better = (scores[chunk] > best) | (
            (scores[chunk] == best) & (slopes[chunk] < winner_slope)
        )
        np.copyto(best, scores[chunk], where=better)
        np.copyto(win, windows[chunk], where=better)
        np.copyto(winner_slope, slopes[chunk], where=better)
    best[~np.isfinite(best)] = np.float32(noise * noise)
    return np.sqrt(best, out=best).copy(), win.copy(), noise
