"""Band-pass, IQ whitening and background estimation for the TwoTone detector."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray
from scipy.signal import savgol_filter

_BACKGROUND_RADIUS = 2.0
_EXCLUDE_RADIUS = 3


def whiten_twotone(
    signals: NDArray[np.complex128], sg_window: int, median_window: int
) -> NDArray[np.complex64]:
    """Return complex z for device-major IQ using odd windows in frequency bins.

    Smooth I and Q separately (quadratic SG), subtract a truncated running
    median, whiten each trace with the median-window lag, then subtract E.
    Raise ValueError with row indices if either IQ noise axis has no width.
    """
    raw = signals.astype(np.complex64)
    real = np.asarray(savgol_filter(raw.real, sg_window, 2, axis=-1), dtype=np.float32)
    imag = np.asarray(savgol_filter(raw.imag, sg_window, 2, axis=-1), dtype=np.float32)
    real = np.ascontiguousarray(real - _truncated_median(real, median_window))
    imag = np.ascontiguousarray(imag - _truncated_median(imag, median_window))
    z, invalid_axes = _whiten(real, imag, median_window)
    if invalid_axes.any():
        minor = np.flatnonzero(invalid_axes[:, 0]).tolist()
        major = np.flatnonzero(invalid_axes[:, 1]).tolist()
        raise ValueError(
            "Band-passed noise must have width on both IQ axes (use complex IQ, not amplitude or real-only input). "
            f"Degenerate principal axes, by trace index: minor {minor}, major {major}"
        )
    return z


@njit(cache=True, inline="always")
def _lower_bound(buf: NDArray[np.float32], length: int, value: np.float32) -> int:
    lo, hi = 0, length
    while lo < hi:
        mid = (lo + hi) // 2
        if buf[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _insert_sorted(buf: NDArray[np.float32], length: int, value: np.float32) -> None:
    pos = _lower_bound(buf, length, value)
    for j in range(length, pos, -1):
        buf[j] = buf[j - 1]
    buf[pos] = value


@njit(cache=True)
def _remove_sorted(buf: NDArray[np.float32], length: int, value: np.float32) -> None:
    pos = _lower_bound(buf, length, value)
    for j in range(pos, length - 1):
        buf[j] = buf[j + 1]


@njit(cache=True, nogil=True, parallel=True)
def _truncated_median(a: NDArray[np.float32], window: int) -> NDArray[np.float32]:
    """Maintain a sorted window of only in-range samples across each row."""
    rows, bins = a.shape
    half = window // 2
    out = np.empty_like(a)
    for i in prange(rows):
        buf = np.empty(window, np.float32)
        length = half + 1
        buf[:length] = np.sort(a[i, :length])
        for j in range(bins):
            middle = buf[length // 2]
            if length % 2 == 0:
                middle = (buf[length // 2 - 1] + middle) * np.float32(0.5)
            out[i, j] = middle
            if j >= half:
                _remove_sorted(buf, length, a[i, j - half])
                length -= 1
            if j + half + 1 < bins:
                _insert_sorted(buf, length, a[i, j + half + 1])
                length += 1
    return out


@njit(cache=True)
def _noise_transform(
    real: NDArray[np.float32], imag: NDArray[np.float32], lag: int
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Fit robust widths of lag differences; report unidentifiable axes."""
    vr = real[lag:] - real[:-lag]
    vi = imag[lag:] - imag[:-lag]
    abs_v = np.empty(len(vr), np.float64)
    for k in range(len(vr)):
        abs_v[k] = np.float32(math.hypot(vr[k], vi[k]))
    # Rayleigh median for E|v|^2 = 1, with a 3-scale cut to omit large jumps.
    limit = np.float32(3) * (np.float32(np.median(abs_v)) / np.float32(0.8326))
    keep = abs_v <= limit
    deltas = np.empty((2, int(keep.sum())), np.float64)
    deltas[0] = vr[keep]
    deltas[1] = vi[keep]
    transform = np.zeros((2, 2), np.float64)
    invalid = np.ones(2, np.bool_)
    if deltas.shape[1] < 2:
        return transform, invalid
    _, axes = np.linalg.eigh(np.cov(deltas))
    for k in range(2):
        direction = axes[:, k]
        projected = deltas[0] * direction[0] + deltas[1] * direction[1]
        width = 1.4826 * np.median(np.abs(projected - np.median(projected)))
        if width > 0.0 and math.isfinite(width):
            # The sqrt(2) from lag differences cancels the sqrt(2) that puts
            # the two-axis noise power at one.
            transform += np.outer(direction, direction) / width
            invalid[k] = False
    return transform, invalid


@njit(cache=True)
def _densest_neighborhood(
    real: NDArray[np.float64], imag: NDArray[np.float64]
) -> tuple[float, float]:
    """Mean within two noise units of the densest sampled IQ point."""
    radius_squared = _BACKGROUND_RADIUS**2
    best_count = 0
    winner = 0
    for j in range(0, real.size, max(1, real.size // 100)):
        count = 0
        for k in range(real.size):
            dr = real[k] - real[j]
            di = imag[k] - imag[j]
            count += dr * dr + di * di <= radius_squared
        if count > best_count:
            best_count, winner = count, j
    sum_real = sum_imag = 0.0
    for k in range(real.size):
        dr = real[k] - real[winner]
        di = imag[k] - imag[winner]
        if dr * dr + di * di <= radius_squared:
            sum_real += real[k]
            sum_imag += imag[k]
    return sum_real / best_count, sum_imag / best_count


@njit(cache=True)
def _background(
    real: NDArray[np.float64], imag: NDArray[np.float64]
) -> tuple[float, float]:
    """Refine the IQ center once outside strong samples and their neighbors."""
    center_real, center_imag = _densest_neighborhood(real, imag)
    far = np.hypot(real - center_real, imag - center_imag) > _BACKGROUND_RADIUS
    count = 0
    sum_real = sum_imag = 0.0
    for j in range(real.size):
        if not np.any(far[max(0, j - _EXCLUDE_RADIUS) : j + _EXCLUDE_RADIUS + 1]):
            sum_real += real[j]
            sum_imag += imag[j]
            count += 1
    if count == 0:
        return center_real, center_imag
    return sum_real / count, sum_imag / count


@njit(cache=True, nogil=True, parallel=True)
def _whiten(
    real: NDArray[np.float32], imag: NDArray[np.float32], lag: int
) -> tuple[NDArray[np.complex64], NDArray[np.bool_]]:
    out = np.empty(real.shape, np.complex64)
    invalid_axes = np.zeros((real.shape[0], 2), np.bool_)
    for i in prange(real.shape[0]):
        transform, invalid = _noise_transform(real[i], imag[i], lag)
        if invalid.any():
            invalid_axes[i] = invalid
            continue
        row_real = real[i].astype(np.float64)
        row_imag = imag[i].astype(np.float64)
        white_real = row_real * transform[0, 0] + row_imag * transform[0, 1]
        white_imag = row_real * transform[1, 0] + row_imag * transform[1, 1]
        center_real, center_imag = _background(white_real, white_imag)
        out[i] = (white_real - center_real) + 1j * (white_imag - center_imag)
    return out, invalid_axes
