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
    Leave any principal axis with no measurable width unscaled. Constant
    traces return zero, without Savitzky–Golay roundoff at the edges.
    """
    raw = signals.astype(np.complex64)
    raw[np.all(raw == raw[:, :1], axis=1)] = 0
    real = np.asarray(savgol_filter(raw.real, sg_window, 2, axis=-1), dtype=np.float32)
    imag = np.asarray(savgol_filter(raw.imag, sg_window, 2, axis=-1), dtype=np.float32)
    real = np.ascontiguousarray(real - _truncated_median(real, median_window))
    imag = np.ascontiguousarray(imag - _truncated_median(imag, median_window))
    return _whiten(real, imag, median_window)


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


@njit(cache=True)
def _truncated_median_row(
    a: NDArray[np.float32], out: NDArray[np.float32], i: int, window: int
) -> None:
    """Maintain a sorted window of only in-range samples across one row."""
    bins = a.shape[1]
    half = window // 2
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


@njit(cache=True, nogil=True, parallel=True)
def _truncated_median(a: NDArray[np.float32], window: int) -> NDArray[np.float32]:
    out = np.empty_like(a)
    for i in prange(a.shape[0]):
        _truncated_median_row(a, out, i, window)
    return out


@njit(cache=True)
def _principal_axis(
    real: NDArray[np.float64], imag: NDArray[np.float64]
) -> tuple[float, float]:
    """Return the major axis of the centered 2×2 scatter matrix."""
    sum_real = sum_imag = 0.0
    for k in range(real.size):
        sum_real += real[k]
        sum_imag += imag[k]
    mean_real = sum_real / real.size
    mean_imag = sum_imag / real.size
    rr = ri = ii = 0.0
    for k in range(real.size):
        r, i = real[k] - mean_real, imag[k] - mean_imag
        rr += r * r
        ri += r * i
        ii += i * i
    # Normalizing by the sample count does not change the axes. Use the
    # larger diagonal as the pivot to avoid subtracting nearly equal values.
    half_gap = (rr - ii) * 0.5
    pivot = abs(half_gap) + math.hypot(half_gap, ri)
    if pivot == 0.0:
        return 1.0, 0.0  # Isotropic: keep the I/Q axes as eigh does.
    norm = math.hypot(pivot, ri)
    if half_gap >= 0.0:
        return pivot / norm, ri / norm
    return ri / norm, pivot / norm


@njit(cache=True)
def _projected_width(
    real: NDArray[np.float64], imag: NDArray[np.float64], axis: tuple[float, float]
) -> float:
    """Return the MAD-based width along an axis, or one for a silent axis."""
    ar, ai = axis
    projected = np.empty(real.size, np.float64)
    for k in range(real.size):
        projected[k] = real[k] * ar + imag[k] * ai
    center = np.median(projected)
    for k in range(real.size):
        projected[k] = abs(projected[k] - center)
    # The sqrt(2) from lag differences cancels the sqrt(2) that puts
    # the two-axis noise power at one. Never amplify roundoff on a silent axis.
    width = 1.4826 * np.median(projected)
    return width if width > 0.0 and math.isfinite(width) else 1.0


@njit(cache=True)
def _noise_transform(
    real: NDArray[np.float32], imag: NDArray[np.float32], lag: int
) -> NDArray[np.float64]:
    """Fit robust widths of lag differences; use unit width if undefined."""
    size = real.size - lag
    vr = np.empty(size, np.float64)
    vi = np.empty(size, np.float64)
    abs_v = np.empty(size, np.float64)
    for k in range(size):
        r, i = real[k + lag] - real[k], imag[k + lag] - imag[k]
        vr[k], vi[k] = r, i
        abs_v[k] = np.float32(math.hypot(r, i))
    # Rayleigh median for E|v|^2 = 1, with a 3-scale cut to omit large jumps.
    limit = np.float32(3) * (np.float32(np.median(abs_v)) / np.float32(0.8326))
    count = 0
    for k in range(size):
        if abs_v[k] <= limit:
            vr[count], vi[count] = vr[k], vi[k]
            count += 1
    rr = ii = 1.0
    ri = 0.0
    if count >= 2:
        vr, vi = vr[:count], vi[:count]
        ar, ai = _principal_axis(vr, vi)
        minor = _projected_width(vr, vi, (-ai, ar))
        major = _projected_width(vr, vi, (ar, ai))
        # Sum the two unit-axis projectors, scaled by inverse noise width.
        rr = ai * ai / minor + ar * ar / major
        ri = -ai * ar / minor + ar * ai / major
        ii = ar * ar / minor + ai * ai / major
    transform = np.empty((2, 2), np.float64)
    transform[0, 0], transform[0, 1] = rr, ri
    transform[1, 0], transform[1, 1] = ri, ii
    return transform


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


@njit(cache=True)
def _whiten_row(
    real: NDArray[np.float32],
    imag: NDArray[np.float32],
    lag: int,
    out: NDArray[np.complex64],
    i: int,
) -> None:
    transform = _noise_transform(real[i], imag[i], lag)
    row_real = real[i].astype(np.float64)
    row_imag = imag[i].astype(np.float64)
    white_real = row_real * transform[0, 0] + row_imag * transform[0, 1]
    white_imag = row_real * transform[1, 0] + row_imag * transform[1, 1]
    center_real, center_imag = _background(white_real, white_imag)
    out[i] = (white_real - center_real) + 1j * (white_imag - center_imag)


@njit(cache=True, nogil=True, parallel=True)
def _whiten(
    real: NDArray[np.float32], imag: NDArray[np.float32], lag: int
) -> NDArray[np.complex64]:
    out = np.empty(real.shape, np.complex64)
    for i in prange(real.shape[0]):
        _whiten_row(real, imag, lag, out, i)
    return out
