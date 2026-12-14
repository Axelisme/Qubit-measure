"""Frequency whitening, band-pass and IQ whitening for the TwoTone detector."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray
from scipy.signal import savgol_filter

type IQAxes = tuple[NDArray[np.float32], NDArray[np.float32]]


def whiten_frequency(
    signals: NDArray[np.complex128], median_window: int
) -> NDArray[np.complex64]:
    """Apply per-trace zero-phase AR(2) whitening with a lag in frequency bins."""
    raw = _whiten_frequency(signals.astype(np.complex64), median_window)
    # Zero constant rows before SG to avoid roundoff near the edges.
    raw[np.all(raw == raw[:, :1], axis=1)] = 0
    return raw


def smooth_iq(raw: NDArray[np.complex64], sg_window: int) -> IQAxes:
    """Smooth I and Q separately with a quadratic SG filter of odd bin width."""
    real = np.asarray(savgol_filter(raw.real, sg_window, 2, axis=-1), dtype=np.float32)
    imag = np.asarray(savgol_filter(raw.imag, sg_window, 2, axis=-1), dtype=np.float32)
    return real, imag


def subtract_baseline(smoothed: IQAxes, median_window: int) -> IQAxes:
    """Subtract the truncated running median on each IQ axis at odd bin width."""
    real, imag = smoothed
    return (
        np.ascontiguousarray(real - _truncated_median(real, median_window)),
        np.ascontiguousarray(imag - _truncated_median(imag, median_window)),
    )


def whiten_iq(residual: IQAxes, median_window: int) -> NDArray[np.complex64]:
    """Scale each trace's IQ noise ellipse using lagged differences in bins.

    Keep the IQ center fixed. An axis with no measurable width stays unscaled.
    """
    return _whiten(*residual, median_window)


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
def _trimmed_difference_power(
    real: NDArray[np.float32], imag: NDArray[np.float32], lag: int
) -> float:
    """Estimate lagged noise power without letting large jumps set the scale."""
    power = np.empty(real.size - lag, np.float64)
    for k in range(power.size):
        dr = np.float64(real[k + lag]) - real[k]
        di = np.float64(imag[k + lag]) - imag[k]
        power[k] = dr * dr + di * di
        if math.isnan(power[k]):
            return math.nan
    limit = 9.0 * np.median(power)
    return np.median(power[power <= limit])


@njit(cache=True, nogil=True, parallel=True)
def _frequency_ar2(
    real: NDArray[np.float32], imag: NDArray[np.float32], lag: int
) -> NDArray[np.float64]:
    """Fit per-trace Yule–Walker coefficients against the long-lag noise power."""
    coefficients = np.zeros((real.shape[0], 2), np.float64)
    for i in prange(real.shape[0]):
        r, q = real[i], imag[i]
        long_power = _trimmed_difference_power(r, q, lag)
        if long_power <= 0.0 or not math.isfinite(long_power):
            continue
        rho1 = 1.0 - _trimmed_difference_power(r, q, 1) / long_power
        rho2 = 1.0 - _trimmed_difference_power(r, q, 2) / long_power
        coefficients[i, 0] = rho1
        denom = 1.0 - rho1 * rho1
        if denom > 1e-12:
            phi1 = rho1 * (1.0 - rho2) / denom
            phi2 = (rho2 - rho1 * rho1) / denom
            # These inequalities put both roots of x² - phi1*x - phi2 inside
            # the unit circle. They also reject nonfinite coefficients.
            if abs(phi2) < 1.0 and abs(phi1) < 1.0 - phi2:
                coefficients[i, 0], coefficients[i, 1] = phi1, phi2
    return coefficients


def _whiten_frequency(raw: NDArray[np.complex64], lag: int) -> NDArray[np.complex64]:
    """Estimate correlation on detrended IQ and filter raw IQ without phase shift."""
    real = raw.real - _truncated_median(raw.real, lag)
    imag = raw.imag - _truncated_median(raw.imag, lag)
    coefficients = _frequency_ar2(real, imag, lag)
    # Skip identity rows, including those with no usable long-lag estimate.
    active = np.any(coefficients != 0.0, axis=1)
    if np.any(active):
        bins = raw.shape[1]
        pad = min(64, bins - 1)
        padded = np.pad(raw[active], ((0, 0), (pad, pad)), mode="reflect")
        fft_bins = padded.shape[1]
        delay = np.exp(-2j * np.pi * np.fft.rfftfreq(fft_bins))
        phi1, phi2 = coefficients[active].T
        response = np.abs(1.0 - phi1[:, None] * delay - phi2[:, None] * delay**2)
        # Separate real FFTs keep a silent axis exactly zero for IQ whitening.
        for original, extended in ((raw.real, padded.real), (raw.imag, padded.imag)):
            filtered = np.fft.irfft(np.fft.rfft(extended) * response, n=fft_bins)
            original[active] = filtered[:, pad : pad + bins]
    return raw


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


@njit(cache=True, nogil=True, parallel=True)
def _whiten(
    real: NDArray[np.float32], imag: NDArray[np.float32], lag: int
) -> NDArray[np.complex64]:
    out = np.empty(real.shape, np.complex64)
    for i in prange(real.shape[0]):
        transform = _noise_transform(real[i], imag[i], lag)
        row_real = real[i].astype(np.float64)
        row_imag = imag[i].astype(np.float64)
        white_real = row_real * transform[0, 0] + row_imag * transform[0, 1]
        white_imag = row_real * transform[1, 0] + row_imag * transform[1, 1]
        out[i] = white_real + 1j * white_imag
    return out
