"""Score database scale grids without materializing a candidate-by-point tensor."""

import numpy as np
from numba import njit, prange

from ._search_score import FREQ_TOLERANCE, direction_matches, line_net_score, point_gain

_LOG_SCALE_STEP = np.log(1.004)


@njit(cache=True, nogil=True)
def interpolation_weights(fluxs, grid):
    """Map unfolded flux onto endpoints and fractions of a sorted period grid."""
    folded = np.clip(np.mod(fluxs, 1.0), grid[0], grid[-1])
    left = np.clip(np.searchsorted(grid, folded, side="right") - 1, 0, grid.size - 2)
    return left, (folded - grid[left]) / (grid[left + 1] - grid[left])


@njit(cache=True, nogil=True, inline="always")
def _grid_edge(scales, scale, include):
    """Find the first grid index at or past scale (strictly past if excluded)."""
    if scale < scales[0]:
        return 0
    if scale > scales[-1]:
        return scales.size
    # The geometric grid gives a direct index in the inner loop without searchsorted.
    i = min(scales.size - 1, int(np.log(scale / scales[0]) / _LOG_SCALE_STEP))
    # Compare with the stored cells to resolve roundoff at an exact grid value.
    while i and (scale < scales[i - 1] or (include and scale == scales[i - 1])):
        i -= 1
    while i < scales.size and (
        scale > scales[i] or (not include and scale == scales[i])
    ):
        i += 1
    return i


@njit(cache=True, nogil=True, inline="always")
def _cells(scales, line, low, high, include_low):
    """Half-open scale-grid index range whose line lies in the given window."""
    linear, offset = line
    if linear == 0.0:
        inside = (low < offset or (include_low and low == offset)) and offset <= high
        return (0, scales.size) if inside else (0, 0)
    a, b = (low - offset) / linear, (high - offset) / linear
    if linear > 0.0:
        if b < scales[0] or a > scales[-1]:
            return 0, 0
        return _grid_edge(scales, a, include_low), _grid_edge(scales, b, False)
    if a < scales[0] or b > scales[-1]:
        return 0, 0
    return _grid_edge(scales, b, True), _grid_edge(scales, a, not include_low)


@njit(cache=True, nogil=True)
def _best_scale(energies, gradients, scales, transitions, projection, points):
    pairs, coeffs, offsets = transitions
    left, fraction = projection
    observed, slopes, weights, lows, highs, means, variances = points
    n_scales, n_lines = scales.size, pairs.shape[0]
    gain = np.zeros((n_scales, n_lines))
    count = np.zeros((n_scales, n_lines), dtype=np.int64)
    # Chance contributions are constant within each interval. Add only at its
    # ends, then take a prefix sum to recover the moments at each scale.
    means_delta = np.zeros((n_scales + 1, n_lines))
    vars_delta = np.zeros_like(means_delta)
    closest = np.full(n_scales, FREQ_TOLERANCE)
    assigned = np.empty(n_scales, dtype=np.int64)
    for i in range(observed.size):
        first, last = n_scales, 0
        j, w = left[i], fraction[i]
        value = (1 - w) * energies[j] + w * energies[j + 1]
        slope = (1 - w) * gradients[j] + w * gradients[j + 1]
        for k in range(n_lines):
            a, b = pairs[k]
            linear = coeffs[k] * (value[b] - value[a])
            derivative = coeffs[k] * (slope[b] - slope[a])
            offset = offsets[k]
            for sign in (1.0, -1.0):
                line = sign * linear, sign * offset
                chance_low = max(0.0, lows[i])
                # Zero belongs to the positive branch only.
                start, stop = _cells(
                    scales, line, chance_low, highs[i], sign > 0 or chance_low > 0
                )
                if start < stop:
                    means_delta[start, k] += means[i]
                    means_delta[stop, k] -= means[i]
                    vars_delta[start, k] += variances[i]
                    vars_delta[stop, k] -= variances[i]
                match_low = max(0.0, observed[i] - FREQ_TOLERANCE)
                start, stop = _cells(
                    scales,
                    line,
                    match_low,
                    observed[i] + FREQ_TOLERANCE,
                    sign > 0 or match_low > 0,
                )
                for cell in range(start, stop):
                    scale = scales[cell]
                    distance = abs(observed[i] - abs(scale * linear + offset))
                    if distance < closest[cell] and direction_matches(
                        slopes[i], sign * scale * derivative
                    ):
                        closest[cell], assigned[cell] = distance, k
                        first, last = min(first, cell), max(last, cell + 1)
        for cell in range(first, last):
            if closest[cell] < FREQ_TOLERANCE:
                k = assigned[cell]
                gain[cell, k] += point_gain(weights[i], closest[cell])
                count[cell, k] += 1
                closest[cell] = FREQ_TOLERANCE
    return _best_grid_score(scales, gain, count, means_delta, vars_delta)


@njit(cache=True, nogil=True)
def _best_grid_score(scales, gain, count, means_delta, vars_delta):
    means = np.zeros(gain.shape[1])
    variances = np.zeros_like(means)
    best_score, best_scale = -1.0, scales[0]
    for cell, scale in enumerate(scales):
        score = 0.0
        for k in range(gain.shape[1]):
            means[k] += means_delta[cell, k]
            variances[k] += vars_delta[cell, k]
            score += line_net_score(
                gain[cell, k], count[cell, k], means[k], variances[k]
            )
        if score > best_score:
            best_score, best_scale = score, scale
    return best_score, best_scale


@njit(cache=True, nogil=True, parallel=True)
def scan_batch(database, intervals, transitions, projection, points):
    """Return the best (score, scale) per HDF5 entry in one feasible batch."""
    energies, gradients = database
    result = np.empty((energies.shape[0], 2))
    for i in prange(energies.shape[0]):
        low, high = intervals[i]
        size = int(np.log(high / low) / _LOG_SCALE_STEP) + 1
        scales = low * np.exp(_LOG_SCALE_STEP * np.arange(size))
        result[i, 0], result[i, 1] = _best_scale(
            energies[i], gradients[i], scales, transitions, projection, points
        )
    return result
