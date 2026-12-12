"""Count distinct coherent scan windows on the interior frequency grid."""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

WINDOW_SIDES = (2, 4, 7, 12)
MIN_CELLS = 5
_MAX_SIDE = WINDOW_SIDES[-1]


@njit(cache=True)
def _choices_by_room() -> NDArray[np.int64]:
    """Valid distinct windows for each amount of room before and after a cell."""
    choices = np.zeros((_MAX_SIDE + 1, _MAX_SIDE + 1), np.int64)
    for before in range(_MAX_SIDE + 1):
        for after in range(_MAX_SIDE + 1):
            prev_left = -1
            for length in WINDOW_SIDES:
                left = min(length, before)
                if left == prev_left:
                    break
                prev_left = left
                prev_right = -1
                for opposite in WINDOW_SIDES:
                    right = min(opposite, after)
                    if right == prev_right:
                        break
                    prev_right = right
                    if 1 + left + right >= MIN_CELLS:
                        choices[before, after] += 1
    return choices


@njit(cache=True)
def _column_room_histogram(columns: int, slope: int) -> NDArray[np.int64]:
    """Histogram of available steps to the left and right frequency edges."""
    hist = np.zeros((_MAX_SIDE + 1, _MAX_SIDE + 1), np.int64)
    if slope == 0:
        hist[_MAX_SIDE, _MAX_SIDE] = columns
    else:
        for col in range(columns):
            before = min(_MAX_SIDE, col // slope)
            after = min(_MAX_SIDE, (columns - 1 - col) // slope)
            hist[before, after] += 1
    return hist


@njit(cache=True)
def _count_for_slope(
    rows: int, room: NDArray[np.int64], choices: NDArray[np.int64]
) -> int:
    count = 0
    for trace in range(rows):
        rows_before = min(_MAX_SIDE, trace)
        rows_after = min(_MAX_SIDE, rows - 1 - trace)
        for cols_before in range(_MAX_SIDE + 1):
            for cols_after in range(_MAX_SIDE + 1):
                windows = choices[
                    min(rows_before, cols_before), min(rows_after, cols_after)
                ]
                count += room[cols_before, cols_after] * windows
    return count


@njit(cache=True, nogil=True)
def count_window_tests(rows: int, columns: int, max_slope: int) -> int:
    """Sum K_d for every cell using the scan's clipped, deduplicated windows.

    ``columns`` excludes both edge bands. A valid window spans at least
    MIN_CELLS consecutive traces and must fit along the frequency axis.
    Mirrored slopes contribute equal counts because the grid is rectangular.
    """
    choices = _choices_by_room()
    total = _count_for_slope(rows, _column_room_histogram(columns, 0), choices)
    limit = min(max_slope, (columns - 1) // (MIN_CELLS - 1))
    for slope in range(1, limit + 1):
        total += 2 * _count_for_slope(
            rows, _column_room_histogram(columns, slope), choices
        )
    return total
