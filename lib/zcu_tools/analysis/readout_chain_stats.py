"""Sufficient sums over read pairs and their adjacent pairs in a round."""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

READOUT_CHAIN_STATISTICS: Final = 49


@dataclass(frozen=True)
class ReadoutChainSums:
    """The 49 readout-chain sums of each wait point and their two term counts."""

    sums: NDArray[np.float64]
    """Shape (points, 49). Column k - 1 holds statistic k; NaN means unmeasured."""

    block_counts: NDArray[np.int64]
    """Shape (points,). Terms in the per-block sums (dimensions 1–4, 21–45)."""

    pair_counts: NDArray[np.int64]
    """Shape (points,). Terms in the adjacent-pair sums (dimensions 5–20, 46–49).

    Equals block_counts minus the number of completed rounds at that point.
    """


def readout_chain_round_sums(reads: NDArray[np.float64]) -> ReadoutChainSums:
    """Return one round's sums from reads of shape (points, cycles, 16, 2).

    Reads are in time order: within a cycle, reads 2b and 2b + 1 form block b.
    Each read holds I, Q in the caller's units. Pair the last block of a cycle
    with the first block of the next, but never pair across wait points.
    Other shapes, fewer than one cycle or nonfinite reads raise ValueError.
    """
    if reads.ndim != 4 or reads.shape[2:] != (16, 2) or reads.shape[1] == 0:
        raise ValueError(
            "Expected reads (points, cycles, 16, 2) with at least one cycle"
        )
    if not np.isfinite(reads).all():
        raise ValueError("Readout-chain reads must be finite")

    points, cycles = reads.shape[:2]
    sums = np.empty((points, READOUT_CHAIN_STATISTICS), dtype=np.float64)
    for point, row in zip(reads, sums, strict=True):
        _sum_point(point, row)
    blocks = np.full(points, 8 * cycles, dtype=np.int64)
    return ReadoutChainSums(sums, blocks, blocks - 1)


def _sum_point(reads: NDArray[np.float64], row: NDArray[np.float64]) -> None:
    # Flatten cycles before pairing so that adjacency includes cycle boundaries.
    shots = np.empty((reads.shape[0] * 8, 2), dtype=np.complex128)
    shots.real = reads[..., 0].reshape(-1, 2)
    shots.imag = reads[..., 1].reshape(-1, 2)
    first, second = shots.T
    mean = (first + second) * 0.5
    mean2 = mean * mean
    mean3 = mean2 * mean
    mean4 = mean2 * mean2
    first2, second2 = first * first, second * second

    # Slices are in storage order, with dimension k at index k - 1.
    row[:4] = (*_iq_sum(mean3), *_iq_sum(mean4))
    row[4:20] = _sum_transfer_table(mean[:-1], mean2[:-1], mean[1:], mean2[1:])
    row[20:36] = _sum_transfer_table(first, first2, second, second2)
    row[36:44] = (
        *_iq_sum(first),
        *_iq_sum(first2),
        *_iq_sum(second),
        *_iq_sum(second2),
    )
    difference = first - second
    row[44] = (difference.real**2 + difference.imag**2).sum()
    row[45:49] = _sum_products(mean[:-1], mean3[1:])


def _iq_sum(z: NDArray[np.complex128]) -> tuple[float, float]:
    total = z.sum()
    return float(total.real), float(total.imag)


def _sum_products(
    left: NDArray[np.complex128], right: NDArray[np.complex128]
) -> tuple[float, float, float, float]:
    return (*_iq_sum(left * right.conj()), *_iq_sum(left * right))


def _sum_transfer_table(
    left: NDArray[np.complex128],
    left2: NDArray[np.complex128],
    right: NDArray[np.complex128],
    right2: NDArray[np.complex128],
) -> tuple[float, ...]:
    return (
        *_sum_products(left, right),
        *_sum_products(left, right2),
        *_sum_products(left2, right),
        *_sum_products(left2, right2),
    )
