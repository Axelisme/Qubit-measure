"""Sufficient sums over read pairs and their adjacent pairs in a round."""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray


def _product_labels(left: str, right: str) -> tuple[str, ...]:
    return (
        f"Re({left}*conj({right}))",
        f"Im({left}*conj({right}))",
        f"Re({left}*{right})",
        f"Im({left}*{right})",
    )


def _transfer_labels(left: str, right: str) -> tuple[str, ...]:
    return (
        *_product_labels(left, right),
        *_product_labels(left, f"{right}^2"),
        *_product_labels(f"{left}^2", right),
        *_product_labels(f"{left}^2", f"{right}^2"),
    )


# Column order of ReadoutChainSums.sums: a and b are the reads of one block,
# m is their mean, and n is the mean of the next block in the same round.
READOUT_CHAIN_LABELS: Final = (
    "Re(m^3)",
    "Im(m^3)",
    "Re(m^4)",
    "Im(m^4)",
    *_transfer_labels("m", "n"),
    *_transfer_labels("a", "b"),
    "Re(a)",
    "Im(a)",
    "Re(a^2)",
    "Im(a^2)",
    "Re(b)",
    "Im(b)",
    "Re(b^2)",
    "Im(b^2)",
    "abs(a-b)^2",
    *_product_labels("m", "n^3"),
)
READOUT_CHAIN_STATISTICS: Final = len(READOUT_CHAIN_LABELS)


@dataclass(frozen=True)
class ReadoutChainSums:
    """Sum layout for each wait point, using one-based statistic numbers.

    Write a, b for the first and second complex IQ reads of a block and
    m = (a + b) / 2 for their mean. For adjacent blocks let m' be the next mean.
    Each complex sum occupies two columns (real, imaginary). Within each
    four-column product entry P(x, y), the order is Re(x*conj(y)),
    Im(x*conj(y)), Re(x*y), Im(x*y), each summed over the indicated terms.

    - 1–2: m**3; 3–4: m**4.
    - 5–8: P(m, m'); 9–12: P(m, m'**2); 13–16: P(m**2, m');
      17–20: P(m**2, m'**2). These use adjacent blocks within a round.
    - 21–24: P(a, b); 25–28: P(a, b**2); 29–32: P(a**2, b);
      33–36: P(a**2, b**2). These use reads within each block.
    - 37–38: a; 39–40: a**2; 41–42: b; 43–44: b**2; 45: abs(a - b)**2.
    - 46–49: P(m, m'**3), again over adjacent blocks within a round.
    """

    sums: NDArray[np.float64]
    """Shape (points, 49). Column k - 1 holds statistic k; NaN means unmeasured."""

    block_counts: NDArray[np.int64]
    """Shape (points,). Terms in the per-block sums (dimensions 1–4, 21–45)."""

    pair_counts: NDArray[np.int64]
    """Shape (points,). Terms in the adjacent-pair sums (dimensions 5–20, 46–49).

    Equals block_counts minus the number of completed rounds at that point.
    """


def complex_statistic(rows: NDArray[np.float64], index: int) -> NDArray[np.complex128]:
    """Combine real and imaginary columns at zero-based indices index and index + 1."""
    return rows[..., index] + 1j * rows[..., index + 1]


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
