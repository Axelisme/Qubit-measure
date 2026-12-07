"""N90 readout-chain statistics."""

from importlib.resources import files
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import TypeAdapter

type _Polynomials = tuple[tuple[tuple[tuple[int, ...], float], ...], ...]

# Verbatim N90.polys from the research export sets_subset_guard.json.
# A term is (indices, coefficient). Repeated indices encode powers. Coordinate
# 4 * segment + 2 * shot + iq uses zero-based indices and iq=0 for I, 1 for Q.
N90_POLYNOMIALS: Final[_Polynomials] = TypeAdapter[_Polynomials](
    _Polynomials
).validate_json(files(__package__).joinpath("_n90_polynomials.json").read_bytes())

_COORDINATES = 32
_MAX_DEGREE = 4
_CYCLE_BLOCK = 256

# Pad shorter monomials with the appended unit coordinate, then evaluate each
# distinct monomial only once per cycle.
_TERMS = tuple(term for polynomial in N90_POLYNOMIALS for term in polynomial)
_MONOMIALS, _TERM_TO_MONOMIAL = np.unique(
    np.array(
        [
            indices + (_COORDINATES,) * (_MAX_DEGREE - len(indices))
            for indices, _ in _TERMS
        ],
        dtype=np.intp,
    ),
    axis=0,
    return_inverse=True,
)
_COEFFICIENTS = np.array([coefficient for _, coefficient in _TERMS])
_POLYNOMIAL_STARTS = np.cumsum((0, *(len(p) for p in N90_POLYNOMIALS[:-1])))


def n90_sums(iq: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return float64 sums in N90 order, with shape `(..., 90)`.

    Pass floating-point IQ with shape `(..., cycles, 8, 2, 2)`. The final
    axes are segment and shot in time order, then I followed by Q. Leading
    batch axes (for example, waiting points) are preserved. Use IQ in the
    instrument's units; this function neither normalizes nor changes it.

    Sum successive results elementwise to combine rounds at the same
    points. Count the cycles in each round with `iq.shape[-4]`; to get
    means, divide the total sums by the total cycle count. Zero cycles
    contribute zero to every statistic. A shape that does not match
    `(..., cycles, 8, 2, 2)` raises ValueError. A non-floating dtype raises
    TypeError.
    """
    if iq.ndim < 4 or iq.shape[-3:] != (8, 2, 2):
        raise ValueError(f"Expected IQ shape (..., cycles, 8, 2, 2), got {iq.shape}.")
    if not np.issubdtype(iq.dtype, np.floating):
        raise TypeError(f"Expected floating-point IQ, got dtype {iq.dtype}.")
    batch_shape = iq.shape[:-4]
    result = np.empty((*batch_shape, len(N90_POLYNOMIALS)), dtype=np.float64)
    for point in np.ndindex(batch_shape):
        cycles = iq[point].reshape(iq.shape[-4], _COORDINATES)
        result[point] = _sum_point_cycles(cycles)
    return result


def _sum_point_cycles(cycles: NDArray[np.floating]) -> NDArray[np.float64]:
    monomial_sums = np.zeros(len(_MONOMIALS), dtype=np.float64)
    for start in range(0, len(cycles), _CYCLE_BLOCK):
        chunk = cycles[start : start + _CYCLE_BLOCK].astype(np.float64, copy=False)
        coordinates = np.pad(chunk, ((0, 0), (0, 1)), constant_values=1.0)
        values = coordinates[:, _MONOMIALS[:, 0]]
        for indices in _MONOMIALS[:, 1:].T:
            values *= coordinates[:, indices]
        monomial_sums += values.sum(axis=0)
    return np.add.reduceat(
        _COEFFICIENTS * monomial_sums[_TERM_TO_MONOMIAL], _POLYNOMIAL_STARTS
    )
