"""Single-read transfer matrices weighted by raw IQ moments."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray

type _Number = np.float64 | np.complex128
type NumericArray = NDArray[_Number]

_SOURCES = np.array([0, 0, 1, 1, 2, 2])
_TARGETS = np.array([1, 2, 0, 2, 0, 1])


def _quadrature(order: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Gauss–Legendre nodes and weights mapped to [0, 1]."""
    nodes, weights = leggauss(order)
    return (nodes + 1.0) / 2.0, weights / 2.0


_SINGLE_TIME, _SINGLE_WEIGHT = _quadrature(32)
_DOUBLE_TIME, _DOUBLE_WEIGHT = _quadrature(12)
_LAST_TIME = np.repeat(_DOUBLE_TIME, _DOUBLE_TIME.size)
_FIRST_TIME = _LAST_TIME * np.tile(_DOUBLE_TIME, _DOUBLE_TIME.size)
_DOUBLE_AREA = np.outer(_DOUBLE_WEIGHT, _DOUBLE_WEIGHT).ravel() * _LAST_TIME

# Degree 8 suffices for a product of two degree-4 N90 terms. A common
# index space lets the mean and covariance share the same block patterns.
_POWERS = np.array([(i, d - i) for d in range(9) for i in range(d, -1, -1)])


def _off_diagonal(values: NumericArray) -> NumericArray:
    matrix = np.zeros((3, 3), dtype=values.dtype)
    matrix[_SOURCES, _TARGETS] = values
    return matrix


def _raw_gaussian(centers: NumericArray, sigma: _Number, degree: int) -> NumericArray:
    """Raw Gaussian moments through degree, for each node and IQ coordinate."""
    moments = [np.ones_like(centers), centers]
    for k in range(2, degree + 1):
        moments.append(centers * moments[-1] + (k - 1) * sigma**2 * moments[-2])
    return np.stack(moments[: degree + 1], axis=-1)


def _path_moments(
    mass: NumericArray, centers: NumericArray, sigma: _Number, degree: int
) -> NumericArray:
    """Integrate the IQ monomials of one jump path over quadrature nodes."""
    powers = _POWERS[: (degree + 1) * (degree + 2) // 2]
    raw = _raw_gaussian(centers, sigma, degree)
    return mass @ (raw[:, 0, powers[:, 0]] * raw[:, 1, powers[:, 1]])


def _jump_paths(
    centers: NumericArray, sigma: _Number, rates: NumericArray, source: int, degree: int
) -> NumericArray:
    """Sum the one- and two-jump moment transfers from one source state."""
    total = rates.sum(axis=1)
    out = np.zeros(((degree + 1) * (degree + 2) // 2, 3), dtype=rates.dtype)
    for mid in range(3):
        if mid == source:
            continue
        ends = 1.0 - _SINGLE_TIME
        mass = (
            rates[source, mid]
            * _SINGLE_WEIGHT
            * np.exp(-total[source] * _SINGLE_TIME - total[mid] * ends)
        )
        iq = _SINGLE_TIME[:, None] * centers[source] + ends[:, None] * centers[mid]
        out[:, mid] += _path_moments(mass, iq, sigma, degree)
        for dest in range(3):
            if dest == mid:
                continue
            durations = np.stack(
                (_FIRST_TIME, _LAST_TIME - _FIRST_TIME, 1.0 - _LAST_TIME), axis=1
            )
            states = [source, mid, dest]
            mass = (
                rates[source, mid]
                * rates[mid, dest]
                * _DOUBLE_AREA
                * np.exp(-(durations @ total[states]))
            )
            out[:, dest] += _path_moments(
                mass,
                np.asarray(durations @ centers[states], dtype=rates.dtype),
                sigma,
                degree,
            )
    return out


def emission_moments(readout: NumericArray, degree: int) -> NumericArray:
    """Moment × source × destination, including end-of-readout jumps.

    The readout integrates IQ along a path with zero, one or two jumps. IQ
    has independent Gaussian noise in I and Q. Normalize the path mass for
    each source because paths with more than two jumps are omitted.
    """
    centers = readout[:6].reshape(3, 2)
    rates = _off_diagonal(readout[8:14])
    post = _off_diagonal(readout[14:20])
    post += np.diag(1.0 - post.sum(axis=1))
    n_moments = (degree + 1) * (degree + 2) // 2
    moments = np.empty((n_moments, 3, 3), dtype=readout.dtype)
    for source, no_jump_mass in enumerate(np.exp(-rates.sum(axis=1))):
        row = _jump_paths(centers, readout[6], rates, source, degree)
        row[:, source] += _path_moments(
            np.array([no_jump_mass]),
            centers[source : source + 1],
            readout[7] if source == 2 else readout[6],
            degree,
        )
        moments[:, source, :] = row / row[0].sum()
    return np.asarray(moments @ post, dtype=readout.dtype)
