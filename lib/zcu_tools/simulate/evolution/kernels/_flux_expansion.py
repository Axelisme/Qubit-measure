"""Shared continuous-flux Hamiltonian evaluation for adiabatic and ODE kernels."""

from typing import NamedTuple

import numpy as np
from numba import types
from numpy.typing import NDArray

from ...compilation import warmup_njit

TERM_KINDS = ("cos_2pi", "sin_2pi", "cos_pi", "sin_pi")


class PackedExpansion(NamedTuple):
    """Fixed-coordinate H/h in GHz, packed by each consuming kernel.

    static is the square constant matrix. matrices holds one same-size matrix
    per term. loops holds each term's waveform column; kinds indexes TERM_KINDS.
    Arrays are borrowed without mutation; their term order sets summation order.
    """

    static: NDArray[np.complex128]
    matrices: NDArray[np.complex128]
    loops: NDArray[np.int64]
    kinds: NDArray[np.int64]


_EXPANSION_STATIC = types.Array(types.complex128, 2, "C", readonly=True)
_EXPANSION_INDEX = types.Array(types.int64, 1, "C", readonly=True)
PACKED_EXPANSION_TYPE = types.NamedTuple(
    (
        _EXPANSION_STATIC,
        types.Array(types.complex128, 3, "C", readonly=True),
        _EXPANSION_INDEX,
        _EXPANSION_INDEX,
    ),
    PackedExpansion,
)
_ADIABATIC_EXPANSION_TYPE = types.NamedTuple(
    (
        _EXPANSION_STATIC,
        types.complex128[:, :, ::1],
        types.int64[::1],
        types.int64[::1],
    ),
    PackedExpansion,
)
FLUX_TIMES_TYPE = types.Array(types.float64, 1, "C", readonly=True)
FLUX_VALUES_TYPE = types.Array(types.float64, 2, "C", readonly=True)


@warmup_njit(
    "(_ADIABATIC_EXPANSION_TYPE, FLUX_TIMES_TYPE, FLUX_VALUES_TYPE, float64)",
    nogil=True,
)
def flux_hamiltonian(
    expansion: PackedExpansion,
    times: NDArray[np.float64],
    flux: NDArray[np.float64],
    time: float,
) -> NDArray[np.complex128]:
    """Return fixed-coordinate H/h in GHz at absolute time in ns.

    expansion contains aligned term arrays with valid kind codes and loop
    columns. times is a nonempty increasing sample axis in ns; flux has one
    row per sample and absolute reduced-flux columns. Interpolation is linear
    with endpoint hold. Inputs are borrowed, and the returned matrix is new.
    Packing and waveform validation belong to the consuming kernel.
    """
    h = np.empty_like(expansion.static)
    fill_flux_hamiltonian(expansion, times, flux, time, h)
    return h


@warmup_njit(
    "(PACKED_EXPANSION_TYPE, FLUX_TIMES_TYPE, FLUX_VALUES_TYPE, float64, complex128[:, ::1])",
    "(_ADIABATIC_EXPANSION_TYPE, FLUX_TIMES_TYPE, FLUX_VALUES_TYPE, float64, complex128[:, ::1])",
    nogil=True,
)
def fill_flux_hamiltonian(
    expansion: PackedExpansion,
    times: NDArray[np.float64],
    flux: NDArray[np.float64],
    time: float,
    h: NDArray[np.complex128],
) -> None:
    """Overwrite writable complex128 H with flux_hamiltonian summation order.

    Inputs follow flux_hamiltonian; h matches expansion.static.shape and belongs
    to this caller. No buffer is retained or shared between concurrent calls.
    """
    h[:] = expansion.static
    for term in range(len(expansion.loops)):
        loop = expansion.loops[term]
        value = np.interp(time, times, flux[:, loop])
        kind = expansion.kinds[term]
        angle = np.pi * value * (2 if kind < 2 else 1)
        coefficient = np.cos(angle) if kind % 2 == 0 else np.sin(angle)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                h[i, j] += coefficient * expansion.matrices[term, i, j]
