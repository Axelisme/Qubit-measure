"""Shared complex envelope identity and interpolation for Python and numba."""

from hashlib import sha256
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..compilation import warmup_njit


def envelope_identity(
    kind: Literal["constant", "sampled"],
    samples: NDArray[np.complex128],
    times: NDArray[np.float64],
) -> str:
    """Hash a validated envelope or an aligned slice with pulse-local times.

    Return the same SHA256 hex digest for identical contents on either byte
    order. The caller supplies empty vectors for a constant envelope.
    """
    digest = sha256(kind.encode("ascii"))
    digest.update(samples.astype("<c16", copy=False).tobytes())
    digest.update(times.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


@warmup_njit(
    "(float64, float64[::1], complex128[::1])",
    "(float64, Array(float64, 1, 'C', readonly=True), "
    "Array(complex128, 1, 'C', readonly=True))",
    nogil=True,
)
def sample_value(
    local_ns: float,
    sample_ns: NDArray[np.float64],
    samples: NDArray[np.complex128],
) -> complex:
    """Evaluate one pulse-local time using linear real/imaginary interpolation.

    Empty samples denote the unity envelope. Otherwise sample_ns and samples
    are aligned vectors with increasing times beginning at zero. The first and
    last samples are held outside the grid. Callers own finite/nonnegative
    time validation and pulse support; this routine performs no validation.
    """
    if len(samples) == 0:
        return 1 + 0j
    return complex(
        np.interp(local_ns, sample_ns, samples.real),
        np.interp(local_ns, sample_ns, samples.imag),
    )


@warmup_njit(
    "(float64[::1], Array(float64, 1, 'C', readonly=True), "
    "Array(complex128, 1, 'C', readonly=True))",
    "(float64[:, ::1], Array(float64, 1, 'C', readonly=True), "
    "Array(complex128, 1, 'C', readonly=True))",
    nogil=True,
)
def sample_values(
    local_ns: NDArray[np.float64],
    sample_ns: NDArray[np.float64],
    samples: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Evaluate an array of pulse-local ns, preserving its shape.

    Inputs follow sample_value's preconditions; an empty grid denotes unity.
    The returned complex128 array is owned by the caller.
    """
    times = local_ns.ravel()
    result = np.empty(times.size, dtype=np.complex128)
    for index in range(times.size):
        result[index] = sample_value(times[index], sample_ns, samples)
    return result.reshape(local_ns.shape)
