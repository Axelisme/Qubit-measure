"""Shared Padé polynomial for scaled Hilbert-space exponentials."""

import numpy as np
from numba.extending import register_jitable
from numpy.typing import NDArray


@register_jitable
def pade7(
    matrix: NDArray[np.complex128], identity: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Evaluate the [7/7] approximant on scaled square matrices.

    Supply one matching identity matrix. NumPy also accepts a leading batch
    axis. The caller owns scaling and squaring; singular solves raise LinAlgError.
    """
    square = matrix @ matrix
    fourth = square @ square
    sixth = fourth @ square
    odd = matrix @ (8648640.0 * identity + 277200.0 * square + 1512.0 * fourth + sixth)
    even = 17297280.0 * identity + 1995840.0 * square + 25200.0 * fourth + 56.0 * sixth
    # Squaring needs a stable C layout even when solve returns Fortran order.
    return np.ascontiguousarray(
        np.asarray(np.linalg.solve(even - odd, even + odd), dtype=np.complex128)
    )
