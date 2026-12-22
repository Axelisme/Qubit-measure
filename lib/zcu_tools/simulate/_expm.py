"""Matrix exponentials that stay accurate when a triangular input has close rates.

Use stable_expm for generators that can become triangular, such as one-way decay.
scipy.linalg.expm is enough for Hermitian phases and other full matrices.
"""

import numpy as np
import scipy.linalg
from numpy.typing import NDArray


def block_exponentials(blocks: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Exponentiate a writable (batch, width, width) stack with batch >= 1.

    Factor out exp(trace(A)/width) before scaling so a shared phase does not
    drive extra squarings. Evaluate the [13/13] Padé approximant with a 1-norm
    bound of 4.25 (Al-Mohy and Higham, SIAM J. Matrix Anal. Appl. 31, 2009).
    This avoids cancellation in SciPy's triangular expm path when diagonal
    entries are nearly degenerate.
    Restore the mean decay at the scaled step to avoid overflow in squaring
    a centered block with very unequal losses. Restore the common phase last
    to avoid squaring its phase error. The loop is over squaring depths, not
    blocks. The input stack is used as scratch. An empty batch raises ValueError.
    """
    eye = np.eye(blocks.shape[-1])
    axis = np.arange(len(eye))
    diagonal = blocks[:, axis, axis]
    shift = diagonal.mean(axis=1)
    blocks[:, axis, axis] = diagonal - shift[:, None]
    norm = np.abs(blocks).sum(axis=1).max(axis=1)
    squarings = np.ceil(np.log2(np.maximum(norm / 4.25, 1))).astype(np.int64)
    scale = np.exp2(-squarings)
    blocks *= scale[:, None, None]

    # U and V are the odd and even parts of the Padé numerator.
    a2 = blocks @ blocks
    a4 = a2 @ a2
    a6 = a2 @ a4
    u = blocks @ (
        a6 @ (a6 + 16380 * a4 + 40840800 * a2)
        + 33522128640 * a6
        + 10559470521600 * a4
        + 1187353796428800 * a2
        + 32382376266240000 * eye
    )
    v = (
        a6 @ (182 * a6 + 960960 * a4 + 1323241920 * a2)
        + 670442572800 * a6
        + 129060195264000 * a4
        + 7771770303897600 * a2
        + 64764752532480000 * eye
    )
    result = eye + np.linalg.solve(v - u, 2 * u)
    result *= np.exp(shift.real * scale)[:, None, None]
    for depth in range(int(squarings.max())):
        active = squarings > depth
        scaled = result[active]
        result[active] = scaled @ scaled
    return result * np.exp(1j * shift.imag[:, None, None])


def stable_expm[T: (np.float64, np.complex128)](matrix: NDArray[T]) -> NDArray[T]:
    """Return expm(matrix) for one (n, n) matrix or a (..., n, n) stack.

    The result equals scipy.linalg.expm bit for bit, except for a triangular,
    non-diagonal matrix with neighbouring diagonal entries whose relative
    difference is above zero and below 1e-6. SciPy divides by that difference
    and can lose half of the 16 digits or more; those matrices are recomputed
    without the division, to about 1e-16 times their norm.
    The input is not changed. SciPy's shape errors propagate.
    """
    result = np.asarray(scipy.linalg.expm(matrix), dtype=matrix.dtype)
    stack, output = matrix, result
    if matrix.ndim == 2:
        # Views with a leading batch axis; writing output changes result.
        stack, output = matrix[None], result[None]
    diagonal = np.diagonal(stack, axis1=-2, axis2=-1)
    left, right = diagonal[..., :-1], diagonal[..., 1:]
    gap = np.abs(right - left)
    tied = (gap > 0) & (gap < 1e-6 * np.maximum(np.abs(left), np.abs(right)))
    selected = tied.any(axis=-1)
    if not selected.any():
        return result
    lower = np.asarray(np.any(np.tril(stack, -1), axis=(-2, -1)))
    upper = np.asarray(np.any(np.triu(stack, 1), axis=(-2, -1)))
    selected &= lower != upper
    if selected.any():
        fixed = block_exponentials(stack[selected].astype(np.complex128))
        # Row pivoting in the solve leaves rounding noise above a lower triangle.
        fixed[lower[selected]] = np.tril(fixed[lower[selected]])
        output[selected] = fixed if np.iscomplexobj(result) else fixed.real
    return result
