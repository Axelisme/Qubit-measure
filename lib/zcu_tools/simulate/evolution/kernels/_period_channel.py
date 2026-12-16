"""Complete secular period channels with sequential and binary-power stepping."""

import numpy as np
from numba import njit, types
from numpy.typing import NDArray

from ...compilation import warmup_njit
from ._secular import LabBathStep

_RO_POPULATION = types.Array(types.complex128, 2, "C", readonly=True)
_RO_COHERENCE = types.Array(types.float64, 2, "C", readonly=True)

# Python playback passes an ordinary count; dense tails and the segment loop
# pass a literal one. Numba types each iterated segment unitary as layout A.
_ADVANCE_SIGNATURES = (
    "(complex128[:, ::1], complex128[:, ::1], _RO_POPULATION, _RO_COHERENCE, int64)",
    "(complex128[:, ::1], complex128[:, ::1], _RO_POPULATION, _RO_COHERENCE, literal(1))",
    "(complex128[:, ::1], complex128[:, ::1], complex128[:, ::1], float64[:, ::1], int64)",
    "(complex128[:, ::1], complex128[:, ::1], complex128[:, ::1], float64[:, ::1], literal(1))",
    "(complex128[:, ::1], Array(complex128, 2, 'A'), complex128[:, ::1], "
    "float64[:, ::1], literal(1))",
)


@warmup_njit(
    "(complex128[:, ::1], _RO_POPULATION, _RO_COHERENCE, "
    "complex128[:, ::1], complex128[::1], complex128[::1])",
    "(complex128[:, ::1], complex128[:, ::1], float64[:, ::1], "
    "complex128[:, ::1], complex128[::1], complex128[::1])",
    nogil=True,
)
def _dissipate_into(rho, population, coherence, result, diagonal, updated):
    for i in range(len(rho)):
        diagonal[i] = rho[i, i]
        for j in range(len(rho)):
            result[i, j] = rho[i, j] * coherence[i, j]
    np.dot(population, diagonal, out=updated)
    for i in range(len(rho)):
        result[i, i] = updated[i]


@warmup_njit(*_ADVANCE_SIGNATURES, nogil=True)
def _advance_loop(rho, unitary, population, coherence, count):
    # Preserve each GEMM and half-bath rounding while reusing worker-local buffers.
    adjoint = unitary.conj().T.copy()
    state = rho.copy()
    first = np.empty(rho.shape, dtype=np.complex128)
    second = np.empty(rho.shape, dtype=np.complex128)
    diagonal = np.empty(len(rho), dtype=np.complex128)
    updated = np.empty(len(rho), dtype=np.complex128)
    for _ in range(count):
        _dissipate_into(state, population, coherence, first, diagonal, updated)
        np.dot(unitary, first, out=second)
        np.dot(second, adjoint, out=state)
        _dissipate_into(state, population, coherence, first, diagonal, updated)
        state, first = first, state
    return state


@warmup_njit("(int64,)", nogil=True)
def _hermitian_coordinates(size):
    # Diagonal entries, then real/imaginary off-diagonal basis pairs.
    a = np.empty(size * size, dtype=np.int64)
    b = np.empty(size * size, dtype=np.int64)
    kind = np.zeros(size * size, dtype=np.int64)
    for i in range(size):
        a[i] = b[i] = i
    index = size
    for i in range(size):
        for j in range(i + 1, size):
            a[index] = a[index + 1] = i
            b[index] = b[index + 1] = j
            kind[index] = 1
            kind[index + 1] = 2
            index += 2
    return a, b, kind


@njit(nogil=True, cache=True)
def _real_unitary_channel(unitary, coordinates):
    # U(.)U† in a Hermitian basis is real.
    a, b, kind = coordinates
    matrix = np.empty((len(a), len(a)), dtype=np.float64)
    for r in range(len(a)):
        for c in range(len(a)):
            z = unitary[a[r], a[c]] * unitary[b[r], b[c]].conjugate()
            if kind[c] == 1:
                z += unitary[a[r], b[c]] * unitary[b[r], a[c]].conjugate()
            elif kind[c] == 2:
                z = 1j * (z - unitary[a[r], b[c]] * unitary[b[r], a[c]].conjugate())
            matrix[r, c] = z.imag if kind[r] == 2 else z.real
    return matrix


@warmup_njit(
    "(complex128[:, ::1], _RO_POPULATION, _RO_COHERENCE, UniTuple(int64[::1], 3))",
    "(complex128[:, ::1], complex128[:, ::1], float64[:, ::1], UniTuple(int64[::1], 3))",
    "(Array(complex128, 2, 'A'), complex128[:, ::1], float64[:, ::1], "
    "UniTuple(int64[::1], 3))",
    nogil=True,
)
def _real_channel(unitary, population, coherence, coordinates):
    # Apply both secular half maps without commuting dissipation through U.
    a, b, _ = coordinates
    size = len(unitary)
    matrix = _real_unitary_channel(unitary, coordinates)
    p = population.real.copy()
    matrix[:size, :] = p @ matrix[:size, :].copy()
    matrix[:, :size] = matrix[:, :size].copy() @ p
    for r in range(size, len(a)):
        for c in range(len(a)):
            matrix[r, c] *= coherence[a[r], b[r]]
    for c in range(size, len(a)):
        for r in range(len(a)):
            matrix[r, c] *= coherence[a[c], b[c]]
    return matrix


@njit(nogil=True, cache=True)
def _apply_real_power(rho, matrix, count, coordinates):
    a, b, kind = coordinates
    state = np.empty(len(a), dtype=np.float64)
    residual = np.empty(len(a), dtype=np.float64)
    for i in range(len(a)):
        if kind[i] == 0:
            z = rho[a[i], b[i]]
        elif kind[i] == 1:
            z = (rho[a[i], b[i]] + rho[b[i], a[i]]) / 2
        else:
            z = (rho[a[i], b[i]] - rho[b[i], a[i]]) / (2j)
        # Complex coordinates span arbitrary matrices, not just Hermitian
        # density. Keep their imaginary part as a second real right-hand side.
        state[i] = z.real
        residual[i] = z.imag
    while count:
        if count & 1:
            state = matrix @ state
            residual = matrix @ residual
        count //= 2
        if count:
            matrix = matrix @ matrix
    result = np.empty_like(rho)
    for i in range(len(a)):
        z = state[i] + 1j * residual[i]
        if kind[i] == 0:
            result[a[i], b[i]] = z
        elif kind[i] == 1:
            w = state[i + 1] + 1j * residual[i + 1]
            result[a[i], b[i]] = z + 1j * w
            result[b[i], a[i]] = z - 1j * w
    return result


@warmup_njit(*_ADVANCE_SIGNATURES, nogil=True)
def _advance_power(rho, unitary, population, coherence, count):
    coordinates = _hermitian_coordinates(len(rho))
    matrix = _real_channel(unitary, population, coherence, coordinates)
    return _apply_real_power(rho, matrix, count, coordinates)


@njit(nogil=True, cache=True)
def _real_grouped_bath(half: LabBathStep, coordinates):
    size = len(half.populations)
    a, b, _ = coordinates
    matrix = np.zeros((len(a), len(a)), dtype=np.float64)
    matrix[:size, :size] = half.populations
    pair = np.zeros((size, size), dtype=np.int64)
    for index in range(size, len(a), 2):
        i, j = a[index], b[index]
        pair[i, j] = pair[j, i] = index
        matrix[index, index] = matrix[index + 1, index + 1] = half.decay[i, j]
    blocks = half.blocks
    offset = 0
    for block in range(len(blocks.offsets) - 1):
        start, end = blocks.offsets[block], blocks.offsets[block + 1]
        width = end - start
        for i in range(start, end):
            # The lower output is the conjugate of the upper output on the
            # Hermitian basis. A lower input reverses its imaginary coordinate.
            if blocks.rows[i] > blocks.cols[i]:
                continue
            row = pair[blocks.rows[i], blocks.cols[i]]
            matrix[row, row] = matrix[row + 1, row + 1] = 0.0
            for j in range(start, end):
                col = pair[blocks.rows[j], blocks.cols[j]]
                value = blocks.values[offset + (i - start) * width + j - start]
                sign = 1.0 if blocks.rows[j] < blocks.cols[j] else -1.0
                matrix[row, col] += value.real
                matrix[row, col + 1] -= sign * value.imag
                matrix[row + 1, col] += value.imag
                matrix[row + 1, col + 1] += sign * value.real
        offset += width * width
    return matrix


# Pack the bath's sparse real rows as CSR arrays so their left products stay
# in the same nopython loop as the ordered dense unitary products, with no
# SciPy object or Python dispatch between substeps.
@njit(nogil=True, cache=True)
def _sparse_rows(matrix):
    rows, cols = np.nonzero(matrix)
    offsets = np.zeros(len(matrix) + 1, dtype=np.int64)
    values = np.empty(len(cols), dtype=np.float64)
    for i in range(len(rows)):
        offsets[rows[i] + 1] += 1
        values[i] = matrix[rows[i], cols[i]]
    return np.cumsum(offsets), cols, values


@njit(nogil=True, cache=True)
def _left_product(sparse, matrix, out):
    offsets, cols, values = sparse
    out.fill(0)
    for row in range(len(out)):
        for index in range(offsets[row], offsets[row + 1]):
            col = cols[index]
            factor = values[index]
            for j in range(out.shape[1]):
                out[row, j] += factor * matrix[col, j]


@njit(nogil=True, cache=True)
def advance_grouped_power(
    rho: NDArray[np.complex128],
    unitaries: NDArray[np.complex128],
    half: LabBathStep,
    count: int,
) -> NDArray[np.complex128]:
    """Compose an ordered grouped-bath period, then apply its binary power.

    Supply a nonempty sequence of Hilbert substeps in time order, the common
    lab-basis bath half-step, and a positive count of complete periods. The
    half-step maps and unitaries are valid and compatible with the square rho.
    Neither the input nor the maps are modified. Two real coordinate vectors
    preserve arbitrary complex rho rather than projecting it onto Hermitian
    densities. Array and numeric errors propagate unchanged.
    """
    coordinates = _hermitian_coordinates(len(rho))
    bath = _real_grouped_bath(half, coordinates)
    half_step = _sparse_rows(bath)
    full_step = _sparse_rows(bath @ bath)
    # Cycle = B R_last B² ... B² R_first B, in the original substep order.
    prefix = _real_unitary_channel(unitaries[0], coordinates) @ bath
    scratch = np.empty_like(prefix)
    for unitary in unitaries[1:]:
        _left_product(full_step, prefix, scratch)
        np.dot(_real_unitary_channel(unitary, coordinates), scratch, out=prefix)
    _left_product(half_step, prefix, scratch)
    return _apply_real_power(rho, scratch, count, coordinates)


@warmup_njit(*_ADVANCE_SIGNATURES, nogil=True)
def advance(
    rho: NDArray[np.complex128],
    unitary: NDArray[np.complex128],
    population: NDArray[np.complex128],
    coherence: NDArray[np.float64],
    count: int,
) -> NDArray[np.complex128]:
    """Apply count complete secular D/2, UρU†, D/2 periods.

    rho, unitary and the population/coherence half maps share shape (d, d).
    The caller supplies valid numeric inputs and a nonnegative integer count.
    rho may be arbitrary complex, not necessarily Hermitian or trace one.
    Inputs are not modified; count zero returns rho itself, otherwise a new
    array is returned. NumPy and Numba errors propagate without translation.
    """
    if count == 0:
        return rho
    if len(rho) == 16 and count >= 4096:
        return _advance_power(rho, unitary, population, coherence, count)
    return _advance_loop(rho, unitary, population, coherence, count)


@warmup_njit(
    "(complex128[:, ::1], complex128[:, :, ::1], complex128[:, ::1], "
    "float64[:, ::1], int64)",
    nogil=True,
)
def advance_segments(
    rho: NDArray[np.complex128],
    unitaries: NDArray[np.complex128],
    population: NDArray[np.complex128],
    coherence: NDArray[np.float64],
    count: int,
) -> NDArray[np.complex128]:
    """Repeat an ordered sequence of secular D/2, UρU†, D/2 segments.

    unitaries has shape (m, d, d); rho and the shared population/coherence
    half maps have shape (d, d). count is a nonnegative number of complete
    periods, each traversing all m segments. The caller supplies valid numeric
    inputs. rho may be arbitrary complex, not necessarily Hermitian or trace
    one. Inputs are not modified; zero count or an empty sequence returns rho
    itself, otherwise a new array is returned. NumPy and Numba errors propagate
    without translation.
    """
    for _ in range(count):
        for unitary in unitaries:
            rho = advance(rho, unitary, population, coherence, 1)
    return rho
