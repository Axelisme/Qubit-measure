"""Preallocated contraction of the complete shared modal Dyson path table."""

import numpy as np
from numpy.typing import NDArray

from ...compilation import warmup_njit


@warmup_njit(
    "(complex128[::1], Array(complex128, 3, 'C', readonly=True))",
    nogil=True,
)
def _shared_path_inventory(
    modes: NDArray[np.complex128], couplings: NDArray[np.complex128]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Pack ascending exact-nonzero c indices per inner sign and b."""
    dimension = len(modes)
    active = np.flatnonzero(modes != 0)
    offsets = np.empty((2, dimension + 1), dtype=np.int64)
    count = 0
    for inner in range(2):
        offsets[inner, 0] = count
        for b in range(dimension):
            for c in active:
                if couplings[inner, b, c] != 0:
                    count += 1
            offsets[inner, b + 1] = count
    inventory = np.empty(count, dtype=np.int64)
    count = 0
    for inner in range(2):
        for b in range(dimension):
            for c in active:
                if couplings[inner, b, c] != 0:
                    inventory[count] = c
                    count += 1
    return offsets, inventory


@warmup_njit(
    "(complex128[::1], Array(complex128, 3, 'C', readonly=True), int64[:, ::1])",
    nogil=True,
)
def _shared_path_capacity(
    modes: NDArray[np.complex128],
    couplings: NDArray[np.complex128],
    offsets: NDArray[np.int64],
) -> int:
    """Count nonzero paths from the packed inventory before product underflow."""
    dimension = len(modes)
    capacity = 0
    for a in range(dimension):
        for outer in range(2):
            for b in range(dimension):
                if couplings[outer, a, b] != 0:
                    capacity += int(modes[b] != 0)
                    for inner in range(2):
                        capacity += offsets[inner, b + 1] - offsets[inner, b]
    return capacity


@warmup_njit(
    "(complex128[::1], Array(complex128, 3, 'C', readonly=True))",
    nogil=True,
)
def build_shared_paths(
    modes: NDArray[np.complex128], couplings: NDArray[np.complex128]
) -> tuple[NDArray[np.int64], NDArray[np.complex128]]:
    """Contract every nonzero first- and second-order path with one modal input.

    modes is the common density's finite complex modal vector (D,), D>0.
    couplings contains its model/port's finite drive matrices (2,D,D), with
    carrier signs -1,+1 in that order. The internal caller owns shape and model
    validation. Inputs are unchanged. Allocation failures propagate MemoryError;
    numerical overflow is checked by the downstream pruning boundary.

    Return new writable indices (P,5) and coefficients (P,). Records are
    (a,b,c,r,s), with c=-1,s=0 for first order and s=-1,+1 for second order.
    They follow a, outer sign, b, first order, inner sign, c enumeration order.
    Coefficients include the input modes; products that underflow to zero vanish.

    Shared pruning needs zero coefficient cutoffs, so gain, duration and the
    budget cannot remove a nonzero candidate here. Count an upper bound before
    filling arrays to avoid a large intermediate list of five-int tuples.
    Products that underflow to zero leave unused capacity at the end. A packed
    exact-nonzero c inventory skips zero products without changing enumeration
    or multiplication order. Its temporary storage scales with nonzero entries.
    """
    dimension = len(modes)
    offsets, inventory = _shared_path_inventory(modes, couplings)
    capacity = _shared_path_capacity(modes, couplings, offsets)
    indices = np.empty((capacity, 5), dtype=np.int64)
    coefficients = np.empty(capacity, dtype=np.complex128)
    count = 0
    for a in range(dimension):
        for outer in range(2):
            r = 2 * outer - 1
            for b in range(dimension):
                coefficient = couplings[outer, a, b]
                if coefficient == 0:
                    continue
                first = coefficient * modes[b]
                if abs(first) > 0:
                    indices[count] = (a, b, -1, r, 0)
                    coefficients[count] = first
                    count += 1
                for inner in range(2):
                    s = 2 * inner - 1
                    for position in range(offsets[inner, b], offsets[inner, b + 1]):
                        c = inventory[position]
                        second = coefficient * couplings[inner, b, c] * modes[c]
                        if abs(second) > 0:
                            indices[count] = (a, b, c, r, s)
                            coefficients[count] = second
                            count += 1
    return indices[:count], coefficients[:count]


def contractible_modes(
    modes: NDArray[np.complex128],
    couplings: NDArray[np.complex128],
    weights: NDArray[np.float64],
    conjugates: NDArray[np.int64],
    *,
    strength: float,
    allowance: float,
) -> tuple[NDArray[np.complex128], float]:
    """Omit conjugate input-mode groups using a bound on all their driven paths.

    weights[a] bounds each reconstructed density entry of output mode a.
    strength is max gain times max duration. The caller includes free modal
    exponential growth in weights. Summing absolute couplings bounds every
    first/second-order path from a source mode without enumerating those paths. Return a copy for
    driven-path construction and the spent entrywise bound. Free propagation
    must still use the original modes. Inputs are unchanged.
    """
    absolute = np.abs(couplings).sum(axis=0)
    first = weights @ absolute
    bounds = abs(modes) * (strength * first + strength**2 / 2 * (first @ absolute))
    representatives = np.flatnonzero(np.arange(len(modes)) <= conjugates)
    group_bounds = bounds[representatives] + np.where(
        representatives == conjugates[representatives],
        0.0,
        bounds[conjugates[representatives]],
    )
    contracted = modes.copy()
    spent = 0.0
    for index in np.argsort(group_bounds, kind="stable"):
        total = spent + float(group_bounds[index])
        if total > allowance:
            break
        mode = representatives[index]
        contracted[mode] = contracted[conjugates[mode]] = 0
        spent = total
    return contracted, spent
