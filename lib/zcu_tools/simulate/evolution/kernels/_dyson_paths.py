"""Construction and budgeted pruning of shared modal Dyson paths."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit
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


@dataclass(frozen=True)
class DriveExtent:
    """Conservative shared-row drive bounds; invalid values raise ValueError.

    max_abs_gain: finite nonnegative maximum absolute signed gain (unitless).
    max_duration_ns: finite nonnegative maximum duration, in ns. The two maxima
        may come from different rows.
    """

    max_abs_gain: float
    max_duration_ns: float

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.max_abs_gain)
            or self.max_abs_gain < 0
            or not np.isfinite(self.max_duration_ns)
            or self.max_duration_ns < 0
        ):
            raise ValueError("Dyson drive extent requires finite nonnegative bounds")


class PrunedDysonPaths(NamedTuple):
    """Budgeted contracted paths in their original accumulation order."""

    indices: NDArray[np.int64]
    """Retained (paths,5) records (a,b,c,r,s); c=-1 denotes first order."""

    coefficients: NDArray[np.complex128]
    """Retained (paths,) coefficients, already contracted with input modes."""

    discarded_bound: float
    """Sum of omitted path bounds on each reconstructed density entry."""


@njit(inline="always")
def _path_key(a: int, b: int, c: int, r: int, s: int, dimension: int) -> int:
    """Encode a valid path, including first-order sentinels, in mixed radix."""
    term = 0 if c == -1 else 1 + ((s + 1) // 2) * dimension + c
    return ((a * 2 + (r + 1) // 2) * dimension + b) * (2 * dimension + 1) + term


@warmup_njit(
    "(int64[:, ::1], Array(int64, 1, 'C', readonly=True), float64[::1])",
    nogil=True,
)
def _paired_path_groups(
    indices: NDArray[np.int64],
    conjugates: NDArray[np.int64],
    bounds: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Return disjoint conjugate pairs and their bounds; retain unmatched paths.

    Gather bounds while pairing to avoid another scan and indexed temporaries.
    Shared tables can contain hundreds of thousands of records even for seven
    rows. Use integer keys and a half-full, linearly probed array lookup instead
    of constructing Python tuples and dict entries. Keep input order so stable
    bound sorting and pruning stay unchanged.
    """
    dimension = len(conjugates)
    keys = np.empty(len(indices), dtype=np.int64)
    capacity = 2 * len(indices) + 1
    slots = np.full(capacity, -1, dtype=np.int64)
    for path in range(len(indices)):
        a, b, c, r, s = indices[path]
        key = _path_key(a, b, c, r, s, dimension)
        keys[path] = key
        slot = key % capacity
        while slots[slot] != -1:
            if keys[slots[slot]] == key:
                raise ValueError("Dyson path records must be unique")
            slot = (slot + 1) % capacity
        slots[slot] = path
    groups = np.empty((len(indices), 2), dtype=np.int64)
    group_bounds = np.empty(len(indices), dtype=np.float64)
    count = 0
    for path in range(len(indices)):
        a, b, c, r, s = indices[path]
        key = _path_key(
            int(conjugates[a]),
            int(conjugates[b]),
            -1 if c == -1 else int(conjugates[c]),
            -r,
            -s,
            dimension,
        )
        slot = key % capacity
        while slots[slot] != -1 and keys[slots[slot]] != key:
            slot = (slot + 1) % capacity
        partner = slots[slot]
        if partner >= path:
            groups[count, 0] = path
            groups[count, 1] = partner
            group_bounds[count] = bounds[path] + (
                0.0 if path == partner else bounds[partner]
            )
            count += 1
    return groups[:count], group_bounds[:count]


@warmup_njit(
    "(int64[:, ::1], float64[::1], int64[::1], int64, float64)",
    nogil=True,
)
def _pruned_path_mask(
    groups: NDArray[np.int64],
    group_bounds: NDArray[np.float64],
    order: NDArray[np.int64],
    path_count: int,
    allowance: float,
) -> tuple[NDArray[np.bool_], float]:
    """Spend the allowance in stable bound order with scalar sequential sums."""
    keep = np.ones(path_count, dtype=np.bool_)
    discarded = 0.0
    for group in order:
        total = discarded + float(group_bounds[group])
        if total > allowance:
            break
        discarded = total
        keep[groups[group, 0]] = False
        keep[groups[group, 1]] = False
    return keep, discarded


@warmup_njit("(int64[:, ::1], int64)", nogil=True)
def _validate_path_records(indices: NDArray[np.int64], dimension: int) -> None:
    """Validate (a,b,c,r,s) fields without changing the path records.

    The caller guarantees an integer array of shape (N,5) and a positive modal
    dimension. a and b must index modes; c is -1 for first order or a mode index
    for second order. r is +/-1; s is 0 for first order and +/-1 for second order.
    Return None when all records are valid, otherwise raise ValueError.
    """
    # Scan each record once instead of allocating a mask for every field.
    for path in range(len(indices)):
        a, b, c, r, s = indices[path]
        if (
            a < 0
            or a >= dimension
            or b < 0
            or b >= dimension
            or c < -1
            or c >= dimension
            or abs(r) != 1
            or (s != 0 if c == -1 else abs(s) != 1)
        ):
            raise ValueError("Dyson pruning received an invalid path record")


def prune_dyson_paths(
    indices: NDArray[np.int64],
    coefficients: NDArray[np.complex128],
    eigenvalues: NDArray[np.complex128],
    conjugates: NDArray[np.int64],
    pruning: NDArray[np.float64],
    extent: DriveExtent,
) -> PrunedDysonPaths:
    """Greedily omit complete conjugate groups within an entrywise budget/8.

    indices (N,5) contains unique (a,b,c,r,s) modal path records. a,b,c index
    eigenvalues (D,); c=-1 marks first order with s=0. Carrier signs r and
    second-order s are -1 or +1. coefficients (N,) include the actual input
    modes. Carrier shifts must be purely imaginary. conjugates (D,) is an
    involution mapping each mode to its density-adjoint partner.

    pruning (D+1,) contains max(abs(W[:,a])) then the positive segment budget.
    extent holds the maximum absolute gain and duration over all shared rows.
    The maxima may come from different rows. Positive real eigenvalues are
    allowed: every bound includes
    exp(max(0,max(Re(eigenvalues)))*duration).

    First-order bounds are |coefficient|*G*T*growth*pruning[a], with G and T
    from extent. Second-order bounds replace G*T with G**2*T**2/2.
    Groups are ordered by their summed bound (stable on ties), and omitted
    until the next group would exceed budget/8. Missing partners stay retained;
    a self-conjugate record is counted once. Retained records keep input order.
    No per-row pruning may follow this operation. Inputs are not changed.

    Raises ValueError for invalid shapes, nonfinite inputs or bounds, negative
    duration/weights, nonpositive budget, invalid records or conjugate mapping.
    """
    dimension = len(eigenvalues)
    if (
        eigenvalues.ndim != 1
        or dimension == 0
        or indices.ndim != 2
        or indices.shape[1] != 5
        or coefficients.shape != (len(indices),)
        or conjugates.shape != (dimension,)
        or pruning.shape != (dimension + 1,)
    ):
        raise ValueError("Dyson pruning requires aligned path and modal shapes")
    if (
        not all(np.isfinite(v).all() for v in (coefficients, eigenvalues, pruning))
        or np.any(pruning[:-1] < 0)
        or pruning[-1] <= 0
    ):
        raise ValueError("Dyson pruning requires finite bounds and positive budget")
    if (
        not np.issubdtype(indices.dtype, np.integer)
        or not np.issubdtype(conjugates.dtype, np.integer)
        or np.any(conjugates < 0)
        or np.any(conjugates >= dimension)
    ):
        raise ValueError("Dyson pruning requires integer paths and conjugate modes")
    if not np.array_equal(conjugates[conjugates], np.arange(dimension)):
        raise ValueError("Dyson conjugate modes must form an involution")
    _validate_path_records(indices, dimension)
    a, c = indices[:, 0], indices[:, 2]
    strength = np.float64(extent.max_abs_gain) * extent.max_duration_ns
    with np.errstate(over="ignore", invalid="ignore"):
        growth = np.exp(
            max(0.0, float(np.max(eigenvalues.real))) * extent.max_duration_ns
        )
        # Own one bound buffer and preserve the original multiplication order.
        bounds = abs(coefficients)
        bounds *= np.where(c == -1, strength, strength**2 / 2)
        bounds *= growth
        bounds *= pruning[a]
    if not np.isfinite(bounds).all():
        raise ValueError("Dyson pruning bounds must be finite")
    groups, group_bounds = _paired_path_groups(indices, conjugates, bounds)
    keep, discarded = _pruned_path_mask(
        groups,
        group_bounds,
        np.argsort(group_bounds, kind="stable"),
        len(indices),
        pruning[-1] / 8,
    )
    return PrunedDysonPaths(indices[keep], coefficients[keep], discarded)
