"""Common-bath playback for the retained single-tone rotating Hamiltonian."""

from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass
from fractions import Fraction
from threading import Lock
from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy import sparse
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import expm_multiply

from ._dop853 import Tolerances, integrate, tolerances
from ._secular import SecularBathODE

# Large bath-linked sectors use a sparse exponential action, not a dense channel.
_MAX_DENSE_SECTOR = 64
# Per-evolve limits for immutable layouts, not bound playback generators.
_MAX_RETAINED_SECTOR_LAYOUTS = 8
_MAX_RETAINED_SECTOR_BYTES = 1024**2


class CarrierClock(NamedTuple):
    """Row-local carrier frequency (GHz), start phase (rad) and duration (ns)."""

    frequency_ghz: float
    theta_rad: float
    duration_ns: float


class _Transfer(NamedTuple):
    target: NDArray[np.int64]
    source: NDArray[np.int64]
    coefficient: NDArray[np.complex128]
    order: NDArray[np.int64]


class _SparseGenerator(NamedTuple):
    offsets: NDArray[np.int64]
    columns: NDArray[np.int64]
    values: NDArray[np.complex128]


class _DynamicContext(NamedTuple):
    generator: _SparseGenerator
    transfer: _Transfer
    clock: CarrierClock


@dataclass(frozen=True)
class _Sector:
    indices: NDArray[np.int64]
    generator: NDArray[np.complex128] | sparse.csr_matrix

    @property
    def nbytes(self) -> int:
        matrix = self.generator
        size = (
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            if isinstance(matrix, sparse.csr_matrix)
            else matrix.nbytes
        )
        return self.indices.nbytes + size

    def advance(
        self, state: NDArray[np.complex128], duration_ns: float
    ) -> NDArray[np.complex128]:
        generator = self.generator * duration_ns
        if isinstance(generator, sparse.csr_matrix):
            return np.asarray(expm_multiply(generator, state, traceA=generator.trace()))
        return expm(generator) @ state


@dataclass(frozen=True)
class _PairedSectors:
    left: _Sector
    right: _Sector
    right_aligned: NDArray[np.int64]

    @property
    def nbytes(self) -> int:
        return self.left.nbytes + self.right.nbytes + self.right_aligned.nbytes

    def apply(
        self,
        initial: NDArray[np.complex128],
        result: NDArray[np.complex128],
        duration_ns: float,
    ) -> None:
        left_state = initial[self.left.indices]
        right_state = initial[self.right_aligned]
        left_active = np.any(left_state)
        right_active = np.any(right_state)
        if left_active and right_active:
            generator = self.left.generator
            assert isinstance(generator, np.ndarray)  # Pairs contain only dense blocks.
            operator = expm(generator * duration_ns)
            result[self.left.indices] = operator @ left_state
            if np.isfinite(operator).all():
                # The partner has its own input, gathered and scattered in left order.
                result[self.right_aligned] = (operator @ right_state.conj()).conj()
                return
            # Do not substitute a failed operator for the original partner solve.
        elif left_active:
            result[self.left.indices] = self.left.advance(left_state, duration_ns)
        if right_active:
            result[self.right.indices] = self.right.advance(
                initial[self.right.indices], duration_ns
            )


@dataclass(frozen=True)
class _ConstantBath:
    diagonal: NDArray[np.complex128]
    sectors: tuple[_Sector | _PairedSectors, ...]

    @property
    def nbytes(self) -> int:
        return self.diagonal.nbytes + sum(sector.nbytes for sector in self.sectors)

    def advance(
        self, initial: NDArray[np.complex128], duration_ns: float
    ) -> NDArray[np.complex128]:
        result = initial * np.exp(self.diagonal * duration_ns)
        for sector in self.sectors:
            if isinstance(sector, _PairedSectors):
                sector.apply(initial, result, duration_ns)
                continue
            state = initial[sector.indices]
            if np.any(state):
                result[sector.indices] = sector.advance(state, duration_ns)
        return result


@dataclass(frozen=True)
class _DynamicBath:
    generator: _SparseGenerator
    transfer: _Transfer

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (*self.generator, *self.transfer))

    def advance(
        self, initial: NDArray[np.complex128], clock: CarrierClock, budget: float
    ) -> NDArray[np.complex128]:
        controls = tolerances(budget)
        fastest_ghz = abs(clock.frequency_ghz) * int(
            np.max(np.abs(self.transfer.order))
        )
        # Resolve the fastest transfer phase even if the first derivatives are
        # small; the embedded local error control still chooses the actual step.
        controls = controls._replace(max_step=0.25 / fastest_ghz)
        return _advance_dynamic(
            initial, _DynamicContext(self.generator, self.transfer, clock), controls
        )


@dataclass(frozen=True)
class GroupedSingleToneBath:
    """Single-family playback product for a carrier and a nonempty transfer.

    charges are the dressed-state rotation coordinates, including any component
    offsets. propagation is the complete rotating-frame generator, split into
    independent constant sectors or represented as sparse time-dependent terms.
    """

    charges: NDArray[np.float64]
    propagation: _ConstantBath | _DynamicBath

    @property
    def nbytes(self) -> int:
        """Return the total resident array bytes owned by this preparation."""
        return self.charges.nbytes + self.propagation.nbytes

    def play(
        self, rho: NDArray[np.complex128], clock: CarrierClock, budget: float
    ) -> NDArray[np.complex128]:
        """Return the end density in the lab basis for an already kicked row.

        rho is the square complex density in the model basis; it is not
        mutated. clock specifies this row's nonzero carrier and endpoints.
        budget controls the local adaptive error when transfer is time dependent.
        Numerical failures propagate. The caller owns both endpoint kicks.
        """
        phase = np.exp(1j * self.charges * clock.theta_rad)
        initial = (phase.conj()[:, None] * rho * phase[None, :]).ravel()
        if isinstance(self.propagation, _ConstantBath):
            result = self.propagation.advance(initial, clock.duration_ns)
        else:
            result = self.propagation.advance(initial, clock, budget)
        end = np.exp(
            1j
            * self.charges
            * (clock.theta_rad + 2 * np.pi * clock.frequency_ghz * clock.duration_ns)
        )
        return end[:, None] * result.reshape(rho.shape) * end.conj()[None, :]


def _component_offsets(
    labels: NDArray[np.int64], transfer: _Transfer
) -> NDArray[np.float64] | None:
    # Charges within each driven component are fixed up to an offset. Solve
    # target offset difference - source offset difference = original order.
    # Exact rational elimination avoids declaring a nearly solved phase static.
    size = len(labels)
    count = int(np.max(labels)) + 1
    if not np.any(transfer.order):
        return np.zeros(count)
    pivots: dict[int, list[Fraction]] = {}
    for target, source, order in zip(
        transfer.target, transfer.source, transfer.order, strict=True
    ):
        ti, tj = divmod(target, size)
        si, sj = divmod(source, size)
        row = [Fraction(0)] * count + [Fraction(int(order))]
        for index, sign in ((ti, 1), (tj, -1), (si, -1), (sj, 1)):
            row[labels[index]] += sign
        for pivot, known in sorted(pivots.items()):
            if coefficient := row[pivot]:
                row = [v - coefficient * w for v, w in zip(row, known, strict=True)]
        pivot = next((idx for idx in range(count) if row[idx]), None)
        if pivot is not None:
            pivots[pivot] = [value / row[pivot] for value in row]
        elif row[-1]:
            return None
    solution = [Fraction(0)] * count
    for pivot, row in sorted(pivots.items(), reverse=True):
        solution[pivot] = row[-1] - sum(
            row[j] * solution[j] for j in range(pivot + 1, count)
        )
    return np.array(solution, dtype=np.float64)


def _static_generator(
    h: NDArray[np.complex128], bath: SecularBathODE
) -> sparse.csr_matrix:
    # With C-order density coordinates, left multiplication is H ⊗ I
    # and right multiplication is I ⊗ Hᵀ. The population diagonal belongs to Q.
    size = len(h)
    identity = sparse.eye(size, format="csr")
    operator = sparse.csr_matrix(h)
    commutator = sparse.kron(operator, identity, format="csr") - sparse.kron(
        identity, operator.T, format="csr"
    )
    decay = bath.coherence_decay.copy()
    np.fill_diagonal(decay, 0)
    targets, sources = bath.population_generator.nonzero()
    pop = sparse.csr_matrix(
        (
            bath.population_generator[targets, sources],
            (targets * (size + 1), sources * (size + 1)),
        ),
        shape=(size**2, size**2),
    )
    return sparse.csr_matrix(
        commutator * (-2j * np.pi) + pop - sparse.diags(decay.ravel())
    )


def _freeze(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.setflags(write=False)
    return matrix


@dataclass(frozen=True)
class _SectorLayout:
    indices: NDArray[np.int64]
    offdiagonal: sparse.csr_matrix

    def bind(self, diagonal: NDArray[np.complex128]) -> _Sector:
        indices = self.indices.copy()
        indices.setflags(write=False)
        values = diagonal[indices]
        if len(indices) > _MAX_DENSE_SECTOR:
            block = self.offdiagonal.copy()
            block.setdiag(values)
            block.eliminate_zeros()
            return _Sector(indices, _freeze(block))
        dense = self.offdiagonal.toarray()
        np.fill_diagonal(dense, values)
        dense.setflags(write=False)
        return _Sector(indices, dense)


class _PairLayout(NamedTuple):
    left: int
    right: int
    right_aligned: NDArray[np.int64]


def _paired_layout(
    sectors: tuple[_SectorLayout, ...], size: int
) -> tuple[int | _PairLayout, ...]:
    owners = np.full(size**2, -1, dtype=np.intp)
    for index, sector in enumerate(sectors):
        owners[sector.indices] = index

    order: list[int | _PairLayout] = []
    paired_rights: set[int] = set()
    for left, sector in enumerate(sectors):
        if left in paired_rights:
            continue
        if len(sector.indices) <= _MAX_DENSE_SECTOR:
            rows, columns = np.divmod(sector.indices, size)
            aligned = columns * size + rows
            right = int(owners[aligned[0]])
            if right > left:
                partner = sectors[right]
                if np.array_equal(np.sort(aligned), partner.indices):
                    positions = np.searchsorted(partner.indices, aligned)
                    block = sector.offdiagonal.toarray()
                    other = partner.offdiagonal.toarray()[np.ix_(positions, positions)]
                    if np.isfinite(block).all() and np.array_equal(block.conj(), other):
                        aligned.setflags(write=False)
                        order.append(_PairLayout(left, right, aligned))
                        paired_rights.add(right)
                        continue
        order.append(left)
    return tuple(order)


@dataclass(frozen=True)
class _ConstantStructure:
    bath_diagonal: NDArray[np.complex128]
    sectors: tuple[_SectorLayout, ...]
    pair_order: tuple[int | _PairLayout, ...]

    @property
    def nbytes(self) -> int:
        alignment = sum(
            entry.right_aligned.nbytes
            for entry in self.pair_order
            if isinstance(entry, _PairLayout)
        )
        return (
            self.bath_diagonal.nbytes
            + alignment
            + sum(
                sector.indices.nbytes
                + sector.offdiagonal.data.nbytes
                + sector.offdiagonal.indices.nbytes
                + sector.offdiagonal.indptr.nbytes
                for sector in self.sectors
            )
        )

    def bind(self, energies: NDArray[np.complex128]) -> _ConstantBath:
        # Same C-order H⊗I − I⊗Hᵀ diagonal as _static_generator, without
        # assembling its Kronecker products. The owner contributes Q or decay.
        diagonal = (
            -2j * np.pi * (energies[:, None] - energies[None, :])
        ).ravel() + self.bath_diagonal
        diagonal.setflags(write=False)
        sectors = tuple(sector.bind(diagonal) for sector in self.sectors)
        if len(self.pair_order) < len(sectors):
            # Check the actual row, after the carrier and bath have been combined.
            # Numerical symmetry of only the immutable off-diagonal is insufficient.
            matrix = diagonal.reshape(energies.size, energies.size)
            if np.isfinite(matrix).all() and np.array_equal(matrix, matrix.T.conj()):
                playback: list[_Sector | _PairedSectors] = []
                for entry in self.pair_order:
                    if isinstance(entry, _PairLayout):
                        aligned = entry.right_aligned.copy()
                        aligned.setflags(write=False)
                        playback.append(
                            _PairedSectors(
                                sectors[entry.left], sectors[entry.right], aligned
                            )
                        )
                    else:
                        playback.append(sectors[entry])
                return _ConstantBath(diagonal, tuple(playback))
        return _ConstantBath(diagonal, sectors)


def _constant_structure(
    h: NDArray[np.complex128], bath: SecularBathODE, transfer: _Transfer
) -> _ConstantStructure:
    offdiagonal_h = h.copy()
    np.fill_diagonal(offdiagonal_h, 0)
    generator = _static_generator(offdiagonal_h, bath)
    generator += sparse.csr_matrix(
        (transfer.coefficient, (transfer.target, transfer.source)),
        shape=generator.shape,
    )
    diagonal = np.asarray(generator.diagonal(), dtype=np.complex128)
    diagonal.setflags(write=False)
    generator.setdiag(0)
    generator.eliminate_zeros()
    # Partition the summed generator, not the union of its input edges. This
    # preserves cancellation, one-way edges and all isolated C-order indices.
    count, labels = connected_components(generator.astype(bool), directed=False)
    sectors = []
    for label in range(count):
        indices = np.flatnonzero(labels == label)
        if len(indices) > 1:
            indices.setflags(write=False)
            sectors.append(
                _SectorLayout(indices, _freeze(generator[indices, :][:, indices]))
            )
    layouts = tuple(sectors)
    return _ConstantStructure(diagonal, layouts, _paired_layout(layouts, len(h)))


@njit(inline="always")
def _dynamic_rhs(time, state, context):
    offsets, columns, values = context.generator
    derivative = np.zeros_like(state)
    for target in range(len(state)):
        for term in range(offsets[target], offsets[target + 1]):
            derivative[target] += values[term] * state[columns[term]]
    theta = context.clock.theta_rad + 2 * np.pi * context.clock.frequency_ghz * time
    targets, sources, coefficients, orders = context.transfer
    for term in range(len(orders)):
        derivative[targets[term]] += (
            coefficients[term]
            * np.exp(1j * orders[term] * theta)
            * state[sources[term]]
        )
    return derivative


# Compile only when a genuinely nonconstant grouped row is played.
@njit(nogil=True, cache=True)
def _advance_dynamic(initial, context: _DynamicContext, controls: Tolerances):
    return integrate(
        _dynamic_rhs, context, initial, context.clock.duration_ns, controls, 0.1
    )


class ConstantSectorReuse:
    """Reuse immutable constant-sector layouts during one evolve.

    Workers share exact hits in a bounded LRU. Builds run outside the lock,
    and resident playback payloads do not retain the layouts.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._layouts: OrderedDict[Hashable, tuple[_ConstantStructure, int]] = (
            OrderedDict()
        )
        self._retained_bytes = 0

    def _structure(
        self,
        identity: Hashable,
        h: NDArray[np.complex128],
        bath: SecularBathODE,
        transfer: _Transfer,
    ) -> _ConstantStructure:
        with self._lock:
            if (entry := self._layouts.get(identity)) is not None:
                self._layouts.move_to_end(identity)
                return entry[0]

        structure = _constant_structure(h, bath, transfer)
        nbytes = structure.nbytes
        if nbytes > _MAX_RETAINED_SECTOR_BYTES:
            return structure

        with self._lock:
            # Another worker may have published this exact layout during the build.
            if (entry := self._layouts.get(identity)) is not None:
                self._layouts.move_to_end(identity)
                return entry[0]
            while (
                len(self._layouts) >= _MAX_RETAINED_SECTOR_LAYOUTS
                or self._retained_bytes + nbytes > _MAX_RETAINED_SECTOR_BYTES
            ):
                _, (_, evicted_bytes) = self._layouts.popitem(last=False)
                self._retained_bytes -= evicted_bytes
            self._layouts[identity] = structure, nbytes
            self._retained_bytes += nbytes
        return structure

    def prepare(
        self,
        h: NDArray[np.complex128],
        charges: NDArray[np.int64],
        labels: NDArray[np.int64],
        bath: SecularBathODE,
        frequency_ghz: float,
        *,
        structure_identity: Hashable,
    ) -> GroupedSingleToneBath:
        """Build grouped playback for the retained constant rotating Hamiltonian.

        h is the GHz Hamiltonian with the original integer charges, one per state.
        labels assigns each state to its retained drive component. bath contains
        complete row-local secular terms from the owner, with nonempty transfer.
        frequency_ghz is that row's signed nonzero carrier. structure_identity
        identifies the exact Hamiltonian off-diagonal, charges, labels and full
        shifted bath. Reuse applies only to constant sectors. The returned
        product owns its arrays; numeric inputs are not mutated. Construction
        failures propagate.
        """
        # Rotating the receiving coherence into the frame and the donating
        # coherence out of it gives exp(i [q_source - q_target] theta).
        ti, tj = np.divmod(bath.transfer_target, len(h))
        si, sj = np.divmod(bath.transfer_source, len(h))
        order = (charges[si] - charges[sj]) - (charges[ti] - charges[tj])
        transfer = _Transfer(
            bath.transfer_target, bath.transfer_source, bath.transfer_coefficient, order
        )
        offsets = _component_offsets(labels, transfer)
        if offsets is not None:
            state_offsets = offsets[labels]
            energies = h.diagonal() + frequency_ghz * state_offsets
            structure = self._structure(structure_identity, h, bath, transfer)
            effective_charges = charges + state_offsets
            effective_charges.setflags(write=False)
            return GroupedSingleToneBath(effective_charges, structure.bind(energies))

        generator = _static_generator(h, bath)
        packed = _SparseGenerator(
            generator.indptr.astype(np.int64),
            generator.indices.astype(np.int64),
            np.array(generator.data, dtype=np.complex128),
        )
        effective_charges = charges.astype(np.float64)
        # Dynamic products own their arrays rather than retaining a plan fact.
        owned_transfer = _Transfer(
            transfer.target.copy(),
            transfer.source.copy(),
            transfer.coefficient.copy(),
            transfer.order,
        )
        for array in (*packed, *owned_transfer, effective_charges):
            array.setflags(write=False)
        return GroupedSingleToneBath(
            effective_charges, _DynamicBath(packed, owned_transfer)
        )
