"""Common-bath playback for the retained single-tone rotating Hamiltonian."""

from dataclasses import dataclass
from fractions import Fraction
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
class _ConstantBath:
    diagonal: NDArray[np.complex128]
    sectors: tuple[_Sector, ...]

    @property
    def nbytes(self) -> int:
        return self.diagonal.nbytes + sum(sector.nbytes for sector in self.sectors)

    def advance(
        self, initial: NDArray[np.complex128], duration_ns: float
    ) -> NDArray[np.complex128]:
        result = initial * np.exp(self.diagonal * duration_ns)
        for sector in self.sectors:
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


def _constant_bath(generator: sparse.csr_matrix) -> _ConstantBath:
    generator.eliminate_zeros()
    count, labels = connected_components(generator.astype(bool), directed=False)
    diagonal = np.asarray(generator.diagonal(), dtype=np.complex128)
    diagonal.setflags(write=False)
    sectors = []
    for label in range(count):
        indices = np.flatnonzero(labels == label)
        if len(indices) == 1:
            continue
        indices.setflags(write=False)
        block = generator[indices, :][:, indices]
        if len(indices) > _MAX_DENSE_SECTOR:
            sectors.append(_Sector(indices, _freeze(block)))
        else:
            dense = block.toarray()
            dense.setflags(write=False)
            sectors.append(_Sector(indices, dense))
    return _ConstantBath(diagonal, tuple(sectors))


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


def prepare_grouped_single_tone(
    h: NDArray[np.complex128],
    charges: NDArray[np.int64],
    labels: NDArray[np.int64],
    bath: SecularBathODE,
    frequency_ghz: float,
) -> GroupedSingleToneBath:
    """Build grouped playback for the retained constant rotating Hamiltonian.

    h is the GHz Hamiltonian with the original integer charges, one per state.
    labels assigns each state to its retained drive component. bath contains
    complete row-local secular terms from the owner, with nonempty transfer.
    frequency_ghz is that row's signed nonzero carrier. Inputs are not mutated;
    the returned product owns its arrays. Construction failures propagate.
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
        rotated_h = h.copy()
        rotated_h[np.diag_indices(len(h))] += frequency_ghz * state_offsets
        generator = _static_generator(rotated_h, bath)
        generator += sparse.csr_matrix(
            (transfer.coefficient, (transfer.target, transfer.source)),
            shape=generator.shape,
        )
        effective_charges = charges + state_offsets
        effective_charges.setflags(write=False)
        return GroupedSingleToneBath(effective_charges, _constant_bath(generator))

    generator = _static_generator(h, bath)
    packed = _SparseGenerator(
        generator.indptr.astype(np.int64),
        generator.indices.astype(np.int64),
        np.array(generator.data, dtype=np.complex128),
    )
    effective_charges = charges.astype(np.float64)
    for array in (*packed, *transfer, effective_charges):
        array.setflags(write=False)
    return GroupedSingleToneBath(effective_charges, _DynamicBath(packed, transfer))
