"""Secular bath algebra shared by static, split, modal and ODE propagators.

Population transfer, pair decay and common-bath coherence transfer use the
model's energy basis. Callers supply time steps, Hamiltonian phases and frames.
"""

from dataclasses import dataclass
from threading import Lock
from weakref import WeakKeyDictionary

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ...baths import population_generator
from ..secular import FluxLevel, ModelSource, SecularModel

# ADR-0078: keep 100 default-budget idle spans within half the 2e-3
# density guard even if their omission bounds add without cancellation.
_TRANSFER_BUDGET_FRACTION = 0.01


def relaxation_decay(rates: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return pair coherence loss from population transfer alone, in inverse ns."""
    outgoing = rates.sum(axis=0)
    return (outgoing[:, None] + outgoing[None, :]) / 2


def coherence_decay(model: SecularModel) -> NDArray[np.float64]:
    """Return total (M,M) coherence loss, including the model's pure dephasing.

    The diagonal is not a population generator; callers propagate populations
    separately with Q and ignore diagonal entries of this array.
    """
    return relaxation_decay(model.rates_per_ns) + model.dephasing_per_ns


# (B,W) positions in the coupled vector and (B,W,W) square matrices.
_BlockBatch = tuple[NDArray[np.int64], NDArray[np.complex128]]


@dataclass(frozen=True)
class _TransferLayout:
    """Shared pair indices, column norms and same-size generator batches."""

    rows: NDArray[np.int64]
    cols: NDArray[np.int64]
    outgoing: NDArray[np.float64]
    batches: tuple[_BlockBatch, ...]


@dataclass(frozen=True)
class CoupledCoherences:
    """Map of the coupled entries of a density, independent of other entries.

    rows and cols select the coupled entries in the (M,M) density.
    batches hold the exact dense maps for independent blocks, grouped by order.
    Independent factors apply decay and phase without transfer. error_weights
    bound the omitted contribution per unit input magnitude, up to the scalar
    allowance scale.
    """

    rows: NDArray[np.int64]
    cols: NDArray[np.int64]
    batches: tuple[_BlockBatch, ...]
    independent: NDArray[np.complex128]
    error_weights: NDArray[np.float64]
    allowance_scale: float

    @property
    def nbytes(self) -> int:
        """Return the byte size of stored indices, factors and block maps."""
        arrays = (self.rows, self.cols, self.independent, self.error_weights)
        return sum(values.nbytes for values in arrays) + sum(
            positions.nbytes + matrices.nbytes for positions, matrices in self.batches
        )

    def apply(self, rho: NDArray[np.complex128], budget: float) -> None:
        """Advance coupled entries in a writable density at the per-segment budget."""
        rows, cols = self.rows, self.cols
        initial = rho[rows, cols]
        if self.error_weights @ np.abs(initial) <= self.allowance_scale * budget:
            rho[rows, cols] = self.independent * initial
        else:
            for positions, matrices in self.batches:
                evolved = matrices @ initial[positions, None]
                rho[rows[positions], cols[positions]] = evolved[..., 0]


@dataclass(frozen=True)
class SecularBathMap:
    """Energy-basis secular generator, excluding Hamiltonian and explicit jumps.

    Unlike the element-wise SecularBath WorkPlan fact in _workload_facts, this
    owner retains common-bath transfer and builds coupled propagation maps.

    population_generator is read-only Q on the M populations, in ns^-1.
    coherence_decay is the read-only (M,M) unshifted decay in ns^-1; ignore its
    diagonal. The common-bath transfer graph and block layout do not depend
    on a segment's shift or duration.
    """

    population_generator: NDArray[np.float64]
    coherence_decay: NDArray[np.float64]
    _transfer_layout: _TransferLayout | None

    def coherence_step(
        self,
        duration_ns: float,
        phase_rate_rad_per_ns: NDArray[np.float64],
        decay_per_ns: NDArray[np.float64],
    ) -> tuple[NDArray[np.complex128], CoupledCoherences | None]:
        """Exponentiate decay, transfer and a constant diagonal Hamiltonian together.

        Supply duration in ns and each pair's signed angular phase rate (M,M)
        in rad/ns (e.g. -2π(E_i-E_j)), and its decay (M,M) in ns^-1 including
        any segment shift. Return pairwise factors (M,M) that equal one on
        coupled entries, and the optional read-only map for exactly those
        entries. The optional map checks the live input against its budget
        before applying transfer. Handle populations separately.
        """
        diagonal = 1j * phase_rate_rad_per_ns - decay_per_ns
        factors = np.exp(duration_ns * diagonal)
        layout = self._transfer_layout
        if layout is None:
            return factors, None
        rows, cols = layout.rows, layout.cols
        values = diagonal[rows, cols]
        independent = factors[rows, cols]
        factors[rows, cols] = 1
        batches = []
        for positions, transfer in layout.batches:
            generator = transfer.copy()
            axis = np.arange(positions.shape[1])
            generator[:, axis, axis] += values[positions]
            matrices = _block_exponentials(duration_ns * generator)
            matrices.setflags(write=False)
            batches.append((positions, matrices))
        transfer_out = layout.outgoing
        # Duhamel: weighted input 1-norm times duration bounds the omitted
        # transfer. Include any positive 1-norm growth rate in the full block
        # (e.g. from rounding), using exp(-growth*t) on the allowance side.
        growth = max(0.0, float(np.max(transfer_out - decay_per_ns[rows, cols])))
        allowance = _TRANSFER_BUDGET_FRACTION * np.exp(-duration_ns * growth)
        weights = duration_ns * transfer_out
        independent.setflags(write=False)
        weights.setflags(write=False)
        return factors, CoupledCoherences(
            rows, cols, tuple(batches), independent, weights, float(allowance)
        )


def _block_exponentials(blocks: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Exponentiate a writable (batch, width, width) stack of coherence blocks.

    Factor out exp(trace(A)/width) before scaling so a shared phase does not
    drive extra squarings. Evaluate the [13/13] Padé approximant with a 1-norm
    bound of 4.25 (Al-Mohy and Higham, SIAM J. Matrix Anal. Appl. 31, 2009).
    This avoids cancellation in SciPy's triangular expm path when diagonal
    entries are nearly degenerate.
    Restore the mean decay at the scaled step to avoid overflow in squaring
    a centered block with very unequal losses. Restore the common phase last
    to avoid squaring its phase error. The loop is over squaring depths, not
    blocks. The input stack is used as scratch.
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


# Baths outlive one preparation but never retain their source.
_BATH_LOCK = Lock()
_SOURCE_BATHS: WeakKeyDictionary[ModelSource, dict[FluxLevel, SecularBathMap]] = (
    WeakKeyDictionary()
)


def cached_secular_bath(source: ModelSource, level: FluxLevel) -> SecularBathMap:
    """Share the immutable bath for the source's physical, unshifted level."""
    model = source.model(level)
    with _BATH_LOCK:
        baths = _SOURCE_BATHS.setdefault(source, {})
        if level not in baths:
            baths[level] = _secular_bath_map(model)
        return baths[level]


def release_source_baths(source: ModelSource) -> None:
    """Discard all bath products for a drained or closed source."""
    with _BATH_LOCK:
        _SOURCE_BATHS.pop(source, None)


def _secular_bath_map(model: SecularModel) -> SecularBathMap:
    """Build Q, element-wise decay and the sparse transfer generator for model.

    Each group contributes its distinct ordered line pairs once. The pair's
    a_i conj(a_j) coefficient sends ρ[s_i,s_j] to ρ[t_i,t_j]. Rates already
    account for the matched-line terms, so Q and decay do not subtract them.
    """
    population, decay = secular_operators(model)
    population.setflags(write=False)
    decay.setflags(write=False)
    transfer = _coherence_transfer(model)
    layout = None if transfer is None else _transfer_layout(transfer, len(decay))
    return SecularBathMap(population, decay, layout)


def _transfer_layout(transfer: csr_matrix, size: int) -> _TransferLayout:
    targets, sources = transfer.nonzero()
    active = np.union1d(targets, sources).astype(np.int64, copy=False)
    local = transfer[active, :][:, active]
    count, labels = connected_components(local.astype(bool), directed=False)
    grouped: dict[int, list[_BlockBatch]] = {}
    indices, outgoing = [], []
    offset = 0
    for block in range(count):
        members = np.flatnonzero(labels == block)
        matrix = local[members, :][:, members].toarray()
        width = len(members)
        positions = np.arange(offset, offset + width, dtype=np.int64)
        grouped.setdefault(width, []).append((positions, matrix))
        indices.append(active[members])
        outgoing.append(np.abs(matrix).sum(axis=0))
        offset += width

    batches = []
    for blocks in grouped.values():
        positions, matrices = zip(*blocks, strict=True)
        positions = np.stack(positions)
        matrices = np.stack(matrices)
        positions.setflags(write=False)
        matrices.setflags(write=False)
        batches.append((positions, matrices))
    # Retain component order for the omission bound's weighted dot product.
    rows, cols = np.divmod(np.concatenate(indices), size)
    transfer_out = np.concatenate(outgoing)
    for values in (rows, cols, transfer_out):
        values.setflags(write=False)
    return _TransferLayout(rows, cols, transfer_out, tuple(batches))


def _coherence_transfer(model: SecularModel) -> csr_matrix | None:
    if not model.coherence_groups:
        return None
    size = len(model.energies_ghz)
    targets, sources, coefficients = [], [], []
    for group in model.coherence_groups:
        for i, (ti, si, ai) in enumerate(group):
            for tj, sj, aj in group[:i]:
                target, source = ti * size + tj, si * size + sj
                value = ai * aj.conjugate()
                targets.extend((target, tj * size + ti))
                sources.extend((source, sj * size + si))
                coefficients.extend((value, value.conjugate()))
    transfer = csr_matrix((coefficients, (targets, sources)), shape=(size**2, size**2))
    transfer.eliminate_zeros()
    return transfer if transfer.nnz else None


def secular_operators(
    model: SecularModel,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Q and total coherence loss for a model, both in inverse ns."""
    return population_generator(model.rates_per_ns), coherence_decay(model)


@dataclass(frozen=True)
class SecularBathODE:
    """Energy-basis derivative terms, excluding Hamiltonian and explicit jumps.

    population_generator is Q on the M populations in ns^-1. coherence_decay
    is the (M,M) decay in ns^-1; its diagonal equals -diag(Q) for packing.
    The aligned transfer arrays give target and source row-major density indices
    and the complex coefficient in ns^-1 for each cross term. All three are
    empty if there is no common-bath transfer or it was omitted.
    """

    population_generator: NDArray[np.float64]
    coherence_decay: NDArray[np.float64]
    transfer_target: NDArray[np.int64]
    transfer_source: NDArray[np.int64]
    transfer_coefficient: NDArray[np.complex128]


def secular_bath_ode(model: SecularModel, *, include_transfer: bool) -> SecularBathODE:
    """Build Q, decay and sparse common-bath terms for a validated model.

    Supply the model at the desired level and shift. Families using the
    element-wise approximation request no transfer. Return newly owned arrays.
    """
    # ADR-0078: assemble secular ODE terms here so kernels share the bath algebra.
    population, decay = secular_operators(model)
    transfer = _coherence_transfer(model) if include_transfer else None
    if transfer is None:
        return SecularBathODE(
            population,
            decay,
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.complex128),
        )
    terms = transfer.tocoo(copy=False)
    return SecularBathODE(
        population,
        decay,
        np.asarray(terms.row, dtype=np.int64),
        np.asarray(terms.col, dtype=np.int64),
        np.asarray(terms.data, dtype=np.complex128),
    )


def secular_half_step(
    model: SecularModel, half_ns: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return new real population and coherence maps for a half-step in ns.

    The caller chooses the half-step duration and owns the mutable arrays.
    """
    generator, decay = secular_operators(model)
    return np.asarray(expm(half_ns * generator), dtype=np.float64), np.exp(
        -half_ns * decay
    )


@njit(nogil=True, cache=True)
def split_step(rho, unitary, populations, coherences):
    """Return one secular half-D/U/half-D step on a joint density matrix.

    populations and coherences are real half-step maps, not generators.
    Diagonal population transfer replaces diagonal coherence damping. Inputs
    remain untouched; the returned matrix is newly owned, without normalization.
    """
    result = rho.copy()
    for half in range(2):
        diagonal = np.diag(result).copy()
        updated = populations.astype(np.complex128) @ diagonal
        result *= coherences
        for i in range(len(result)):
            result[i, i] = updated[i]
        if half == 0:
            result = unitary @ result @ unitary.conj().T
    return result
