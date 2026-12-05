"""Secular bath algebra shared by static, split, modal and ODE propagators.

Population transfer, pair decay and common-bath coherence transfer use the
model's energy basis. Callers supply time steps, Hamiltonian phases and frames.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.sparse import block_diag, csr_matrix
from scipy.sparse.csgraph import connected_components

from ...baths import population_generator
from ..secular import SecularModel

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


@dataclass(frozen=True)
class CoupledCoherences:
    """Map of the coupled entries of a density, independent of other entries.

    rows and cols select the coupled entries in the (M,M) density.
    mapping is their exact complex CSR map. Independent factors apply decay
    and phase without transfer. error_weights bound the omitted contribution
    per unit input magnitude, up to the scalar allowance scale.
    """

    rows: NDArray[np.int64]
    cols: NDArray[np.int64]
    mapping: csr_matrix
    independent: NDArray[np.complex128]
    error_weights: NDArray[np.float64]
    allowance_scale: float

    @property
    def nbytes(self) -> int:
        """Return the byte size of the stored indices and sparse map."""
        mapping = self.mapping
        arrays = (
            self.rows,
            self.cols,
            self.independent,
            self.error_weights,
            mapping.data,
            mapping.indices,
            mapping.indptr,
        )
        return sum(values.nbytes for values in arrays)

    def apply(self, rho: NDArray[np.complex128], budget: float) -> None:
        """Advance coupled entries in a writable density at the per-segment budget."""
        rows, cols = self.rows, self.cols
        initial = rho[rows, cols]
        if self.error_weights @ np.abs(initial) <= self.allowance_scale * budget:
            rho[rows, cols] = self.independent * initial
        else:
            rho[rows, cols] = self.mapping @ initial


@dataclass(frozen=True)
class SecularBathMap:
    """Energy-basis secular generator, excluding Hamiltonian and explicit jumps.

    Unlike the element-wise SecularBath WorkPlan fact in _workload_facts, this
    owner retains common-bath transfer and builds coupled propagation maps.

    population_generator is Q on the M populations, in ns^-1.
    coherence_decay is the (M,M) element-wise decay in ns^-1; ignore its diagonal.
    coherence_transfer is a complex CSR matrix in ns^-1, or None if zero.
    Its rows are the targets and columns the sources of transfer in a C-order
    flattened (M,M) density. It has no entries touching the populations.
    """

    population_generator: NDArray[np.float64]
    coherence_decay: NDArray[np.float64]
    coherence_transfer: csr_matrix | None

    @cached_property
    def _transfer_blocks(
        self,
    ) -> tuple[tuple[NDArray[np.int64], NDArray[np.complex128]], ...]:
        transfer = self.coherence_transfer
        if transfer is None:
            return ()
        targets, sources = transfer.nonzero()
        active = np.union1d(targets, sources).astype(np.int64, copy=False)
        local = transfer[active, :][:, active]
        count, labels = connected_components(local.astype(bool), directed=False)
        blocks = []
        for block in range(count):
            members = np.flatnonzero(labels == block)
            blocks.append((active[members], local[members, :][:, members].toarray()))
        return tuple(blocks)

    def coherence_step(
        self, duration_ns: float, phase_rate_rad_per_ns: NDArray[np.float64]
    ) -> tuple[NDArray[np.complex128], CoupledCoherences | None]:
        """Exponentiate decay, transfer and a constant diagonal Hamiltonian together.

        Supply duration in ns and each pair's signed angular phase rate (M,M)
        in rad/ns (e.g. -2π(E_i-E_j)). Return pairwise factors (M,M) that
        equal one on coupled entries, and the optional read-only map for
        exactly those entries. The optional map checks the live input against
        its budget before applying transfer. Handle populations separately.
        """
        diagonal = 1j * phase_rate_rad_per_ns - self.coherence_decay
        factors = np.exp(duration_ns * diagonal)
        if not self._transfer_blocks:
            return factors, None
        maps, indices, outgoing = [], [], []
        for members, transfer in self._transfer_blocks:
            generator = np.diag(diagonal.flat[members]) + transfer
            maps.append(expm(duration_ns * generator))
            indices.append(members)
            outgoing.append(np.abs(transfer).sum(axis=0))
        coupled = np.concatenate(indices)
        rows, cols = np.divmod(coupled, len(diagonal))
        independent = factors[rows, cols]
        factors[rows, cols] = 1
        transfer_out = np.concatenate(outgoing)
        # Duhamel: weighted input 1-norm times duration bounds the omitted
        # transfer. Include any positive 1-norm growth rate in the full block
        # (e.g. from rounding), using exp(-growth*t) on the allowance side.
        growth = max(
            0.0, float(np.max(transfer_out - self.coherence_decay[rows, cols]))
        )
        allowance = _TRANSFER_BUDGET_FRACTION * np.exp(-duration_ns * growth)
        weights = duration_ns * transfer_out
        mapping = csr_matrix(block_diag(maps))
        arrays = (
            rows,
            cols,
            independent,
            weights,
            mapping.data,
            mapping.indices,
            mapping.indptr,
        )
        for values in arrays:
            values.setflags(write=False)
        return factors, CoupledCoherences(
            rows, cols, mapping, independent, weights, float(allowance)
        )


def secular_bath_map(model: SecularModel) -> SecularBathMap:
    """Build Q, element-wise decay and the sparse transfer generator for model.

    Each group contributes its distinct ordered line pairs once. The pair's
    a_i conj(a_j) coefficient sends ρ[s_i,s_j] to ρ[t_i,t_j]. Rates already
    account for the matched-line terms, so Q and decay do not subtract them.
    """
    return SecularBathMap(
        population_generator(model.rates_per_ns),
        coherence_decay(model),
        _coherence_transfer(model),
    )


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
