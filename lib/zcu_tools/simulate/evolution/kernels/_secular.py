# tolerated(file-size): Bath maps, omission bounds, and warmup types share
# the transfer layout and the same lab-basis half-step fields.
"""Secular bath algebra shared by static, split, modal and ODE propagators.

Population transfer, pair decay and common-bath coherence transfer use the
model's energy basis. Callers supply time steps, Hamiltonian phases and frames.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from threading import Lock
from typing import NamedTuple
from weakref import WeakKeyDictionary

import numpy as np
from numba import types
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ...baths import population_generator
from ...compilation import warmup_njit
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

    def rephased(self, into_current: NDArray[np.complex128]) -> "CoupledCoherences":
        """Express this map in a different gauge of the same energy labels.

        Supply one unit ket phase per label to convert amplitudes from the new
        gauge to the current gauge. The independent factors and input-dependent
        omission bound are unchanged by rephasing.
        """
        phases = into_current[self.rows] * into_current[self.cols].conj()
        batches = []
        for positions, matrices in self.batches:
            phase = phases[positions]
            phased = phase.conj()[..., None] * matrices * phase[:, None, :]
            phased.setflags(write=False)
            batches.append((positions, phased))
        return CoupledCoherences(
            self.rows,
            self.cols,
            tuple(batches),
            self.independent,
            self.error_weights,
            self.allowance_scale,
        )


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

    @classmethod
    def for_model(cls, model: SecularModel) -> "SecularBathMap":
        """Build an uncached bath when standalone diagnostics or playback have no ModelSource."""
        return _secular_bath_map(model)

    def population_step(self, duration_ns: float) -> NDArray[np.float64]:
        """Return a new column-convention population map exp(Q * duration_ns)."""
        return _population_step(self.population_generator, duration_ns)

    def split_rates(self, model: SecularModel) -> "SecularSplitRates":
        """Return guard rates for the bath and this model's (possibly shifted) energies.

        model must come from the same physical bath. Energies are in GHz;
        its dephasing can include segment shifts. No drive or density is read.
        """
        q = self.population_generator
        rate = float(max((-q.diagonal()).max(), model.dephasing_per_ns.max()))
        layout = self._transfer_layout
        if layout is None:
            return SecularSplitRates(rate)
        decay = coherence_decay(model)
        dissipator = max(_spectral_norm_bound(q), float(decay.max()))
        angular = 2 * np.pi * model.energies_ghz
        phases = angular[layout.rows] - angular[layout.cols]
        transfer, free_comm, free_double_comm = _transfer_commutator_bounds(
            layout, phases
        )
        return SecularSplitRates(
            rate,
            dissipator,
            transfer,
            float(np.ptp(angular)),
            free_comm,
            free_double_comm,
        )

    def gate_split_rate(self, model: SecularModel) -> float:
        """Return the single-tone gate segment proxy in ns⁻¹.

        Take the max of outgoing rate and total pair loss in this bath's
        possibly shifted model. This proxy does not include coherence transfer.
        """
        return float(
            max(
                (-self.population_generator.diagonal()).max(),
                coherence_decay(model).max(),
            )
        )

    def transfer_detuning_ghz(self, model: SecularModel) -> float:
        """Return the largest Bohr-frequency gap joined by transfer, in GHz.

        Use this bath's possibly shifted model, or return zero with no transfer.
        Only pairs directly coupled by the nonzero bath generator count.
        """
        layout = self._transfer_layout
        if layout is None:
            return 0.0
        energy = model.energies_ghz
        gaps = energy[layout.rows] - energy[layout.cols]
        largest = 0.0
        for positions, transfer in layout.batches:
            block = gaps[positions]
            detuning = np.abs(block[..., None] - block[:, None, :])
            largest = np.maximum(
                largest, np.max(detuning, where=transfer != 0, initial=0)
            )
        return float(largest)

    def driven_half_step(
        self,
        model: SecularModel,
        half_ns: float,
        duration_ns: float,
        budget: float | None,
    ) -> "LabBathStep":
        """Build a lab half-step for this bath's possibly shifted driven row.

        half_ns is the bath step length in ns and duration_ns is the full row
        time in ns. None retains transfer; a finite budget omits it only when
        the whole-row trace-norm error bound fits 1% of that allowance.
        """
        step = self.lab_step(model, half_ns)
        if (
            budget is None
            or not len(step.blocks.rows)
            or step.includes_transfer(np.asarray(duration_ns), budget)
        ):
            return step
        return LabBathStep(
            step.populations, step.decay, _empty_coherence_blocks(), step.transfer_rate
        )

    def lab_generator(self, model: SecularModel) -> "LabBathGenerator":
        """Resolve this physical bath with the possibly shifted model's decay."""
        loss = coherence_decay(model)
        loss.setflags(write=False)
        return LabBathGenerator(self.population_generator, loss, self._transfer_layout)

    def lab_step(self, model: SecularModel, half_ns: float) -> "LabBathStep":
        """Build a phase-free map for half_ns ns in this bath's energy basis.

        Use a model from the same physical bath, with any segment dephasing
        shift applied. Both (M,M) arrays and all packed block arrays are
        read-only. Coupled blocks replace elementwise decay on their entries;
        they are empty only when there is no transfer. This step does not
        budget away transfer or include Hamiltonian phase.
        """
        return _lab_step(
            self.population_generator,
            coherence_decay(model),
            self._transfer_layout,
            half_ns,
        )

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
        diagonal = np.asarray(
            1j * phase_rate_rad_per_ns - decay_per_ns, dtype=np.complex128
        )
        factors = np.exp(duration_ns * diagonal)
        layout = self._transfer_layout
        if layout is None:
            return factors, None
        rows, cols = layout.rows, layout.cols
        batches = _constant_blocks(layout, duration_ns, diagonal[rows, cols])
        return factors, _coupled_map(
            layout, duration_ns, decay_per_ns, factors, batches
        )

    def ramp_coherence_step(
        self,
        knots_ns: NDArray[np.float64],
        phase_rad: NDArray[np.float64],
        phase_rate: Callable[[float], NDArray[np.float64]],
        decay_per_ns: NDArray[np.float64],
        budget: float,
    ) -> tuple[NDArray[np.complex128], CoupledCoherences | None]:
        """Build a secular coherence map with a time-dependent diagonal Hamiltonian.

        Supply strictly increasing absolute time knots, integrated signed ket
        phases (M,), and a signed ket phase-rate callback (M,) in rad/ns. Supply
        (M,M) pair decay including any shift, and a positive segment budget.
        The phase rate must be smooth between knots, in the bath's transported
        gauge. Scalar factors use the supplied phase integral, with one on
        coupled entries. The optional map advances precisely those entries.
        Successive map refinements must agree to budget/10 in max row-sum norm;
        otherwise raise RuntimeError. Population and endpoint gauges are separate.
        """
        duration = float(knots_ns[-1] - knots_ns[0])
        pair_phase = phase_rad[:, None] - phase_rad[None, :]
        factors = np.exp(1j * pair_phase - duration * decay_per_ns)
        layout = self._transfer_layout
        if layout is None:
            return factors, None
        previous = None
        for subdivisions in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            steps_ns, rates = _ramp_stages(
                knots_ns, subdivisions, phase_rad, phase_rate
            )
            batches = _ordered_blocks(layout, steps_ns, rates, decay_per_ns)
            if previous is not None and all(
                np.max(np.abs(current - old).sum(axis=-1)) <= budget / 10
                for (_, old), (_, current) in zip(previous, batches, strict=True)
            ):
                return factors, _coupled_map(
                    layout, duration, decay_per_ns, factors, batches
                )
            previous = batches
        raise RuntimeError(
            "secular ramp coherence map did not converge at 4096 steps per knot interval"
        )


def _constant_blocks(
    layout: _TransferLayout, duration_ns: float, diagonal: NDArray[np.complex128]
) -> tuple[_BlockBatch, ...]:
    batches = []
    for positions, transfer in layout.batches:
        generator = transfer.copy()
        axis = np.arange(positions.shape[1])
        generator[:, axis, axis] += diagonal[positions]
        batches.append((positions, _block_exponentials(duration_ns * generator)))
    return tuple(batches)


def _coupled_map(
    layout: _TransferLayout,
    duration_ns: float,
    decay_per_ns: NDArray[np.float64],
    factors: NDArray[np.complex128],
    batches: tuple[_BlockBatch, ...],
) -> CoupledCoherences:
    rows, cols = layout.rows, layout.cols
    independent = factors[rows, cols]
    factors[rows, cols] = 1
    # Duhamel: weighted input 1-norm times duration bounds omitted transfer.
    # The imaginary phase rate does not enter the 1-norm growth bound.
    outgoing = layout.outgoing
    growth = max(0.0, float(np.max(outgoing - decay_per_ns[rows, cols])))
    allowance = _TRANSFER_BUDGET_FRACTION * np.exp(-duration_ns * growth)
    weights = duration_ns * outgoing
    for _, matrices in batches:
        matrices.setflags(write=False)
    independent.setflags(write=False)
    weights.setflags(write=False)
    return CoupledCoherences(
        rows, cols, batches, independent, weights, float(allowance)
    )


def _ramp_stages(
    knots_ns: NDArray[np.float64],
    subdivisions: int,
    phase_rad: NDArray[np.float64],
    phase_rate: Callable[[float], NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return half-step durations and signed ket phase rates in time order.

    CF4 is the fourth-order commutator-free Magnus method.
    """
    edges = np.linspace(knots_ns[:-1], knots_ns[1:], subdivisions + 1, axis=1)
    left, right = edges[:, :-1].ravel(), edges[:, 1:].ravel()
    widths = right - left
    center = left + widths / 2
    offset = widths / np.sqrt(12)
    early = np.asarray([phase_rate(float(t)) for t in center - offset])
    late = np.asarray([phase_rate(float(t)) for t in center + offset])
    mean = (early + late) / 2
    skew = (late - early) / np.sqrt(3)
    # Match the independently integrated phase so coupled and scalar parts
    # correspond to one common channel, even when the transfer is omitted.
    mean += (phase_rad - widths @ mean) / widths.sum()
    # Each of the two chronological exponentials has positive bath duration.
    stages = np.stack([mean - skew, mean + skew], axis=1).reshape(-1, len(phase_rad))
    return np.repeat(widths / 2, 2), stages


def _ordered_blocks(
    layout: _TransferLayout,
    steps_ns: NDArray[np.float64],
    rates: NDArray[np.float64],
    decay_per_ns: NDArray[np.float64],
) -> tuple[_BlockBatch, ...]:
    """Multiply each block's step maps in time order, with later maps on the left."""
    rows, cols = layout.rows, layout.cols
    diagonals = 1j * (rates[:, rows] - rates[:, cols]) - decay_per_ns[rows, cols]
    result = tuple(
        (positions, np.eye(positions.shape[1], dtype=complex))
        for positions, _ in layout.batches
    )
    for step, diagonal in zip(steps_ns, diagonals, strict=True):
        current = _constant_blocks(layout, float(step), diagonal)
        result = tuple(
            (positions, matrix @ previous)
            for (positions, matrix), (_, previous) in zip(current, result, strict=True)
        )
    return result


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


def _transfer_components(transfer: csr_matrix) -> Iterator[NDArray[np.int64]]:
    targets, sources = transfer.nonzero()
    active = np.union1d(targets, sources).astype(np.int64, copy=False)
    local = transfer[active, :][:, active]
    count, labels = connected_components(local.astype(bool), directed=False)
    for block in range(count):
        indices = active[labels == block]
        indices.setflags(write=False)
        yield indices


def _transfer_layout(transfer: csr_matrix, size: int) -> _TransferLayout:
    grouped: dict[int, list[_BlockBatch]] = {}
    indices, outgoing = [], []
    offset = 0
    for members in _transfer_components(transfer):
        matrix = transfer[members, :][:, members].toarray()
        width = len(members)
        positions = np.arange(offset, offset + width, dtype=np.int64)
        grouped.setdefault(width, []).append((positions, matrix))
        indices.append(members)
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

    def coupled_indices(self) -> Iterator[NDArray[np.int64]]:
        """Yield read-only row-major indices per weak transfer component.

        Skip isolated entries and do not form dense matrices.
        """
        if self.transfer_coefficient.size:
            yield from _transfer_components(self._transfer_matrix())

    def coupled_blocks(
        self,
    ) -> Iterator[tuple[NDArray[np.int64], NDArray[np.complex128]]]:
        """Yield the same components with writable dense recycling matrices.

        Each matrix is ordered by its row-major indices. It excludes diagonal
        decay and Hamiltonian phases.
        """
        if self.transfer_coefficient.size:
            transfer = self._transfer_matrix()
            for indices in _transfer_components(transfer):
                yield indices, transfer[indices, :][:, indices].toarray()

    def _transfer_matrix(self) -> csr_matrix:
        size = self.coherence_decay.size
        return csr_matrix(
            (self.transfer_coefficient, (self.transfer_target, self.transfer_source)),
            shape=(size, size),
        )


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


# Like constant-sector layout scratch, retain at most one product up to 1 MiB.
_MAX_RETAINED_ODE_BYTES = 1024**2


class SecularBathODEReuse:
    """Exact, bounded publication of full ODE baths within one WorkPlan."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._last: tuple[tuple[str, FluxLevel], SecularBathODE] | None = None

    def for_model(self, model: SecularModel) -> SecularBathODE:
        """Return a read-only bath at this model's exact content and level.

        The transfer policy is always full, including common-bath cross terms.
        One immutable publication is retained; an oversized bath is returned
        without replacing it. Concurrent misses may build independently.
        """
        identity = (model.content_identity, model.level)
        with self._lock:
            if self._last is not None and self._last[0] == identity:
                return self._last[1]

        bath = secular_bath_ode(model, include_transfer=True)
        target = bath.transfer_target.copy()
        source = bath.transfer_source.copy()
        coefficient = bath.transfer_coefficient.copy()
        # Q/loss are already owned; detach the COO-derived arrays so retained
        # bytes cannot include a larger sparse allocation backing a view.
        arrays = (
            bath.population_generator,
            bath.coherence_decay,
            target,
            source,
            coefficient,
        )
        for array in arrays:
            array.setflags(write=False)
        publication = SecularBathODE(*arrays)
        if sum(array.nbytes for array in arrays) <= _MAX_RETAINED_ODE_BYTES:
            with self._lock:
                self._last = identity, publication
        return publication


def common_frame_dressing_rate(model: SecularModel) -> float:
    """Return the common-frame SW dressing scale in ns⁻¹ before grouped transfer.

    This is the sum of the largest outgoing rate and the largest pure
    dephasing rate in the supplied model, including any dephasing shift.
    """
    return float(
        np.max(model.rates_per_ns.sum(axis=0)) + np.max(model.dephasing_per_ns)
    )


@dataclass(frozen=True)
class SecularSplitRates:
    """Secular scalars for calibrated Strang estimates in the lab energy basis.

    rate is the legacy max of outgoing relaxation and pure dephasing. The
    other fields bound the Hilbert–Schmidt induced norms of the split bath D,
    transfer T, free Hamiltonian Liouvillian H₀, and [H₀,T], [H₀,[H₀,T]].
    Those five bounds are only needed for grouped baths.
    """

    rate: float
    dissipator: float = 0.0
    transfer: float = 0.0
    free: float = 0.0
    free_comm: float = 0.0
    free_double_comm: float = 0.0

    def transfer_defect(
        self,
        drive: float,
        drive_derivative: float,
        *,
        step_ns: float | None = None,
    ) -> float:
        """Estimate the transfer part of the Strang defect for a frozen envelope.

        drive and drive_derivative bound the driven Hamiltonian Liouvillian
        and its time derivative, in ns⁻¹ and ns⁻². With a known positive step_ns,
        cap the drive-dependent unitary term by a finite-step quadrature bound.
        Multiply the coefficient by duration times step squared. The full
        estimate is calibrated, not a finite-step accuracy certificate.
        """
        d, t, c = self.dissipator, self.transfer, self.free_comm
        # [H₀,D]=0. Expanding the two nested commutators of Strang and
        # applying Jacobi to [H₀,[drive,T]] leaves only the terms below.
        bath_nested = 2 * (d + t) * c + 4 * t * (2 * d + t) * drive
        driven = 4 * drive * (c + (self.free + drive) * t)
        derivative = 2 * t * drive_derivative
        if step_ns is not None:
            # ADR-0078: cap the driven term by the fixed-step bound; keep free detuning.
            # To first order in the bath the two half-steps use endpoint
            # trapezoid quadrature of T in the interaction picture. Anchor both
            # the driven and free pictures at the step midpoint. At offset s
            # their transfer operators differ by at most 2 |s| ||V|| ||T||.
            # The integral and endpoints give (1/2 + 1) h² ||V|| ||T||.
            return (
                bath_nested / 24
                + self.free_double_comm / 12
                + min((driven + derivative) / 12, 1.5 * t * drive / step_ns)
            )
        return bath_nested / 24 + (self.free_double_comm + driven + derivative) / 12


def _spectral_norm_bound(matrices: NDArray[np.float64]) -> float:
    # The largest sqrt(||A||₁ ||A||∞), also valid for a stack of disjoint blocks.
    absolute = np.abs(matrices)
    return float(
        np.sqrt(
            absolute.sum(axis=-1).max(axis=-1) * absolute.sum(axis=-2).max(axis=-1)
        ).max()
    )


def _transfer_commutator_bounds(
    layout: _TransferLayout, phases: NDArray[np.float64]
) -> tuple[float, float, float]:
    transfer = comm = double_comm = 0.0
    for positions, matrices in layout.batches:
        values = np.abs(matrices)
        gaps = phases[positions]
        detuning = np.abs(gaps[..., None] - gaps[:, None, :])
        transfer = max(transfer, _spectral_norm_bound(values))
        comm = max(comm, _spectral_norm_bound(values * detuning))
        double_comm = max(double_comm, _spectral_norm_bound(values * detuning**2))
    return transfer, comm, double_comm


class CoherenceBlocks(NamedTuple):
    """Disjoint contiguous blocks for phase-free playback.

    rows and cols select the entries of each block in density order; offsets
    delimit these blocks (starting at zero). values concatenates the square
    block matrices in C order. Empty rows mean no transfer.
    """

    rows: NDArray[np.int64]
    cols: NDArray[np.int64]
    offsets: NDArray[np.int64]
    values: NDArray[np.complex128]


class LabBathStep(NamedTuple):
    """Immutable population, pair decay and coupled maps for a lab-basis step.

    populations is the (M,M) column map for populations. decay is the (M,M)
    array of factors for coherences; ignore its diagonal. blocks supplies
    replacement maps for the coupled entries, not an additive correction.
    transfer_rate bounds the trace-norm error of omitting transfer per ns of
    bath evolution, for any density. Use the entire driven segment's duration.
    """

    populations: NDArray[np.float64]
    decay: NDArray[np.float64]
    blocks: CoherenceBlocks
    transfer_rate: float

    @property
    def nbytes(self) -> int:
        """Return the bytes of the arrays held by this step."""
        return sum(
            array.nbytes for array in (self.populations, self.decay, *self.blocks)
        )

    @property
    def has_transfer(self) -> bool:
        """Return whether this step maps any coupled coherence blocks."""
        return bool(len(self.blocks.rows))

    def apply_scalar(self, state: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """Return a new density after a step with no coupled coherence blocks."""
        diagonal = self.populations @ np.diag(state)
        result = state * self.decay
        np.fill_diagonal(result, diagonal)
        return result

    def includes_transfer(
        self, duration_ns: NDArray[np.float64], budget: float
    ) -> NDArray[np.bool_]:
        """Select entire segments that cannot omit transfer within 1% of budget."""
        # ADR-0078: omit only if the whole-segment error bound fits 1% of its budget.
        return duration_ns * self.transfer_rate > _TRANSFER_BUDGET_FRACTION * budget


_COHERENCE_INDICES = types.Array(types.int64, 1, "C", readonly=True)
_COHERENCE_VALUES = types.Array(types.complex128, 1, "C", readonly=True)
COHERENCE_BLOCKS_TYPE = types.NamedTuple(
    (_COHERENCE_INDICES,) * 3 + (_COHERENCE_VALUES,), CoherenceBlocks
)
_BATH_MATRIX = types.Array(types.float64, 2, "C", readonly=True)
LAB_BATH_STEP_TYPE = types.NamedTuple(
    (_BATH_MATRIX, _BATH_MATRIX, COHERENCE_BLOCKS_TYPE, types.float64), LabBathStep
)
_READONLY_UNITARY = types.Array(types.complex128, 2, "C", readonly=True)
_LAB_FRAMES = types.UniTuple(types.complex128[::1], 2)


def _population_step(generator: NDArray[np.float64], ns: float) -> NDArray[np.float64]:
    return np.asarray(expm(ns * generator), dtype=np.float64)


@dataclass(frozen=True)
class LabBathGenerator:
    """Phase-free bath for variable step lengths, with segment shifts resolved.

    Q and the transfer layout are borrowed from SecularBathMap. Loss includes
    any dephasing shift; no Hamiltonian or initial density enters the maps.
    """

    population_generator: NDArray[np.float64]
    loss: NDArray[np.float64]
    _transfer_layout: _TransferLayout | None

    @property
    def has_transfer(self) -> bool:
        return self._transfer_layout is not None

    def scalar_maps(self, ns: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return new (M,M) real population and coherence maps for ns of bath time.

        The first maps a column of populations. The second multiplies
        off-diagonal entries; ignore its diagonal. Neither map includes
        Hamiltonian phase. This drops coherence transfer even when present.
        Use it only without transfer or after the caller has justified omission;
        otherwise use step().
        """
        return _population_step(self.population_generator, ns), np.exp(-ns * self.loss)

    def step(self, ns: float) -> LabBathStep:
        """Build a read-only map; coupled blocks replace decay on their entries."""
        return _lab_step(
            self.population_generator, self.loss, self._transfer_layout, ns
        )


def _lab_step(
    generator: NDArray[np.float64],
    loss: NDArray[np.float64],
    layout: _TransferLayout | None,
    ns: float,
) -> LabBathStep:
    population = _population_step(generator, ns)
    decay = np.exp(-ns * loss)
    blocks, rate = _lab_coherence_blocks(layout, loss, ns)
    for array in (population, decay, *blocks):
        array.setflags(write=False)
    return LabBathStep(population, decay, blocks, rate)


def _empty_coherence_blocks() -> CoherenceBlocks:
    indices = np.empty(0, dtype=np.int64)
    blocks = CoherenceBlocks(
        indices, indices, np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.complex128)
    )
    for array in blocks:
        array.setflags(write=False)
    return blocks


def _lab_coherence_blocks(
    layout: _TransferLayout | None, loss: NDArray[np.float64], duration_ns: float
) -> tuple[CoherenceBlocks, float]:
    if layout is None:
        return _empty_coherence_blocks(), 0.0
    rows, cols = layout.rows, layout.cols
    diagonal = np.asarray(-loss[rows, cols], dtype=np.complex128)
    batches = _constant_blocks(layout, duration_ns, diagonal)
    order = np.concatenate([positions.ravel() for positions, _ in batches])
    widths = np.concatenate(
        [
            np.full(len(positions), positions.shape[1], dtype=np.int64)
            for positions, _ in batches
        ]
    )
    blocks = CoherenceBlocks(
        rows[order],
        cols[order],
        np.r_[0, np.cumsum(widths)],
        np.concatenate([matrix.ravel() for _, matrix in batches]),
    )
    # |rho[i,j]| <= (rho[i,i] + rho[j,j])/2. Sum by source label using
    # Hermitian symmetry, then use trace(rho)=1. Duhamel and trace-norm
    # contraction through the bath and unitaries add these bounds in time.
    rate = float(np.bincount(rows, weights=layout.outgoing).max())
    return blocks, rate


@warmup_njit("(COHERENCE_BLOCKS_TYPE, int64)", nogil=True)
def power_coherence_blocks(blocks, count):
    """Return the disjoint-block map composed count times for a frozen block."""
    values = np.empty_like(blocks.values)
    base = 0
    for block in range(len(blocks.offsets) - 1):
        width = blocks.offsets[block + 1] - blocks.offsets[block]
        end = base + width * width
        matrix = blocks.values[base:end].reshape(width, width)
        values[base:end] = np.linalg.matrix_power(matrix, count).ravel()
        base = end
    return values


@warmup_njit(
    "(complex128[:, ::1], _BATH_MATRIX, COHERENCE_BLOCKS_TYPE, _COHERENCE_VALUES)",
    "(complex128[:, ::1], _BATH_MATRIX, COHERENCE_BLOCKS_TYPE, Optional(_COHERENCE_VALUES))",
    nogil=True,
)
def apply_lab_coherences(rho, decay, blocks, values):
    """Apply decay in place, replacing coupled entries with the supplied block powers."""
    initial = np.empty(len(blocks.rows), dtype=np.complex128)
    for i in range(len(initial)):
        initial[i] = rho[blocks.rows[i], blocks.cols[i]]
    rho *= decay
    base = 0
    for block in range(len(blocks.offsets) - 1):
        start, end = blocks.offsets[block], blocks.offsets[block + 1]
        for i in range(start, end):
            value = 0j
            for j in range(start, end):
                value += values[base] * initial[j]
                base += 1
            rho[blocks.rows[i], blocks.cols[i]] = value


class GateBathBatch(NamedTuple):
    """Key-aligned half steps for compiled split gate playback.

    Populations, decay and transfer rates are stacked by key. blocks concatenates
    the sparse maps; bounds holds the boundaries in entries, offsets and values.
    Each key's block offsets are relative to the start of that key's entries.
    """

    populations: NDArray[np.float64]
    decay: NDArray[np.float64]
    blocks: CoherenceBlocks
    bounds: NDArray[np.int64]
    transfer_rates: NDArray[np.float64]

    @property
    def nbytes(self) -> int:
        """Return bytes owned by the stacked maps and sparse indices."""
        return sum(
            a.nbytes
            for a in (
                self.populations,
                self.decay,
                *self.blocks,
                self.bounds,
                self.transfer_rates,
            )
        )

    @classmethod
    def pack(cls, steps: list[LabBathStep]) -> "GateBathBatch":
        """Stack selected half-steps in key order as a read-only compiled payload."""
        bounds = np.zeros((len(steps) + 1, 3), dtype=np.int64)
        for key, step in enumerate(steps):
            block = step.blocks
            bounds[key + 1] = bounds[key] + (
                len(block.rows),
                len(block.offsets),
                len(block.values),
            )
        if len(steps) == 1:
            step = steps[0]
            populations, decay, blocks = (
                step.populations[None],
                step.decay[None],
                step.blocks,
            )
        else:
            populations = np.stack([step.populations for step in steps])
            decay = np.stack([step.decay for step in steps])
            blocks = CoherenceBlocks(
                np.concatenate([step.blocks.rows for step in steps]),
                np.concatenate([step.blocks.cols for step in steps]),
                np.concatenate([step.blocks.offsets for step in steps]),
                np.concatenate([step.blocks.values for step in steps]),
            )
        transfer_rates = np.array([step.transfer_rate for step in steps])
        for array in (populations, decay, *blocks, bounds, transfer_rates):
            array.setflags(write=False)
        return cls(populations, decay, blocks, bounds, transfer_rates)


_BATH_BATCH_MATRICES = types.Array(types.float64, 3, "C", readonly=True)
GATE_BATH_BATCH_TYPE = types.NamedTuple(
    (
        _BATH_BATCH_MATRICES,
        _BATH_BATCH_MATRICES,
        COHERENCE_BLOCKS_TYPE,
        types.Array(types.int64, 2, "C", readonly=True),
        types.Array(types.float64, 1, "C", readonly=True),
    ),
    GateBathBatch,
)


@warmup_njit("(GATE_BATH_BATCH_TYPE, int64)", nogil=True)
def gate_bath_at(baths: GateBathBatch, key: int) -> LabBathStep:
    """Return the LabBathStep at key in the packed GateBathBatch."""
    first, last = baths.bounds[key], baths.bounds[key + 1]
    blocks = baths.blocks
    return LabBathStep(
        baths.populations[key],
        baths.decay[key],
        CoherenceBlocks(
            blocks.rows[first[0] : last[0]],
            blocks.cols[first[0] : last[0]],
            blocks.offsets[first[1] : last[1]],
            blocks.values[first[2] : last[2]],
        ),
        baths.transfer_rates[key],
    )


@warmup_njit(
    "(complex128[:, ::1], COHERENCE_BLOCKS_TYPE, complex128[::1])",
    nogil=True,
)
def _phase_coupled_entries(rho, blocks, into_lab):
    for i in range(len(blocks.rows)):
        row, col = blocks.rows[i], blocks.cols[i]
        rho[row, col] *= into_lab[row] * into_lab[col].conjugate()


@warmup_njit(
    "(complex128[:, ::1], complex128[:, ::1], LAB_BATH_STEP_TYPE, Omitted(None))",
    "(complex128[:, :], complex128[:, ::1], LAB_BATH_STEP_TYPE, Omitted(None))",
    "(complex128[:, ::1], _READONLY_UNITARY, LAB_BATH_STEP_TYPE, Omitted(None))",
    "(complex128[:, ::1], complex128[:, ::1], LAB_BATH_STEP_TYPE, _LAB_FRAMES)",
    "(complex128[:, ::1], _READONLY_UNITARY, LAB_BATH_STEP_TYPE, _LAB_FRAMES)",
    nogil=True,
)
def split_lab_bath_step(rho, unitary, half_step: LabBathStep, frames=None):
    """Return half bath, unitary conjugation, half bath on a newly owned density.

    Supply a LabBathStep built for half the duration of the unitary step.
    In a rotating frame supply the into-lab ket phases at the start and end
    of the unitary. Only coupled coherences need to change frame; populations
    and scalar decay commute with it. The input density is untouched.
    """
    populations, decay, blocks = (
        half_step.populations,
        half_step.decay,
        half_step.blocks,
    )
    result = rho.copy()
    for half in range(2):
        diagonal = np.diag(result).copy()
        updated = populations.astype(np.complex128) @ diagonal
        if not len(blocks.rows):
            result *= decay
        elif frames is None:
            apply_lab_coherences(result, decay, blocks, blocks.values)
        else:
            frame = frames[half]
            _phase_coupled_entries(result, blocks, frame)
            apply_lab_coherences(result, decay, blocks, blocks.values)
            _phase_coupled_entries(result, blocks, frame.conj())
        for i in range(len(result)):
            result[i, i] = updated[i]
        if half == 0:
            result = unitary @ result @ unitary.conj().T
    return result
