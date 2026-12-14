"""Adiabatic transport with secular relaxation along continuous flux samples."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray
from scipy.special import roots_legendre

from ..kernel import ApplyContext, GuardResult, KernelContext, Prepared, SegmentTable
from ..secular import FluxExpansion, ModelSource
from ._flux_expansion import TERM_KINDS, PackedExpansion, flux_hamiltonian
from ._secular import CoupledCoherences, cached_secular_bath, coherence_decay


def _waveform(table: SegmentTable, row: int):
    waveform = table.flux_waveform
    if waveform is None:
        raise ValueError("adiabatic transport requires a flux waveform")
    point = table.timeline[row]
    if (
        table.flux_waveform_available is not None
        and not table.flux_waveform_available[point]
    ):
        raise ValueError("adiabatic transport requires samples for this timeline")
    begin, end = waveform.offsets[point : point + 2]
    return waveform.time_ns[begin:end], waveform.flux[begin:end]


def _pack_expansion(expansion: FluxExpansion, width: int) -> PackedExpansion:
    """Pack a row's fixed-coordinate expansion once; reject missing flux columns."""
    if any(term.loop >= width for term in expansion.terms):
        raise ValueError("flux expansion loop exceeds waveform width")
    return PackedExpansion(
        expansion.static,
        np.array(
            [term.matrix for term in expansion.terms], dtype=np.complex128
        ).reshape((-1, *expansion.static.shape)),
        np.array([term.loop for term in expansion.terms], dtype=np.int64),
        np.array(
            [TERM_KINDS.index(term.kind) for term in expansion.terms], dtype=np.int64
        ),
    )


def row_basis(
    table: SegmentTable, row: int, source: ModelSource, *, end: bool
) -> NDArray[np.complex128]:
    """Return canonical instantaneous eigenvectors at a continuous row boundary.

    table/row identify one global row with available absolute-Phi0 samples.
    source supplies the exact fixed-coordinate FluxExpansion. end=False selects
    start_ns; True selects start_ns+duration_ns. Samples interpolate linearly
    and hold their first/last values outside support. Returned unitary columns
    are ascending-energy numpy eigh vectors in fixed coordinates. The kernel
    uses this same gauge for its input/output densities; the scheduler converts
    only at the outer boundaries, not through intervening quantized baths.
    No input is mutated. Missing samples/expansion or bad loop widths raise
    ValueError; eigensolver failures propagate.
    """
    times, flux = _waveform(table, row)
    time = float(table.start_ns[row] + (table.duration_ns[row] if end else 0))
    expansion = _pack_expansion(source.flux_expansion(), flux.shape[1])
    return np.linalg.eigh(flux_hamiltonian(expansion, times, flux, time))[1]


def _transport(expansion, times, flux, knots, order):
    _, previous = np.linalg.eigh(flux_hamiltonian(expansion, times, flux, knots[0]))
    vectors = previous
    resolved = True
    for left, right in zip(knots[:-1], knots[1:], strict=True):
        for time in np.linspace(left, right, order + 1)[1:]:
            _, vectors = np.linalg.eigh(flux_hamiltonian(expansion, times, flux, time))
            overlap = np.sum(previous.conj() * vectors, axis=0)
            magnitude = np.abs(overlap)
            if np.any(magnitude < 0.25):
                resolved = False
            # A vanishing overlap requires refinement, never a fabricated phase.
            if np.any(magnitude == 0):
                return np.ones(previous.shape[1], dtype=complex), False
            previous = vectors * (overlap.conj() / magnitude)
    # Compare the transported endpoint with its canonical model eigenbasis.
    return np.sum(vectors.conj() * previous, axis=0), resolved


def _integrate(expansion, times, flux, knots, order):
    nodes, weights = roots_legendre(order)
    integral = np.zeros(len(expansion.static))
    for left, right in zip(knots[:-1], knots[1:], strict=True):
        half = (right - left) / 2
        sample_times = (right + left) / 2 + half * nodes
        for time, weight in zip(sample_times, weights, strict=True):
            energy, _ = np.linalg.eigh(flux_hamiltonian(expansion, times, flux, time))
            integral += half * weight * energy
    phase, resolved = _transport(expansion, times, flux, knots, order)
    return integral, phase, resolved


def _phases(expansion, times, flux, knots, budget):
    previous = None
    previous_phase = None
    for order in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        integral, phase, resolved = _integrate(expansion, times, flux, knots, order)
        corrected = phase
        if resolved and previous_phase is not None:
            # Uniform overlap transport has second-order phase error. Richardson
            # cancellation avoids thousands of nodes for a complex Berry phase.
            corrected = phase * np.exp(1j * np.angle(phase * previous_phase.conj()) / 3)
        value = np.exp(-2j * np.pi * (integral[:, None] - integral[None, :]))
        value *= corrected[:, None] * corrected.conj()[None, :]
        if (
            resolved
            and previous is not None
            and np.max(np.abs(value - previous)) <= budget * 0.1
        ):
            return integral, corrected
        previous = value if resolved and previous_phase is not None else None
        previous_phase = phase if resolved else None
    raise RuntimeError(
        "adiabatic phase/gauge quadrature did not converge at 4096 nodes per knot interval"
    )


def _row_map(
    table: SegmentTable, row: int, context: KernelContext
) -> tuple[NDArray[np.float64], NDArray[np.complex128], CoupledCoherences | None]:
    source = context.source
    times, flux = _waveform(table, row)
    level = tuple(int(v) for v in table.level[row])
    model = source.model(level)
    bath = cached_secular_bath(source, level)
    content = table.shift(row)
    shifted = source.shifted_model(level, content)
    energy_shift = shifted.energies_ghz - model.energies_ghz
    decay = coherence_decay(shifted) if content else bath.coherence_decay
    duration = float(table.duration_ns[row])
    start = float(table.start_ns[row])
    stop = start + duration
    knots = np.r_[start, times[(times > start) & (times < stop)], stop]
    expansion = _pack_expansion(source.flux_expansion(), flux.shape[1])
    integral, geometric = _phases(expansion, times, flux, knots, context.budget)

    def phase_rate(time_ns: float) -> NDArray[np.float64]:
        energies = np.linalg.eigvalsh(flux_hamiltonian(expansion, times, flux, time_ns))
        return -2 * np.pi * (energies + energy_shift)

    phase_rad = -2 * np.pi * (integral + duration * energy_shift)
    factors, coupled = bath.ramp_coherence_step(
        knots, phase_rad, phase_rate, decay, context.budget
    )
    if coupled is not None:
        # Anchor the transported bath gauge to the physical row level. The
        # scheduler supplies canonical start/end gauges, not the bath gauge.
        start_basis = np.linalg.eigh(flux_hamiltonian(expansion, times, flux, start))[1]
        overlap = np.sum(model.eigenvectors.conj() * start_basis, axis=0)
        magnitude = np.abs(overlap)
        if np.any(magnitude == 0):
            raise RuntimeError(
                "adiabatic ramp cannot align its start gauge to the row bath"
            )
        coupled = coupled.in_transport_gauge(overlap / magnitude)
    factors *= geometric[:, None] * geometric.conj()[None, :]
    return bath.population_step(duration), factors, coupled


@dataclass(frozen=True)
class _Prepared:
    populations: NDArray[np.float64]
    factors: NDArray[np.complex128]
    coupled: tuple[CoupledCoherences | None, ...]

    @property
    def nbytes(self) -> int:
        return (
            self.populations.nbytes
            + self.factors.nbytes
            + sum(step.nbytes for step in self.coupled if step is not None)
        )


class AdiabaticMapKernel:
    """No-tone adiabatic map in the continuous endpoint eigenbases.

    Input densities use row_basis(end=False); output uses row_basis(end=True).
    Populations relax under the quantized row bath's population generator.
    In the parallel-transport gauge, coherences decay and transfer under that
    same bath while acquiring dynamical phase from the continuous energies.
    The bath's line phases are aligned to the waveform at the row start.
    Energies/vectors come from the exact FluxExpansion at interpolated waveform
    values. Registered SegmentShift energies/dephasing are additive and constant.
    Nonadiabatic transitions are not modeled. Callers own the slow-motion,
    noncrossing, nondegenerate-spectrum applicability.

    Gauss-Legendre quadrature splits at every waveform knot inside the row.
    Orders 4,8,...,4096 per interval double until successive complex phase
    factors (including geometric phase) differ by <= budget/10 in max norm.
    At each order, a separate uniform grid of that many intervals per knot
    transports vector phases by ordered overlaps. Richardson extrapolation of
    successive gauge phases cancels the uniform grid's second-order error.
    Overlaps below 0.25 force refinement. The final transported/canonical
    endpoint phase difference acts on both density indices. This retains Berry
    phase and is independent of intermediate eigensolver sign/phase choices.
    The secular owner separately refines its coupled coherence maps along the
    waveform and uses the live input to omit transfer only within its budget.
    This convergence estimate is not an adiabatic-error certificate. Failure
    to converge or align the bath gauge raises RuntimeError. Absent samples or
    expansion raise ValueError. Preparation never reads density. All owned
    prepared arrays are immutable.
    name is the stable dispatch/cache family identifier "adiabatic_map".
    guard_builds=False selects ordinary row-local guards without handoff builds.
    """

    name = "adiabatic_map"
    guard_builds = False

    def guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.bool_]:
        """Accept zero-tone rows with samples; dispatch owns motion detection.

        table/rows are global row indices; context owns source and positive
        budget. Return a row-aligned bool mask, without evolving any density.
        """
        del context
        available = np.full(len(rows), table.flux_waveform is not None)
        if table.flux_waveform_available is not None:
            available &= table.flux_waveform_available[table.timeline[rows]]
        return (table.tones[rows] == 0) & available

    def assess_guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> GuardResult:
        return GuardResult(
            self.guard(table, rows, context),
            precondition="requires an idle segment with flux waveform samples",
        )

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        """Hash row waveform, time window, bath level and shift into fixed keys.

        Return one fixed-width key per global row. Engine namespaces by source
        and budget. Absolute waveform content/time enter identity; row/timeline
        indices do not. No input is changed or density inspected.
        """
        del context
        keys = np.empty(len(rows), dtype="V32")
        for index, row in enumerate(rows):
            times, flux = _waveform(table, int(row))
            digest = sha256()
            for value in (
                times,
                flux,
                table.level[row],
                np.array([table.start_ns[row], table.duration_ns[row]]),
            ):
                digest.update(value.tobytes())
            digest.update(table.shift(int(row)))
            keys[index] = digest.digest()
        return keys

    def cost(self, table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
        """Return positive row work estimates, aligned with global rows."""
        del table
        return np.full(len(rows), 16.0, dtype=np.float64)

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> Prepared:
        """Build population and coherence maps for unique keys/representative rows.

        keys and rows are aligned; context supplies source and budget. No input
        changes. Return model-only owned storage, or propagate numerical failure
        and malformed waveform/expansion errors described by the class contract.
        """
        del keys
        populations, factors, coupled = [], [], []
        for row in rows:
            population_map, factor, block_map = _row_map(table, int(row), context)
            populations.append(population_map)
            factors.append(factor)
            coupled.append(block_map)
        population_maps = np.asarray(populations, dtype=np.float64)
        coherence_factors = np.asarray(factors, dtype=np.complex128)
        population_maps.setflags(write=False)
        coherence_factors.setflags(write=False)
        return _Prepared(
            population_maps, coherence_factors, tuple(coupled) if any(coupled) else ()
        )

    def guard_prepared(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> None:
        """Decline preparation handoff; guard_builds=False selects guard instead."""
        del table, rows, context

    def bind_input(
        self,
        prepared: Prepared,
        key_index: int,
        table: SegmentTable,
        rows: NDArray[np.int64],
        source_initial: NDArray[np.complex128],
        context: KernelContext,
    ) -> None:
        """Decline input contraction; model-only maps apply to any density."""
        del prepared, key_index, table, rows, source_initial, context

    def apply(
        self,
        prepared: Prepared,
        key_index: NDArray[np.int64],
        table: SegmentTable,
        rows: NDArray[np.int64],
        states: NDArray[np.complex128],
        context: ApplyContext,
    ) -> NDArray[np.bool_]:
        """Advance row-aligned endpoint-basis states in place; no plan allowed.

        key_index selects immutable prepared factors for each state. table/rows
        identify the same global rows used to prepare. Return all-False accuracy
        flags; no nonadiabatic certificate is available. Wrong payload or a
        non-None plan raises ValueError. All inputs except states stay unchanged.
        """
        context.require_no_plan()
        del table
        if not isinstance(prepared, _Prepared):
            raise ValueError("adiabatic_map requires its own prepared payload")
        diagonal = np.diagonal(states, axis1=1, axis2=2)
        populations = (prepared.populations[key_index] @ diagonal[..., None])[..., 0]
        if prepared.coupled:
            for key, rho in zip(key_index, states, strict=True):
                step = prepared.coupled[key]
                if step is not None:
                    step.apply(rho, context.budget)
        states *= prepared.factors[key_index]
        indices = np.arange(states.shape[1])
        states[:, indices, indices] = populations
        return np.zeros(len(rows), dtype=np.bool_)
