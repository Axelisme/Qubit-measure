"""Smooth-envelope periods from shared finite Hilbert Fourier matrices."""

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ..._reuse import numeric_key
from ...compilation import warmup_njit
from ...rebuild import fingerprint
from .._carrier_plan import SAMBE_MAX_SUBDIVISIONS, ramp_families_for_rows
from .._carrier_plan import subdivisions as ramp_subdivisions
from ..engine import SEGMENT_NUMERIC_VERSION
from ..kernel import (
    ApplyContext,
    GuardPreparation,
    GuardResult,
    KernelContext,
    Prepared,
    SegmentTable,
)
from ..secular import SecularModel
from ..workplan import FactKey, RampFamilyPlan, WorkPlan
from ._carrier_reuse import CarrierWorkspace
from ._period_table import (
    CompactPolynomial,
    PeriodEntry,
    PeriodPlayback,
    PeriodPrepared,
    UnitaryTable,
    advance_tail,
    band_keys,
    envelopes,
    periods,
)
from ._sambe import eigensystem
from ._secular import (
    LabBathStep,
    SecularBathMap,
    apply_lab_coherences,
    cached_secular_bath,
)
from ._shaped import SAMBE_SPLIT_LIMIT, row_drive_bounds, sambe_split
from ._workload_facts import DriveBound, drive_bound, envelope_bounds
from .dop853 import prepare_models


def _frozen_block_cycles(
    drive: DriveBound,
    frequency_ghz: float,
    peak_gain: float,
    slope: float,
    duration_ns: float,
) -> int:
    frequency = abs(frequency_ghz)
    frozen_ns = min(
        20.0, np.sqrt(0.05 / max(2 * np.pi * drive.strength * slope, 1e-30))
    )
    # Keep the conservative ceiling from the step-independent transfer estimate.
    transfer = duration_ns * drive.transfer_defect(peak_gain, frequency)
    if transfer > 0:
        frozen_ns = min(frozen_ns, np.sqrt(SAMBE_SPLIT_LIMIT / transfer))
    block = max(1, int(frozen_ns * frequency))
    if block == 1 or not drive.secular.transfer:
        return block

    # ADR-0078: test split at the full span before merging whole cycles.
    # Playback powers each bath half-step and the unitary separately.
    period_ns = 1 / frequency
    block = min(block, max(1, int(duration_ns / period_ns)))

    def split(count: int) -> float:
        return sambe_split(drive, peak_gain, frequency, duration_ns, count * period_ns)

    return 1 + bisect_right(range(2, block + 1), SAMBE_SPLIT_LIMIT, key=split)


def _spectral(
    model: SecularModel,
    port: int,
    frequency: float,
    gain: float,
    modes: int,
    duration: float,
) -> NDArray[np.complex128]:
    """Return Fourier blocks of U(duration, theta), from a central Sambe input."""
    drive = model.drives[port]
    coupling = gain * (drive.in_phase_ghz - 1j * drive.quadrature_ghz) / 2
    return _spectral_blocks(model.energies_ghz, coupling, frequency, modes, duration)


@warmup_njit(
    "(Array(float64, 1, 'C', readonly=True), complex128[:, ::1], "
    "float64, int64, float64)",
    nogil=True,
)
def _spectral_blocks(energies, coupling, frequency, modes, duration):
    """Run matrix assembly, eigensolve and reconstruction without the GIL."""
    size = len(energies)
    count = 2 * modes + 1
    values, vectors, central = eigensystem(energies, coupling, frequency, modes)
    evolved = (vectors * np.exp(-2j * np.pi * values * duration)) @ central.conj().T
    result = np.zeros((16, size, size), dtype=np.complex128)
    for index in range(count):
        k = index - modes
        block = evolved[index * size : (index + 1) * size]
        result[k % 16] = np.exp(2j * np.pi * k * frequency * duration) * block
    return result


def _coefficients(
    model: SecularModel,
    port: int,
    frequency: float,
    bound: float,
    duration: float,
    orders: tuple[int, int],
) -> NDArray[np.complex128]:
    nodes, modes = orders
    angles = np.pi * (np.arange(nodes) + 0.5) / nodes
    amplitudes = bound * (1 + np.cos(angles)) / 2
    values = np.array(
        [_spectral(model, port, frequency, a, modes, duration) for a in amplitudes]
    )
    transform = 2 / nodes * np.cos(np.arange(nodes)[:, None] * angles)
    transform[0] /= 2
    coefficients = np.zeros(
        (1, 8, 16, len(model.energies_ghz), len(model.energies_ghz)), dtype=complex
    )
    coefficients[0, :nodes] = np.einsum("ab,bkij->akij", transform, values)
    return coefficients


class _SpectralFamily:
    """One model/port/carrier/peak-gain/subperiod spectral family.

    The constructor fixes all physical build inputs. Only harmonic cutoffs and
    amplitude-node counts vary within its caches. One guard/prepare call owns
    the instance; accepted payloads may retain its immutable coefficient arrays.
    """

    def __init__(
        self,
        model: SecularModel,
        port: int,
        frequency: float,
        bound: float,
        step: float,
        workspace: CarrierWorkspace | None,
    ) -> None:
        self.workspace = workspace
        self.model = model
        self.port = port
        self.frequency = frequency
        self.bound = bound
        self.step = step
        self.errors: dict[int, float] = {}
        self._compact: dict[int, CompactPolynomial] = {}
        self.polynomials: dict[
            tuple[int, int], tuple[NDArray[np.complex128], float, float]
        ] = {}

    def _physical(
        self,
        kind: str,
        orders: tuple[int, int],
        build_at: Callable[[float, float], NDArray[np.complex128]],
    ) -> NDArray[np.complex128]:
        """Build or interpolate physical arrays with all noncarrier inputs fixed."""
        subdivisions = int(round(1 / (abs(self.frequency) * self.step)))

        def build(frequency: float) -> NDArray[np.complex128]:
            return build_at(frequency, 1 / (abs(frequency) * subdivisions))

        workspace = self.workspace
        if workspace is None:
            return build(self.frequency)
        identity = (
            self.model.identity,
            self.model.level,
            self.port,
            self.bound,
            subdivisions,
            kind,
            orders,
        )
        return workspace.evaluate(identity, self.frequency, build, group=identity[:5])

    def guard_cutoff(self, cycles: float, budget: float) -> tuple[int, float]:
        """Compare 2/3 and, if needed, 3/4 peak blocks at the existing threshold."""
        # At the exact signed carrier, the family also fixes coupling and step.
        # Retain one (16, dim, dim) complex128 array for this decision only.
        peak_three: NDArray[np.complex128] | None = None

        def peak(frequency: float, step: float, modes: int) -> NDArray[np.complex128]:
            nonlocal peak_three
            reuse = modes == 3 and frequency == self.frequency
            if reuse and peak_three is not None:
                return peak_three
            blocks = _spectral(
                self.model, self.port, frequency, self.bound, modes, step
            )
            if reuse:
                peak_three = blocks
            return blocks

        def error(modes: int) -> float:
            if modes not in self.errors:
                coarse, fine = self._physical(
                    "peak",
                    (0, modes),
                    lambda frequency, step: np.array(
                        [peak(frequency, step, k) for k in (modes, modes + 1)]
                    ),
                )
                self.errors[modes] = float(
                    np.sum(np.linalg.norm(fine - coarse, axis=(-2, -1)))
                )
            return self.errors[modes]

        coarse_error = error(2)
        if coarse_error * cycles > budget / 4:
            return 3, error(3)
        return 2, coarse_error

    def polynomial(
        self,
        orders: tuple[int, int],
    ) -> tuple[NDArray[np.complex128], float, float]:
        if orders not in self.polynomials:
            nodes, _ = orders
            coefficients = self._physical(
                "polynomial",
                orders,
                lambda frequency, step: _coefficients(
                    self.model, self.port, frequency, self.bound, step, orders
                ),
            )
            last = float(
                np.sum(np.linalg.norm(coefficients[:, nodes - 1], axis=(-2, -1)))
            )
            previous = float(
                np.sum(np.linalg.norm(coefficients[:, nodes - 2], axis=(-2, -1)))
            )
            ratio = last / max(previous, 1e-30)
            interpolation = last * ratio / max(1 - ratio, 1e-30) if nodes == 4 else last
            coefficients.setflags(write=False)
            self.polynomials[orders] = coefficients, interpolation, ratio
        return self.polynomials[orders]

    def compact(self, coefficients: NDArray[np.complex128]) -> CompactPolynomial:
        """Share the compact form of a dense polynomial retained by this family."""
        index = id(coefficients)
        if index not in self._compact:
            self._compact[index] = CompactPolynomial.from_dense(coefficients)
        return self._compact[index]


@dataclass(frozen=True)
class _Data:
    # Period tables own arrays. Models/ports identify the frozen-tail Hamiltonian.
    periods: PeriodPrepared
    models: tuple[SecularModel, ...]
    baths: tuple[SecularBathMap, ...]
    ports: tuple[int, ...]
    keys: NDArray[np.void]
    errors: NDArray[np.float64]

    @property
    def nbytes(self) -> int:
        # Models belong to ModelSource; only newly owned arrays are charged.
        return self.periods.nbytes + self.keys.nbytes + self.errors.nbytes


@dataclass(frozen=True)
class _TailMaps:
    # Complex population matvec preserves the original tail playback.
    populations: NDArray[np.complex128]
    step: LabBathStep


def _tail_maps(
    bath: SecularBathMap, model: SecularModel, tail: float, work_plan: WorkPlan
) -> _TailMaps:
    """Share exact half-tail bath maps between equal residual durations."""
    key = FactKey(("shaped-tail-maps", model.identity, model.level, tail), _TailMaps)

    def build() -> _TailMaps:
        step = bath.lab_step(model, tail / 2)
        populations = step.populations.astype(complex)
        populations.setflags(write=False)
        return _TailMaps(populations, step)

    return work_plan.fact(key, build)


def _tail_blocks(
    model: SecularModel,
    port: int,
    frequency: float,
    amplitude: float,
    tail: float,
    work_plan: WorkPlan,
) -> NDArray[np.complex128]:
    """Share all-phase Fourier blocks by their exact physical build inputs."""
    key = FactKey[NDArray[np.complex128]](
        (
            "shaped-tail-blocks",
            model.identity,
            model.level,
            port,
            frequency,
            amplitude,
            tail,
        ),
        np.ndarray,
    )
    return work_plan.fact(
        key, lambda: _spectral(model, port, frequency, amplitude, 3, tail)
    )


def _tail_unitary(
    data: _Data,
    index: int,
    duration: float,
    control: tuple[complex, float],
    work_plan: WorkPlan,
) -> NDArray[np.complex128]:
    """Reconstruct and polar-project the frozen fractional-period unitary."""
    amplitude, theta = control
    if amplitude.imag == 0:
        amp = amplitude.real
    else:
        amp = abs(amplitude)
        theta += float(np.angle(amplitude))
    blocks = _tail_blocks(
        data.models[index],
        data.ports[index],
        data.periods.entries[index].frequency,
        amp,
        duration,
        work_plan,
    )
    harmonics = np.fft.fftfreq(16) * 16
    u = np.einsum("k,kij->ij", np.exp(1j * harmonics * theta), blocks)
    left, _, right = np.linalg.svd(u)
    return left @ right


def _apply_tail_maps(
    rho: NDArray[np.complex128],
    unitary: NDArray[np.complex128],
    maps: _TailMaps,
    *,
    transfer: bool,
) -> NDArray[np.complex128]:
    for half in range(2):
        diagonal = maps.populations @ np.diag(rho)
        if transfer:
            blocks = maps.step.blocks
            apply_lab_coherences(rho, maps.step.decay, blocks, blocks.values)
        else:
            rho = rho * maps.step.decay
        np.fill_diagonal(rho, diagonal)
        if half == 0:
            rho = unitary @ rho @ unitary.conj().T
    return rho


def _period_timelines(
    table: SegmentTable,
    context: KernelContext,
    index: int,
    rows: NDArray[np.int64],
    consumers: tuple[NDArray[np.int64], NDArray[np.int64]] | None,
) -> NDArray[np.int64]:
    """Return complete timeline indices for a guard group or a prepare job."""
    if consumers is not None:
        served = consumers[0][consumers[1] == index]
    elif context.rebuild is not None and context.rebuild.consumers is not None:
        served = context.rebuild.consumers[index]
    else:
        served = rows[index : index + 1]
    complete = context.work_plan.complete_table
    if complete is None:
        return np.unique(table.timeline[served])
    return np.unique(complete.timeline[served + context.complete_row_offset])


@dataclass(frozen=True)
class _Period:
    """Directly built period and its pre-guard absolute error estimate."""

    entry: PeriodEntry
    error: float


def _build_period(
    key: np.void,
    model: SecularModel,
    bath: SecularBathMap,
    family_plan: RampFamilyPlan,
    context: KernelContext,
    families: dict[RampFamilyPlan, _SpectralFamily],
) -> _Period:
    work_plan, budget = context.work_plan, context.budget
    port = int(key["port"])
    f, bound = float(key["frequency"]), float(key["bound"])
    m = family_plan.subdivisions
    step = 1 / (abs(f) * m)
    # Start with a cubic amplitude polynomial; refine its estimated
    # omitted tail before accepting a key.
    nodes = 4
    duration = float(key["duration"])
    cycles = max(1, duration / step)
    # Compare the limiting amplitude, not 128 carrier-phase ODEs.
    # The bandwidth guard and the retained polynomial's last degree
    # accompany this calibrated (not rigorous) convergence estimate.
    family = families.get(family_plan)
    if family is None:
        family = _SpectralFamily(
            model, port, f, bound, step, work_plan.carrier_workspace()
        )
        families[family_plan] = family
    modes, error = family.guard_cutoff(cycles, budget)
    coefficients, interpolation, ratio = family.polynomial((nodes, modes))
    if ratio > 0.25 or interpolation * cycles > budget / 8:
        nodes = 8
        coefficients, interpolation, _ = family.polynomial((nodes, modes))
    estimate = (error + interpolation) * cycles
    bath_step = bath.lab_step(model, step / 2)
    direct = prepare_models([model], include_transfer=True)
    # Integer-period blocks avoid thousands of tiny matrix products on
    # long high-carrier ramps. Subperiod playback retains every phase.
    block = 1
    if m == 1:
        drive = drive_bound(context.source, model, port, work_plan)
        block = _frozen_block_cycles(drive, f, bound, float(key["slope"]), duration)
    entry = PeriodEntry(
        direct,
        min(budget, 1e-8),
        f,
        bound,
        family.compact(coefficients),
        bath_step,
        m,
        block,
        True,
        modes,
        nodes,
    )
    return _Period(entry, estimate)


class ShapedSambeKernel:
    """Finite-Fourier smooth-envelope propagation for shaped keys at any reuse.

    Keys contain level, port, signed GHz carrier, peak absolute gain,
    duration in ns, gain-weighted slope and a complex-envelope flag.
    They fix subperiod resolution, including the tighter complex motion limit.
    Comparing
    adjacent harmonic cutoffs (2/3, then 3/4) estimates Fourier truncation.
    Four/eight amplitude nodes control interpolation. Guard checks remain
    call-local. Only immutable direct periods and errors can outlive them. Rejections retain the old shaped
    decision order. Apply uses frozen-envelope secular Strang steps, never
    retries, clips or normalizes density. Complex amplitudes use their magnitude
    polynomial and add their angle to carrier phase. DC is rejected.
    """

    revision = "carrier-physical-v3"
    name = "shaped_sambe"
    guard_builds = True

    def prepare_keys(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> NDArray[np.void]:
        """Key peak, slope, duration and complex motion class to fix resolution."""
        base = band_keys(table, rows, context.work_plan)
        keys = np.empty(
            len(rows),
            dtype=base.dtype.descr
            + [("duration", "f8"), ("bound", "f8"), ("slope", "f8"), ("complex", "?")],
        )
        for name in base.dtype.names or ():
            keys[name] = base[name]
        bounds = envelope_bounds(table, context.work_plan)
        peaks, slopes = bounds.peaks, bounds.slopes
        keys["slope"] = (
            np.abs(table.tone_amplitude[rows, 0]) * slopes[table.tone_envelope[rows, 0]]
        )
        keys["bound"] = (
            np.abs(table.tone_amplitude[rows, 0]) * peaks[table.tone_envelope[rows, 0]]
        )
        keys["duration"] = table.duration_ns[rows]
        keys["complex"] = ~bounds.real[table.tone_envelope[rows, 0]]
        return keys

    def _eligible(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> NDArray[np.bool_]:
        """Check calibrated bandwidth and envelope motion on buildable rows."""
        source = context.source
        subdivisions = ramp_subdivisions(table, rows, source, context.work_plan)
        drives = row_drive_bounds(table, rows, source, context.work_plan)
        strength = np.fromiter((drive.strength for drive in drives), dtype=np.float64)
        keys = self.prepare_keys(table, rows, context)
        frequency = np.abs(keys["frequency"])
        bounds = envelope_bounds(table, context.work_plan)
        peaks, slopes = bounds.peaks, bounds.slopes
        envelope = table.tone_envelope[rows, 0]
        resolved = (
            slopes[envelope]
            <= 2 * np.maximum(peaks[envelope], 1e-30) * frequency * subdivisions
        )
        return resolved & (keys["bound"] * strength <= 0.5 * frequency * subdivisions)

    @staticmethod
    def _preconditions(
        table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.bool_]:
        executable = (table.tones[rows] == 1) & ~table.constant_envelopes(rows)
        selected = rows[executable]
        if len(selected):
            frequency = np.abs(table.tone_frequency_ghz[selected, 0])
            peaks = envelope_bounds(table, context.work_plan).peaks
            gain = np.abs(table.tone_amplitude[selected, 0])
            bound = gain * peaks[table.tone_envelope[selected, 0]]
            subdivisions = ramp_subdivisions(
                table, selected, context.source, context.work_plan
            )
            executable[executable] = (
                (frequency >= 0.03)
                & (bound > 0)
                & (subdivisions <= SAMBE_MAX_SUBDIVISIONS)
            )
        return executable

    def guard(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> NDArray[np.bool_]:
        """Return the same model-only convergence mask as guard_prepared."""
        return self.guard_prepared(table, rows, context).accepted

    def _build(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
        *,
        consumers: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None,
    ) -> tuple[_Data, NDArray[np.float64]]:
        trace = context.rebuild
        started = perf_counter() if trace is not None else 0.0
        source, budget = context.source, context.budget
        entries, models, baths, ports, errors = [], [], [], [], []
        planned = ramp_families_for_rows(table, rows, context)
        # Spectral products remain call-local; only the family inventory moved
        # to the planner. Accepted payloads retain immutable coefficient arrays.
        families: dict[RampFamilyPlan, _SpectralFamily] = {}
        for index, key in enumerate(keys):
            model = source.shifted_model(
                tuple(int(v) for v in key["level"]), bytes(key["shift"])
            )
            port = int(key["port"])
            family_plan = planned[index]
            m = family_plan.subdivisions
            bath = cached_secular_bath(source, model.level)
            store = context.work_plan.products
            identity = None
            period = None
            if store is None:
                reason = "no_scope"
            elif not store.enabled:
                reason = "disabled"
            elif context.work_plan.carrier_families:
                # A carrier grid can change coefficients at the same frequency.
                reason = "carrier_grid"
            else:
                # The half step uses the unshifted bath, not just the shifted model.
                inputs = (
                    SEGMENT_NUMERIC_VERSION,
                    self.revision,
                    key.tobytes(),
                    model,
                    source.model(model.level),
                    budget,
                    m,
                )
                try:
                    identity = numeric_key(inputs)
                except (TypeError, ValueError, OverflowError, RecursionError):
                    # Unencodable model extensions are still valid for direct builds.
                    reason = "opaque_input"
                else:
                    period = store.get(_Period, identity)
                    reason = "miss" if period is None else "same_input"
            hit = period is not None
            if period is None:
                period = _build_period(key, model, bath, family_plan, context, families)
                if store is not None and identity is not None:
                    store.put(
                        identity, period, trace.trace if trace is not None else None
                    )
            entries.append(period.entry)
            errors.append(period.error)
            models.append(model)
            baths.append(bath)
            ports.append(port)
            if trace is not None:
                elapsed = perf_counter() - started
                timelines = _period_timelines(table, context, index, rows, consumers)
                trace.trace.record(
                    "period",
                    "hit" if hit else "build",
                    key=fingerprint(identity) if identity is not None else None,
                    seconds=elapsed,
                    reason=reason,
                    stage="guard_local" if consumers is not None else "prepare",
                    timelines=timelines.tolist(),
                    evolve=trace.index,
                    points=np.unique(trace.points[timelines]).tolist(),
                    inputs={
                        **{
                            name: fingerprint(key[name])
                            for name in keys.dtype.names or ()
                        },
                        "model": fingerprint(model),
                        "bath": fingerprint(bath),
                        "budget": budget,
                        "subdivisions": m,
                    },
                    error=float(errors[-1]),
                )
                started = perf_counter()
        owned_keys = keys.copy()
        convergence = np.asarray(errors)
        owned_keys.setflags(write=False)
        convergence.setflags(write=False)
        return _Data(
            PeriodPrepared(tuple(entries)),
            tuple(models),
            tuple(baths),
            tuple(ports),
            owned_keys,
            convergence,
        ), convergence

    def guard_prepared(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> GuardResult:
        """Build model-only periods and assess only requested row accuracy."""
        budget = context.budget
        executable = self._preconditions(table, rows, context)
        accepted = executable.copy()
        if context.check_guard and np.any(executable):
            accepted[executable] = self._eligible(table, rows[executable], context)
        selected = rows[accepted]
        preparations = []
        if len(selected):
            keys, representatives, inverse = np.unique(
                self.prepare_keys(table, selected, context),
                return_index=True,
                return_inverse=True,
            )
            prepared, errors = self._build(
                keys,
                table,
                selected[representatives],
                context,
                consumers=(selected, inverse),
            )
            if context.check_guard:
                accepted[accepted] = errors[inverse] <= budget / 2
            preparations.append(GuardPreparation(keys, prepared))
        return GuardResult(
            accepted,
            tuple(preparations),
            accuracy_failed=executable & ~accepted if context.check_guard else None,
            precondition="requires one sampled tone, |carrier| >= 0.03 GHz, nonzero envelope bound and at most 32 subdivisions",
        )

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> Prepared:
        """Build immutable spectral periods from aligned representative rows."""
        return self._build(keys, table, rows, context)[0]

    def cost(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """Estimate carrier substeps; Engine owns the sole parallel layer."""
        return 1 + table.duration_ns[rows] * np.abs(table.tone_frequency_ghz[rows, 0])

    def bind_input(
        self,
        prepared: Prepared,
        key_index: int,
        table: SegmentTable,
        rows: NDArray[np.int64],
        source_initial: NDArray[np.complex128],
        context: KernelContext,
    ) -> None:
        """Decline input binding; every prepared array is model-only."""
        budget = context.budget
        del prepared, key_index, table, rows, source_initial, budget

    def apply(
        self,
        prepared: Prepared,
        key_index: NDArray[np.int64],
        table: SegmentTable,
        rows: NDArray[np.int64],
        states: NDArray[np.complex128],
        context: ApplyContext,
    ) -> NDArray[np.bool_]:
        """Advance smooth envelopes; fractional steps use frozen spectral tails.

        Independent rows with the same preparation, controls, budget and
        input density share playback only within the current evolve.
        Incompatible payloads raise ValueError; nonfinite output raises
        RuntimeError. Return an all-False accuracy-exceedance mask.
        """
        context.require_no_plan()
        budget = context.budget
        if not isinstance(prepared, _Data):
            raise ValueError("shaped_sambe requires its own prepared payload")

        def solver_key(i: int) -> tuple[str, bytes, str, int]:
            row, index = rows[i], key_index[i]
            envelope = table.envelopes[table.tone_envelope[row, 0]]
            # The complete preparation key and this WorkPlan's fixed carrier
            # grid identify the period. A clipped window alone cannot do so.
            return (
                self.name,
                prepared.keys[index].tobytes(),
                envelope.identity,
                prepared.periods.entries[index].subdivisions,
            )

        with context.work_plan.endpoints().batch(
            table, rows, key_index, states, budget, solver_key
        ) as batch:
            self._play(
                prepared, batch.key_index, table, batch.rows, batch.states, context
            )
        return np.zeros(len(rows), dtype=np.bool_)

    @staticmethod
    def _play(
        prepared: _Data,
        key_index: NDArray[np.int64],
        table: SegmentTable,
        rows: NDArray[np.int64],
        states: NDArray[np.complex128],
        context: ApplyContext,
    ) -> None:
        budget = context.budget
        for index, entry in enumerate(prepared.periods.entries):
            mask = key_index == index
            if not np.any(mask):
                continue
            selected = rows[mask]
            chunk = states[mask].copy()
            step = 1 / (abs(entry.frequency) * entry.subdivisions)
            bath_step = entry.bath_step
            if bath_step is None:
                raise ValueError("shaped_sambe needs non-DC bath steps")
            duration = table.duration_ns[selected]
            # ADR-0078: reuse the whole-segment omission decision for the mapped tail.
            transfer = bath_step.includes_transfer(duration, budget)
            cycles = np.floor(duration / step).astype(np.int64)
            elapsed = (np.arange(int(cycles.max()))[None, :] + 0.5) * step
            elapsed = np.asarray(
                np.broadcast_to(elapsed, (len(selected), elapsed.shape[1])), dtype=float
            )
            periods(
                chunk,
                PeriodPlayback(
                    np.zeros(len(selected), dtype=np.int64),
                    envelopes(table, selected, elapsed),
                    table.tone_theta_rad[selected, 0],
                    cycles,
                    transfer,
                ),
                UnitaryTable(
                    entry.bound,
                    entry.expanded_coefficients()[:, : entry.degrees],
                    entry.subdivisions,
                    entry.block_cycles,
                    entry.project_unitary,
                    1 if entry.frequency > 0 else -1,
                    entry.harmonics,
                ),
                bath_step,
            )
            if abs(entry.frequency) >= 1:
                # Sub-ns tails cost less in the existing compiled density
                # solver than another Fourier-matrix eigendecomposition.
                advance_tail(
                    entry,
                    table,
                    selected,
                    np.asarray(cycles * step, dtype=np.float64),
                    chunk,
                )
            else:
                model, bath = prepared.models[index], prepared.baths[index]
                for j, row in enumerate(selected):
                    start = cycles[j] * step
                    tail = duration[j] - start
                    if tail <= 1e-10:
                        continue
                    amplitude = envelopes(
                        table, np.array([row]), np.array([[start + tail / 2]])
                    )[0, 0]
                    theta = (
                        table.tone_theta_rad[row, 0]
                        + 2 * np.pi * entry.frequency * start
                    )
                    u = _tail_unitary(
                        prepared,
                        index,
                        float(tail),
                        (complex(amplitude), float(theta)),
                        context.work_plan,
                    )
                    maps = _tail_maps(bath, model, float(tail), context.work_plan)
                    chunk[j] = _apply_tail_maps(
                        chunk[j], u, maps, transfer=bool(transfer[j])
                    )
            if not np.isfinite(chunk).all():
                raise RuntimeError("shaped_sambe produced nonfinite density")
            states[mask] = chunk
