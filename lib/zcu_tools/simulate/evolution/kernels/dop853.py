"""Batched arbitrary-envelope Lindblad fallback in each secular eigenbasis."""

from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Lock
from typing import NamedTuple

import numpy as np
from numba import types
from numpy.typing import NDArray

from ...compilation import warmup_njit
from .._envelope import envelope_identity
from ..kernel import (
    ApplyContext,
    KernelContext,
    Prepared,
    SegmentTable,
    SharedApplyFailure,
)
from ..secular import SecularModel
from ._dop853 import DP54_MIN_BUDGET, tolerances
from ._dop853 import TOLERANCES_TYPE as TOLERANCES_TYPE
from ._dop853_chain import CHAIN_ROWS_TYPE as CHAIN_ROWS_TYPE
from ._dop853_chain import LOCAL_CHAIN_ROWS_TYPE as LOCAL_CHAIN_ROWS_TYPE
from ._dop853_chain import ChainRows, run_chain
from ._dop853_data import (
    DRIVE_CONTEXT_TYPE,
    MODELS_TYPE,
    SEGMENTS_TYPE,
    TAIL_DRIVE_CONTEXT_TYPE,
    TAIL_SEGMENTS_TYPE,
    Context,
    Models,
    Segments,
    drive_amplitude,
    fill_hamiltonian,
    pack_models,
)
from ._dop853_intervals import INTERVAL_TYPE as INTERVAL_TYPE
from ._dop853_intervals import playback_time
from ._workload_facts import packed_segments

_MAX_DP54_DURATION_NS = 10_000.0
# Seven paired CPU endpoints (d=8..32, 0.1..10 µs) took 0.50..0.75 times
# the same row's DOP853 apply CPU.
_DP54_CPU_WORK_SCALE = 0.6


def cpu_dp54_rows(
    table: SegmentTable, rows: NDArray[np.int64], budget: float
) -> NDArray[np.bool_]:
    """Mark dop853 rows that would use DP5(4) on CPU, in the supplied row order.

    Use the positive finite evolve budget. Only rows up to 10 µs, with no
    explicit collapse operators, qualify at budgets of at least 1e-3.
    """
    return (
        (budget >= DP54_MIN_BUDGET)
        & (table.duration_ns[rows] <= _MAX_DP54_DURATION_NS)
        & ~table.has_collapse_operators[rows]
    )


def cpu_work_scale(
    table: SegmentTable, rows: NDArray[np.int64], budget: float
) -> NDArray[np.float64]:
    """Scale DOP853 CPU work estimates by the eligible production tableau."""
    return np.where(cpu_dp54_rows(table, rows, budget), _DP54_CPU_WORK_SCALE, 1.0)


@dataclass(frozen=True)
class DOP853Plan:
    """Global-row decisions fixed by dispatch for one evolve.

    frame: interaction, lab, or empty for a row belonging to another family.
    chain: first row of a touching chain, or -1 for an independent row.
    cpu_dp54: global-row mask for DP5(4) on CPU; None retains DOP853.
    """

    frame: NDArray[np.str_]
    chain: NDArray[np.int64]
    cpu_dp54: NDArray[np.bool_] | None = None


class EndpointData(NamedTuple):
    """Borrowed packed inputs for ordinary density endpoint integration.

    models contains read-only equal-dimension secular operators from pack_models.
    segments contains row controls and envelope playback from pack_segments,
    with ordinary DOP853's empty flux arrays. Model indices and global row IDs
    passed to advance_endpoints must index these arrays. No density or mutable
    integration workspace is stored here.
    """

    models: Models
    segments: Segments


class _LabContext(NamedTuple):
    # Mutable scratch belongs to one row, not to the model-only preparation.
    drive: Context
    hamiltonian: NDArray[np.complex128]
    product: NDArray[np.complex128]
    derivative: NDArray[np.complex128]


class _InteractionContext(NamedTuple):
    drive: Context
    hamiltonian: NDArray[np.complex128]
    phases: NDArray[np.complex128]
    product: NDArray[np.complex128]
    derivative: NDArray[np.complex128]


_COMPLEX_MATRIX = types.complex128[:, ::1]
_ENDPOINT_DATA_TYPE = types.NamedTuple((MODELS_TYPE, SEGMENTS_TYPE), EndpointData)
_TAIL_DATA_TYPE = types.NamedTuple((MODELS_TYPE, TAIL_SEGMENTS_TYPE), EndpointData)
_LAB_CONTEXT_TYPE = types.NamedTuple(
    (DRIVE_CONTEXT_TYPE,) + (_COMPLEX_MATRIX,) * 3, _LabContext
)
_TAIL_LAB_CONTEXT_TYPE = types.NamedTuple(
    (TAIL_DRIVE_CONTEXT_TYPE,) + (_COMPLEX_MATRIX,) * 3, _LabContext
)
_INTERACTION_CONTEXT_TYPE = types.NamedTuple(
    (
        DRIVE_CONTEXT_TYPE,
        _COMPLEX_MATRIX,
        types.complex128[::1],
        _COMPLEX_MATRIX,
        _COMPLEX_MATRIX,
    ),
    _InteractionContext,
)
_TAIL_INTERACTION_CONTEXT_TYPE = types.NamedTuple(
    (
        TAIL_DRIVE_CONTEXT_TYPE,
        _COMPLEX_MATRIX,
        types.complex128[::1],
        _COMPLEX_MATRIX,
        _COMPLEX_MATRIX,
    ),
    _InteractionContext,
)


@dataclass(frozen=True)
class DOP853Prepared:
    models: Models

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.models)


@warmup_njit("(complex128[:, ::1], MODELS_TYPE, int64)", nogil=True)
def _full_dissipator(rho, models, model):
    loss = models.loss[model] @ rho
    result = -0.5 * (loss + loss.conj().T)
    for index in range(models.jump_offsets[model], models.jump_offsets[model + 1]):
        result += models.jumps[index] @ rho @ models.jumps_adjoint[index]
    return result


@warmup_njit(
    "(float64, complex128[::1], _LAB_CONTEXT_TYPE)",
    "(float64, complex128[::1], _TAIL_LAB_CONTEXT_TYPE)",
    nogil=True,
)
def _rhs(time, state, context):
    drive, h, product, derivative = context
    models, model = drive.models, drive.model
    size = models.energies.shape[1]
    rho = state.reshape(size, size)
    fill_hamiltonian(time, drive, h)
    # A density and every real-weighted Runge--Kutta stage are Hermitian.
    # Thus rho @ h = (h @ rho).H; one dense product supplies both terms.
    np.dot(h, rho, product)
    for target in range(size):
        for source in range(size):
            derivative[target, source] = (
                -2j
                * np.pi
                * (product[target, source] - product[source, target].conjugate())
                - models.decay[model, target, source] * rho[target, source]
            )
        for source in range(size):
            derivative[target, target] += (
                models.rates[model, target, source] * rho[source, source]
            )
    if models.jump_offsets[model + 1] > models.jump_offsets[model]:
        derivative += _full_dissipator(rho, models, model)
    flat = derivative.ravel()
    for term in range(
        models.transfer_offsets[model], models.transfer_offsets[model + 1]
    ):
        flat[models.transfer_target[term]] += (
            models.transfer_coefficient[term] * state[models.transfer_source[term]]
        )
    return flat


@warmup_njit(
    "(_ENDPOINT_DATA_TYPE, int64, int64, INTERVAL_TYPE)",
    "(_TAIL_DATA_TYPE, int64, int64, INTERVAL_TYPE)",
    nogil=True,
)
def _context(data, row, model, interval):
    models, segments = data
    return Context(models, segments, row, model, interval)


@warmup_njit(
    "(_ENDPOINT_DATA_TYPE, int64, int64, INTERVAL_TYPE, none)",
    "(_ENDPOINT_DATA_TYPE, int64, int64, INTERVAL_TYPE, _LAB_CONTEXT_TYPE)",
    "(_TAIL_DATA_TYPE, int64, int64, INTERVAL_TYPE, none)",
    "(_TAIL_DATA_TYPE, int64, int64, INTERVAL_TYPE, _TAIL_LAB_CONTEXT_TYPE)",
    nogil=True,
)
def _lab_context(data, row, model, interval, previous):
    if previous is not None:
        return _LabContext(
            _context(data, row, model, interval),
            previous.hamiltonian,
            previous.product,
            previous.derivative,
        )
    size = data.models.energies.shape[1]
    h = np.empty((size, size), dtype=np.complex128)
    return _LabContext(
        _context(data, row, model, interval), h, np.empty_like(h), np.empty_like(h)
    )


@warmup_njit(
    "(_ENDPOINT_DATA_TYPE, CHAIN_ROWS_TYPE, complex128[:, :, ::1], TOLERANCES_TYPE)",
    "(_TAIL_DATA_TYPE, LOCAL_CHAIN_ROWS_TYPE, complex128[:, :, ::1], TOLERANCES_TYPE)",
    nogil=True,
)
def _run(data, chain_rows, states, controls):
    # Cache the linked solver behind a callback-free signature. Passing compiled
    # callables from Python gives Numba process-specific specialization keys.
    run_chain(_rhs, _lab_context, data, chain_rows, states, controls)


@warmup_njit(
    "(complex128[::1], complex128[::1], complex128[::1], MODELS_TYPE, int64)",
    nogil=True,
    inline="always",
)
def _add_interaction_transfer(derivative, state, phases, models, model):
    size = len(phases)
    for term in range(
        models.transfer_offsets[model], models.transfer_offsets[model + 1]
    ):
        target, source = models.transfer_target[term], models.transfer_source[term]
        ti, tj = divmod(target, size)
        si, sj = divmod(source, size)
        # Rotate the receiving pair and undo the rotation of the donating pair.
        receiving = phases[ti] * phases[tj].conjugate()
        donating = phases[si] * phases[sj].conjugate()
        derivative[target] += (
            models.transfer_coefficient[term]
            * receiving
            * donating.conjugate()
            * state[source]
        )


@warmup_njit(
    "(float64, complex128[::1], _INTERACTION_CONTEXT_TYPE)",
    "(float64, complex128[::1], _TAIL_INTERACTION_CONTEXT_TYPE)",
    nogil=True,
)
def _interaction_rhs(time, state, context):
    drive, h, phases, product, derivative = context
    models, segments, row, model, interval = drive
    size = models.energies.shape[1]
    rho = state.reshape(size, size)
    # Build only the drives: subtracting H0 from a full Hamiltonian would
    # lose small diagonal drive terms to cancellation at weak gains. The first
    # tone keeps the original single-tone arithmetic without an extra M² buffer.
    h[:] = 0.0
    for tone in range(segments.tones[row]):
        z = drive_amplitude(time, drive, tone)
        port = segments.port[row, tone]
        for i in range(size):
            for j in range(size):
                value = (
                    z.real * models.x[model, port, i, j]
                    + z.imag * models.y[model, port, i, j]
                )
                if tone == 0:
                    h[i, j] = value
                else:
                    h[i, j] += value
    row_time = playback_time(
        time, interval.row_start, interval.row_end, interval.duration
    )
    for i in range(size):
        phases[i] = np.exp(2j * np.pi * models.energies[model, i] * row_time)
    for i in range(size):
        for j in range(size):
            h[i, j] *= phases[i] * phases[j].conjugate()
    np.dot(h, rho, product)
    for target in range(size):
        for source in range(size):
            derivative[target, source] = (
                -2j
                * np.pi
                * (product[target, source] - product[source, target].conjugate())
                - models.decay[model, target, source] * rho[target, source]
            )
        for source in range(size):
            derivative[target, target] += (
                models.rates[model, target, source] * rho[source, source]
            )
    if models.jump_offsets[model + 1] > models.jump_offsets[model]:
        # Apply the lab-basis dissipator to the unrotated state, then rotate
        # it back. This transforms the recycling and anticommutator together.
        rotation = phases[:, None] * phases.conj()[None, :]
        derivative += rotation * _full_dissipator(rotation.conj() * rho, models, model)
    flat = derivative.ravel()
    _add_interaction_transfer(flat, state, phases, models, model)
    return flat


@warmup_njit(
    "(_ENDPOINT_DATA_TYPE, int64, int64, INTERVAL_TYPE, none)",
    "(_ENDPOINT_DATA_TYPE, int64, int64, INTERVAL_TYPE, _INTERACTION_CONTEXT_TYPE)",
    "(_TAIL_DATA_TYPE, int64, int64, INTERVAL_TYPE, none)",
    "(_TAIL_DATA_TYPE, int64, int64, INTERVAL_TYPE, _TAIL_INTERACTION_CONTEXT_TYPE)",
    nogil=True,
)
def _interaction_context(data, row, model, interval, previous):
    if previous is not None:
        return _InteractionContext(
            _context(data, row, model, interval),
            previous.hamiltonian,
            previous.phases,
            previous.product,
            previous.derivative,
        )
    size = data.models.energies.shape[1]
    h = np.empty((size, size), dtype=np.complex128)
    return _InteractionContext(
        _context(data, row, model, interval),
        h,
        np.empty(size, dtype=np.complex128),
        np.empty_like(h),
        np.empty_like(h),
    )


@warmup_njit(
    "(_ENDPOINT_DATA_TYPE, CHAIN_ROWS_TYPE, complex128[:, :, ::1], TOLERANCES_TYPE)",
    "(_ENDPOINT_DATA_TYPE, LOCAL_CHAIN_ROWS_TYPE, complex128[:, :, ::1], TOLERANCES_TYPE)",
    "(_TAIL_DATA_TYPE, LOCAL_CHAIN_ROWS_TYPE, complex128[:, :, ::1], TOLERANCES_TYPE)",
    nogil=True,
)
def _run_interaction(data, chain_rows, states, controls):
    # Only independent rows enter: each starts at sigma(0)=rho(0), with its own
    # controller and seed. The callback-free entry point has a stable disk key.
    run_chain(
        _interaction_rhs, _interaction_context, data, chain_rows, states, controls
    )
    for index in range(len(chain_rows.rows)):
        row, model = chain_rows.rows[index], chain_rows.model_index[index]
        phases = np.exp(
            -2j * np.pi * data.models.energies[model] * data.segments.duration[row]
        )
        for i in range(len(phases)):
            for j in range(len(phases)):
                states[index, i, j] *= phases[i] * phases[j].conjugate()


def _played_envelope(table: SegmentTable, row: int, tone: int) -> bytes:
    envelope = table.envelopes[table.tone_envelope[row, tone]]
    times = envelope.sample_ns
    if not len(times):
        return envelope.identity.encode("ascii")
    start = table.tone_envelope_offset_ns[row, tone]
    end = start + table.duration_ns[row]
    # Include interpolation neighbors, but not samples beyond exact knots.
    first = max(0, int(times.searchsorted(start, side="right")) - 1)
    stop = min(len(times), int(times.searchsorted(end, side="left")) + 1)
    if first == 0 and stop == len(times):
        return envelope.identity.encode("ascii")
    return envelope_identity(
        envelope.kind, envelope.samples[first:stop], times[first:stop]
    ).encode("ascii")


def _endpoint_geometry(table: SegmentTable, row: int) -> tuple[bytes, ...]:
    """Identify exact controls and the model within one evolve's ModelSource."""
    tones = slice(0, int(table.tones[row]))
    return (
        table.level[row].tobytes(),
        table.shift(row),
        table.start_ns[row].tobytes(),
        table.duration_ns[row].tobytes(),
        table.tone_port[row, tones].tobytes(),
        table.tone_frequency_ghz[row, tones].tobytes(),
        table.tone_amplitude[row, tones].tobytes(),
        table.tone_theta_rad[row, tones].tobytes(),
        table.tone_envelope_offset_ns[row, tones].tobytes(),
        *(_played_envelope(table, row, tone) for tone in range(int(table.tones[row]))),
    )


type _Endpoint = Future[NDArray[np.complex128]]
type _StateKey = tuple[float, bool, bytes]


def _state_key(
    budget: float, state: NDArray[np.complex128], *, dp54: bool
) -> _StateKey:
    return budget, dp54, state.tobytes()


def same_cpu_endpoint(
    table: SegmentTable, rows: tuple[int, ...], context: KernelContext
) -> bool:
    """Compare independent CPU inputs in complete-table coordinates before solving.

    Supply a nonempty group of global row IDs at one budget, the work
    plan's complete table and a context with complete_row_offset == 0.
    Unknown timeline inputs never match.
    Use the same geometry, CPU tableau and state key as production reuse.
    """
    first = rows[0]
    state = context.timeline_input(table, first)
    if state is None:
        return False
    geometry = _endpoint_geometry(table, first)
    dp54 = cpu_dp54_rows(table, np.asarray(rows, dtype=np.int64), context.budget)
    key = _state_key(context.budget, state, dp54=bool(dp54[0]))
    for index, row in enumerate(rows[1:], start=1):
        if _endpoint_geometry(table, row) != geometry:
            return False
        other = context.timeline_input(table, row)
        if (
            other is None
            or _state_key(context.budget, other, dp54=bool(dp54[index])) != key
        ):
            return False
    return True


class DirectEndpointReuse:
    """Coordinate independent CPU solves across batches of a single evolve.

    Only repeated geometry can retain outputs. The complete table bounds the
    number of possible consumers, including separately numbered prefix tables.
    No state belongs to a model preparation or to another evolve.
    """

    def __init__(self, table: SegmentTable) -> None:
        counts = Counter(
            _endpoint_geometry(table, i) for i in range(len(table.timeline))
        )
        self._remaining = {key: n for key, n in counts.items() if n > 1}
        self._repeated = bool(self._remaining)
        self._results: dict[tuple[bytes, ...], dict[_StateKey, _Endpoint]] = {}
        self._lock = Lock()

    def close(self) -> None:
        """Drop input keys and endpoints after workers drain, even on failure."""
        self._results.clear()
        self._remaining.clear()

    def _claim(
        self,
        geometry: tuple[bytes, ...],
        budget: float,
        state: NDArray[np.complex128],
        *,
        dp54: bool,
    ) -> tuple[_Endpoint | None, bool]:
        """Return a shared endpoint and whether this call must produce it."""
        with self._lock:
            remaining = self._remaining.get(geometry)
            if remaining is None:
                return None, False
            group = self._results.setdefault(geometry, {})
            key = _state_key(budget, state, dp54=dp54)
            if remaining == 1:
                del self._results[geometry]
                del self._remaining[geometry]
                return group.get(key), False
            self._remaining[geometry] = remaining - 1
            if key in group:
                return group[key], False
            future: _Endpoint = Future()
            group[key] = future
            return future, True

    def advance(
        self,
        data: EndpointData,
        table: SegmentTable,
        row_models: tuple[NDArray[np.int64], NDArray[np.int64]],
        states: NDArray[np.complex128],
        budget: float,
        plan: DOP853Plan,
    ) -> NDArray[np.int64]:
        """Write endpoints in caller order and return rows actually integrated.

        Use the same inputs as advance_endpoints, with the table for these
        rows. Chain members always run. On failure states may be partly
        updated and must be discarded. A numerical failure reaches waiters
        as SharedApplyFailure with the producing batch's first row.
        """
        rows = row_models[0]
        if not self._repeated:
            return _advance_representatives(data, row_models, states, budget, plan)
        owners: dict[int, _Endpoint] = {}
        adopters: dict[int, _Endpoint] = {}
        try:
            for i, row in enumerate(rows):
                if plan.frame[row] != "interaction" or plan.chain[row] >= 0:
                    continue
                dp54 = plan.cpu_dp54 is not None and bool(plan.cpu_dp54[row])
                shared, producer = self._claim(
                    _endpoint_geometry(table, int(row)), budget, states[i], dp54=dp54
                )
                if shared is not None:
                    if producer:
                        owners[i] = shared
                    else:
                        adopters[i] = shared

            solved = _advance_representatives(
                data, row_models, states, budget, plan, adopters
            )
            # Publish every owned result before waiting: two workers may each
            # own a different row needed by the other worker's batch.
            for i in owners:
                owners[i].set_result(states[i].copy())
            for i in adopters:
                states[i] = adopters[i].result()
            return solved
        except BaseException as error:
            for i in owners:
                if not owners[i].done():
                    failure = (
                        SharedApplyFailure(int(rows[0]), str(error))
                        if isinstance(error, RuntimeError)
                        else error
                    )
                    owners[i].set_exception(failure)
            raise
        finally:
            # An exception traceback can keep this frame alive beyond close.
            shared = None
            owners.clear()
            adopters.clear()


def _advance_representatives(
    data: EndpointData,
    row_models: tuple[NDArray[np.int64], NDArray[np.int64]],
    states: NDArray[np.complex128],
    budget: float,
    plan: DOP853Plan,
    adopters: dict[int, _Endpoint] | None = None,
) -> NDArray[np.int64]:
    rows, key_index = row_models
    if not adopters:
        advance_endpoints(data, row_models, states, budget, plan)
        return rows
    keep = np.ones(len(rows), dtype=bool)
    keep[list(adopters)] = False
    solved = rows[keep]
    if len(solved):
        working = states[keep]
        advance_endpoints(data, (solved, key_index[keep]), working, budget, plan)
        states[keep] = working
    return solved


class DOP853Kernel:
    """C5 fallback for all tone counts and complex sampled envelopes.

    The kernel is stateless. Keys encode flux level; the engine must scope its
    cache by ModelSource identity. prepare owns read-only copies of secular
    operators, never a density. CPU integration releases the GIL in
    single-threaded numba code. The optional OpenCL runner is borrowed for
    eligible independent endpoints. Input ports must exist in each row's model.
    """

    name = "dop853"
    guard_builds = False

    def guard(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> NDArray[np.bool_]:
        """Accept every valid row; no fast-path approximation guard applies."""
        source, budget = context.source, context.budget
        del table, source
        tolerances(budget)
        return np.ones(len(rows), dtype=np.bool_)

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        """Return fixed-width level keys, excluding every apply-only parameter."""
        del context
        keys = np.empty(
            len(rows),
            dtype=[("level", "<i8", (table.level.shape[1],)), ("shift", "S64")],
        )
        keys["level"] = table.level[rows]
        keys["shift"] = table.shift_content[rows]
        return keys

    def cost(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        *,
        budget: float | None = None,
    ) -> NDArray[np.float64]:
        """Estimate CPU fallback work for chunk interleaving, not seconds.

        Supply the positive evolve budget to price eligible CPU rows as DP5(4).
        Without it, return DOP853 prices as in the generic Kernel cost contract.
        Backend selection happens later, on the scheduler's ready wave.
        """
        duration = table.duration_ns[rows]
        scale = 1.0 if budget is None else cpu_work_scale(table, rows, budget)
        return np.asarray(
            0.8 * scale * (1.0 + table.tones[rows]) * np.maximum(1.0, duration / 0.1),
            dtype=np.float64,
        )

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> Prepared:
        """Copy each key's secular operators; table/rows are C5 representatives.

        Raises ValueError for an invalid budget or inconsistent model dimensions.
        ModelSource lookup errors propagate, without reading initial_density.
        """
        source, budget = context.source, context.budget
        del table, rows
        tolerances(budget)
        models = [
            source.shifted_model(
                tuple(int(v) for v in key["level"]), bytes(key["shift"])
            )
            for key in keys
        ]
        return prepare_models(models, include_transfer=True)

    def guard_prepared(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> None:
        """Decline guard preparation handoff; the engine calls guard normally."""
        source, budget = context.source, context.budget
        del table, rows, source, budget

    def bind_input(
        self,
        prepared: Prepared,
        key_index: int,
        table: SegmentTable,
        rows: NDArray[np.int64],
        source_initial: NDArray[np.complex128],
        context: KernelContext,
    ) -> None:
        """Decline input binding; apply uses the model-only prepared payload."""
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
        """Advance independent rows or consecutive same-timeline intervals.

        Supply this kernel's prepared models and the segment table they cover.
        rows selects global segment IDs; key_index and the writable states
        array align with rows and select the models and input densities.
        Rows chain when their time supports touch within 1e-9 ns. A chain's
        first states slot supplies its input; each slot receives that interval's
        endpoint in its own model eigenbasis. Later input slots are ignored.
        A basis overlap is applied on model changes within a chain. Across
        calls, the engine supplies the next input in the next model's basis.
        Active envelope knots split rows into integration intervals. The step
        size resets at the start of each interval. CPU DP5(4) uses its own seed;
        CPU DOP853 and OpenCL use the shared seed. A narrow interval limits only
        its own steps.
        Pulse-local sample endpoints and row-local carrier phases are retained.
        Samples outside the row's envelope window and all flux waveform samples
        are ignored. Constant envelopes add no internal stops.
        Independent rows use sigma(t)=exp(+i*2*pi*H0*t) rho(t)
        exp(-i*2*pi*H0*t), integrating the full transformed drive and dissipator,
        then return to the model eigenbasis. Secular rates are invariant under
        this rotation; explicit L terms are transformed with the density. Each row keeps its
        own adaptive step controller and original normalized RMS error norm,
        independent of the other rows in the call. There is no gain grouping or
        pooled RMS. On CPU, context.plan specifies the frame, chain and
        DP5(4) mask; unmarked rows use DOP853. On OpenCL, context.opencl
        supplies the device runner and tableau for the entire admitted batch,
        with no CPU plan required. DP5(4) divides both DOP853 tolerances by
        three on either device. Each interval uses the complete row's local
        tolerances derived from context.budget, not an end-to-end error bound.
        Within one evolve, independent CPU rows with identical inputs share
        one solve. Every row receives its endpoint; CPU tableau counters count
        only solves, not copies. No adaptive history carries between intervals,
        rows or calls. Row order and worker/apply partition do not change an
        independent row's numerical path, including mixed IP/lab calls.
        Every row in a touching chain retains the lab-frame
        runner, with local tolerances capped by budget divided by accumulated
        bare spectral phase. This prevents local GHz integration error from
        becoming a biased waiting frequency. Dispatch fixes
        frames and chain membership from the complete timeline. Apply executes
        those decisions even when a prepared-payload boundary splits a chain.
        A row selected after an apply refusal is integrated independently.
        No RWA, drive truncation, splitting or envelope changes are made.

        Raises ValueError for a missing CPU plan, incompatible prepared data,
        invalid state/index shapes or prepared indices, or absent ports.
        Raises TypeError for another family's CPU plan. RuntimeError
        signals a numerical or OpenCL execution failure; earlier rows may have
        advanced. A shared failure identifies the producing batch with
        SharedApplyFailure. A context with an OpenCL runner accepts only pre-admitted
        independent rows. OpenCL endpoints are symmetrized and normalized; CPU
        endpoints are unmodified. Neither clips.

        Return an all-False bool mask aligned with rows; no post-apply check.
        """
        opencl = context.opencl
        cpu_plan = None
        if opencl is None:
            plan = context.plan
            if plan is None:
                raise ValueError("DOP853 requires a row plan")
            if not isinstance(plan, DOP853Plan):
                raise TypeError("DOP853 requires its own row plan")
            cpu_plan = plan
        budget = context.budget
        tolerances(budget)
        if not isinstance(prepared, DOP853Prepared):
            raise ValueError("DOP853 requires its own prepared data")
        if key_index.shape != rows.shape or states.shape[0] != len(rows):
            raise ValueError("DOP853 state/index shape mismatch")
        if len(rows) == 0:
            return np.zeros(len(rows), dtype=np.bool_)
        models = prepared.models
        if states.shape[1:] != (models.energies.shape[1],) * 2:
            raise ValueError("DOP853 state shape mismatch")
        if np.any(key_index < 0) or np.any(key_index >= len(models.ports)):
            raise ValueError("DOP853 prepared index out of range")
        playing = np.arange(table.tone_port.shape[1])[None, :] < table.tones[rows, None]
        if np.any(playing & (table.tone_port[rows] >= models.ports[key_index, None])):
            raise ValueError("DOP853 tone port absent from model")
        data = EndpointData(prepared.models, packed_segments(table, context.work_plan))
        if cpu_plan is not None:
            solved = _advance_cpu(
                data, table, (rows, key_index), states, context, cpu_plan
            )
            _report_cpu_tableaux(context, self.name, cpu_plan, solved)
        if opencl is not None:
            runner, dp54 = opencl
            states[:] = runner.advance(
                data, (rows, key_index), states, budget, dp54=dp54
            )
            context.work_plan.routing.ran_opencl(self.name, len(rows), dp54=dp54)
        return np.zeros(len(rows), dtype=np.bool_)


def _advance_cpu(
    data: EndpointData,
    table: SegmentTable,
    row_models: tuple[NDArray[np.int64], NDArray[np.int64]],
    states: NDArray[np.complex128],
    context: ApplyContext,
    plan: DOP853Plan,
) -> NDArray[np.int64]:
    complete = context.work_plan.complete_table
    if complete is None or len(complete.timeline) < 2:
        return _advance_representatives(data, row_models, states, context.budget, plan)
    return context.work_plan.direct_endpoints().advance(
        data, table, row_models, states, context.budget, plan
    )


def _report_cpu_tableaux(
    context: ApplyContext, name: str, plan: DOP853Plan, rows: NDArray[np.int64]
) -> None:
    routing = context.work_plan.routing
    if routing.enabled:
        dp54 = plan.cpu_dp54
        count = 0 if dp54 is None else int(np.count_nonzero(dp54[rows]))
        routing.ran_cpu_dop853(name, len(rows), count)


def prepare_models(
    models: list[SecularModel], *, include_transfer: bool = False
) -> DOP853Prepared:
    """Copy equal-size model operators for direct endpoints; reject size mismatch.

    Set include_transfer for the full secular bath, or leave it false for
    element-wise fractional tails of families that have not migrated.
    """
    # ADR-0078: pack the shared bath terms instead of deriving them in DOP853.
    return DOP853Prepared(pack_models(models, include_transfer=include_transfer))


def advance_endpoints(
    data: EndpointData,
    row_models: tuple[NDArray[np.int64], NDArray[np.int64]],
    states: NDArray[np.complex128],
    budget: float,
    plan: DOP853Plan,
) -> None:
    """Integrate density endpoints with caller-selected frames and local errors.

    data supplies validated packed model operators and playback arrays.
    row_models contains global row IDs and their packed model indices,
    aligned with writable complex states of shape (rows,M,M) in each model's
    eigenbasis. plan supplies global-row frames and chain IDs; no frame selection
    occurs here. Each chain reads its first slot and writes every endpoint;
    independent interaction-frame rows read their own slots and return from
    the H0-rotating frame to the model eigenbasis at the row's end.

    Local rtol=min(1e-4, 0.03*budget) and atol=min(1e-6, 0.0003*budget)
    follow the shared DOP853 budget policy, without a fixed step ceiling.
    The chain runner retains the full-density RMS norm and caps lab-frame
    errors by budget divided by bare spectral phase. Rows marked cpu_dp54
    use DP5(4) and one third of both DOP853 tolerances. These are local
    controls, not a whole-sequence error bound.
    Active control knots still stop integration and reset the step seed.
    No normalization, clipping, RWA or bath splitting occurs.

    budget must be finite and positive even with empty rows; otherwise raise
    ValueError. RuntimeError signals numerical failure and can leave earlier
    endpoints written. Packed inputs must satisfy their data contracts.
    """
    controls = tolerances(budget)
    rows, key_index = row_models
    if not len(rows):
        return
    interaction = plan.frame[rows] == "interaction"
    boundaries = np.r_[
        0, np.flatnonzero(interaction[1:] != interaction[:-1]) + 1, len(rows)
    ]
    for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        selected = rows[begin:end]
        dp54 = (
            np.zeros(len(selected), dtype=np.bool_)
            if plan.cpu_dp54 is None
            else plan.cpu_dp54[selected]
        )
        chain_rows = ChainRows(selected, key_index[begin:end], plan.chain, dp54)
        if interaction[begin]:
            _run_interaction(data, chain_rows, states[begin:end], controls)
        else:
            _run(
                data,
                chain_rows,
                states[begin:end],
                controls._replace(phase_budget=budget),
            )
