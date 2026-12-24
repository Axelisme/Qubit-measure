# tolerated(file-size): Period building, guarded continuation, and playback
# share prepared trajectories and their warmup array layouts.
"""Constant-tone Hilbert propagators with compact secular Strang stepping."""

from dataclasses import dataclass
from functools import partial
from typing import Literal, NamedTuple

import numpy as np
from numba import types
from numba.extending import register_jitable
from numpy.typing import NDArray

from ...compilation import warmup_njit
from ..kernel import ApplyContext, GuardResult, KernelContext, Prepared, SegmentTable
from ..secular import SecularModel
from ..workplan import ResourceHandle
from . import _period_sambe
from ._cf4_grid import coarse_count, finer_count, spectral_width
from ._cf4_spectral import CF4Nodes, build_nodes, spectral_prefixes
from ._dop853 import TOLERANCES_TYPE, Tolerances, integrate_dense
from ._floquet_period_bath import (
    MAX_SPLIT_ESTIMATE,
    MAX_SUBDIVISIONS,
    PeriodSplitBound,
    ScalarHalfStep,
    advance_grouped,
    advance_step,
    half_step,
    scalar_half,
    split_bound,
)
from ._period_channel import advance, advance_grouped_power, advance_segments
from ._secular import LabBathGenerator, LabBathStep, cached_secular_bath

MIN_FREQUENCY_GHZ = 0.03


@dataclass(frozen=True)
class PeriodBuilder:
    """Dispatch-owned instructions for one constant-tone period key.

    kind selects Sambe, CF4 or dense DOP853. work_limit is the original CF4
    coarse/first-fine N-cubed estimate, passed unchanged to the Sambe guard.
    anchors lists fixed CF4 dependencies, including self for an independent
    anchor; empty means standalone, with no gain sharing. Sambe rejection
    always falls back to standalone CF4 regardless of these dependencies.
    """

    kind: Literal["sambe", "cf4", "dop853"]
    work_limit: float = 0.0
    anchors: tuple[float, ...] = ()


class _Tone(NamedTuple):
    # Model-local drive coordinates shared by independent and anchored builds.
    port: int
    frequency: float
    gain: float


class _DensePeriod(NamedTuple):
    # Numeric-only view for compiled high-carrier endpoint composition and steps.
    times: NDArray[np.float64]
    coefficients: NDArray[np.complex128]
    unitary: NDArray[np.complex128]
    population_half: NDArray[np.complex128]
    coherence_half: NDArray[np.float64]


@dataclass(frozen=True)
class PeriodData:
    """Immutable constant-tone trajectory and secular playback arrays.

    times/coefficients encode DOP853 dense output or CF4 prefixes; unitary is
    U(T). The bath owner supplies a reusable half-period map and maps at other
    lengths. split bounds the required subdivisions. magnus stores the CF4
    Hamiltonian (h0, x, y, signed frequency), or None for other builders.
    spectrum holds a Sambe trajectory instead of dense coefficients when used.
    nbytes charges every retained numeric array, excluding Python overhead.
    """

    times: NDArray[np.float64]
    coefficients: NDArray[np.complex128]
    unitary: NDArray[np.complex128]
    bath: LabBathGenerator
    half_period: ScalarHalfStep | LabBathStep
    split: PeriodSplitBound
    magnus: (
        tuple[
            NDArray[np.complex128],
            NDArray[np.complex128],
            NDArray[np.complex128],
            float,
        ]
        | None
    )

    spectrum: _period_sambe.Spectrum | None = None

    @property
    def nbytes(self) -> int:
        # The transfer layout is shared by the physical source; the bath-step
        # blocks have their own values for this period and count in the payload.
        return (
            (self.spectrum.nbytes if self.spectrum is not None else 0)
            + sum(array.nbytes for array in self.retained_arrays())
            + (sum(a.nbytes for a in self.magnus[:3]) if self.magnus is not None else 0)
        )

    def retained_arrays(self) -> tuple[NDArray[np.generic], ...]:
        half = self.half_period
        maps = (
            (half.population, half.coherence)
            if isinstance(half, ScalarHalfStep)
            else (half.populations, half.decay, *half.blocks)
        )
        return (
            self.times,
            self.coefficients,
            self.unitary,
            self.bath.population_generator,
            self.bath.loss,
            *maps,
        )


@dataclass(frozen=True)
class PeriodAnchor:
    """Evolve-local anchor product, never stored as a resident payload.

    period is the independently built CF4 trajectory and its playback data.
    interaction holds exp(+2*pi*i*H0*t) U(t) only for carrier interpolation;
    gain anchors omit it because their identical H0 phases cancel algebraically.
    WorkPlan resources own and release this product after consumer handoff.
    """

    period: PeriodData
    interaction: NDArray[np.complex128] | None = None


@dataclass(frozen=True)
class _Periods:
    entries: tuple[PeriodData, ...]

    @property
    def nbytes(self) -> int:
        return sum(entry.nbytes for entry in self.entries)


def _check_budget(budget: float) -> None:
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("Floquet period budget must be finite and positive")


_MATRIX = types.complex128[:, ::1]
_HAMILTONIAN_FIELDS = (_MATRIX,) * 3 + (types.float64,)
_DENSE_CONTEXT = types.Tuple(_HAMILTONIAN_FIELDS)
_DENSE_CONTROLS = TOLERANCES_TYPE
_RO_TIMES = types.Array(types.float64, 1, "C", readonly=True)
_RO_MATRIX = types.Array(types.complex128, 2, "C", readonly=True)
_RO_DECAY = types.Array(types.float64, 2, "C", readonly=True)
_RO_PREFIXES = types.Array(types.complex128, 3, "C", readonly=True)
_RO_DENSE = types.Array(types.complex128, 4, "C", readonly=True)
_DENSE_FIELDS = (_RO_TIMES, _RO_DENSE, _RO_MATRIX, _RO_MATRIX, _RO_DECAY)
_DENSE_PERIOD = types.NamedTuple(_DENSE_FIELDS, _DensePeriod)
_RO_SCALAR_HALF = types.NamedTuple((_RO_MATRIX, _RO_DECAY), ScalarHalfStep)
_SCALAR_HALF = types.NamedTuple((_MATRIX, types.float64[:, ::1]), ScalarHalfStep)


@warmup_njit("(float64, complex128[::1], _DENSE_CONTEXT)", nogil=True)
def _rhs(time, flat, context):
    h0, x, y, frequency = context
    size = len(h0)
    phase = 2 * np.pi * frequency * time
    h = h0 + np.cos(phase) * x + np.sin(phase) * y
    return (-2j * np.pi * (h @ flat.reshape(size, size))).ravel()


@warmup_njit("(_DENSE_CONTEXT, complex128[::1], float64, _DENSE_CONTROLS)", nogil=True)
def _integrate_dense(context, state, duration, controls):
    # A callback-free entry point caches the linked shared integrator across
    # processes; the RHS dispatcher itself has a process-specific cache key.
    return integrate_dense(_rhs, context, state, duration, controls)


@register_jitable
def _unitary(matrix: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Retract a near-unitary Hilbert endpoint with one Newton polar step."""
    # DOP853's <= 1e-8 controls and CF4's Hermitian exponentials keep the
    # singular values near one. Newton squares that norm defect without an SVD.
    return 0.5 * (3 * matrix - matrix @ (matrix.conj().T @ matrix))


class _Hamiltonian(NamedTuple):
    """One key's lab-frame Hamiltonian in GHz, before multiplication by 2*pi.

    h0 is the diagonal static matrix with common energy zero removed; x and y
    are the gain-scaled Hermitian drive quadratures; frequency is signed GHz.
    """

    h0: NDArray[np.complex128]
    x: NDArray[np.complex128]
    y: NDArray[np.complex128]
    frequency: float


@dataclass(frozen=True)
class _Neighbour:
    coordinate: float
    period: PeriodData
    interaction: NDArray[np.complex128] | None = None


@dataclass(frozen=True)
class _Continuation:
    # Target-key interpolation supports and its optional shared coarse guard.
    neighbours: list[_Neighbour]
    coarse_nodes: ResourceHandle[CF4Nodes] | None = None


def _continued_prefixes(
    continuation: _Continuation,
    context: _Hamiltonian,
    gain: float,
    tolerance: float,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]] | None:
    # Interpolate gain or carrier between fixed anchors in the interaction picture, then
    # independently check the new key with the original coarse-grid probes.
    neighbours = continuation.neighbours
    h0, x, y, frequency = context
    count = len(neighbours[-1].period.times) - 1
    if any(
        n.period.magnus is None or len(n.period.times) != count + 1 for n in neighbours
    ):
        return None
    coordinates = [n.coordinate for n in neighbours]
    carrier_axis = neighbours[0].interaction is not None
    target = frequency if carrier_axis else gain
    if len(set(coordinates)) != len(coordinates):
        return None
    period = 1 / abs(frequency)
    width = spectral_width(h0, x, y)
    coarse_size = coarse_count(1.5 * period * width)
    if count < finer_count(coarse_size):
        return None
    times = np.linspace(0.0, period, count + 1)
    # Gain anchors have identical model, carrier and uniform grid. Their H0
    # phases cancel algebraically, avoiding repeated exponentials and roundoff.
    # Carrier anchors instead require the explicit IP transform below.
    weights = []
    for index in range(len(neighbours)):
        weight = 1.0
        for other, coordinate in enumerate(coordinates):
            if other != index:
                weight *= (target - coordinate) / (coordinates[index] - coordinate)
        weights.append(weight)
    if carrier_axis:
        interactions = tuple(
            n.interaction for n in neighbours if n.interaction is not None
        )
        if len(interactions) != len(neighbours):
            return None
        candidate = _interpolate_prefixes(interactions, tuple(weights))
        # Equal phase q means different physical times at different carriers.
        # Restore this key's lab frame only after interpolating IP trajectories.
        candidate *= np.exp(
            -2j * np.pi * times[:, None, None] * np.diag(h0)[None, :, None]
        )
    else:
        candidate = _interpolate_prefixes(
            tuple(n.period.coefficients for n in neighbours), tuple(weights)
        )
    return _guarded_prefixes(
        context, times, candidate, tolerance, coarse_size, continuation.coarse_nodes
    )


def _guarded_prefixes(
    context: _Hamiltonian,
    times: NDArray[np.float64],
    candidate: NDArray[np.complex128],
    tolerance: float,
    coarse_size: int,
    coarse_nodes: ResourceHandle[CF4Nodes] | None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    # Keep the coarse numerical certificate and its independent refinement
    # together; shared spectral nodes alter neither the probes nor tolerance.
    h0, x, y, frequency = context
    count = len(candidate) - 1
    if coarse_nodes is None:
        _, coarse = _magnus_prefixes(h0, x, y, frequency, coarse_size)
    else:
        nodes = coarse_nodes.get(
            partial(build_nodes, h0, x, y, float(np.sign(frequency)), coarse_size)
        )
        coarse = spectral_prefixes(
            nodes.values, nodes.outgoing, nodes.overlaps, nodes.transitions, frequency
        )
    error = float(
        np.max(
            [
                np.linalg.norm(candidate[j * count // 8] - coarse[j * coarse_size // 8])
                for j in range(9)
            ]
        )
    )
    if coarse_nodes is not None:
        # The spectral recurrence changes only guard rounding. Near the decision
        # boundary, retain the original Padé comparison. Rejected predictions
        # also refine from the original coarse array to keep fallback bitwise.
        roundoff = 128 * np.finfo(float).eps * coarse_size * len(h0)
        if not np.isfinite(error) or error >= tolerance - roundoff:
            _, coarse = _magnus_prefixes(h0, x, y, frequency, coarse_size)
            if np.isfinite(error) and abs(error - tolerance) <= roundoff:
                error = max(
                    np.linalg.norm(
                        candidate[j * count // 8] - coarse[j * coarse_size // 8]
                    )
                    for j in range(9)
                )
    if not np.isfinite(error) or error > tolerance:
        times, fine = _magnus_refine(context, tolerance, coarse_size, coarse)
        return times, fine
    return times, candidate


# Gain groups use up to four anchors; carrier groups always use four.
@warmup_njit(
    "(UniTuple(_RO_PREFIXES, 2), UniTuple(float64, 2))",
    "(UniTuple(_RO_PREFIXES, 3), UniTuple(float64, 3))",
    "(UniTuple(_RO_PREFIXES, 4), UniTuple(float64, 4))",
    nogil=True,
)
def _interpolate_prefixes(prefixes, weights):
    # Fuse the weighted sum without a table-sized temporary for each anchor.
    # Anchor order matches the scalar Lagrange sum; no fast-math reassociation.
    candidate = np.zeros_like(prefixes[0])
    for index in range(len(weights)):
        for step in range(candidate.shape[0]):
            for row in range(candidate.shape[1]):
                for column in range(candidate.shape[2]):
                    candidate[step, row, column] += (
                        weights[index] * prefixes[index][step, row, column]
                    )
    return candidate


def _build(
    model: SecularModel,
    tone: _Tone,
    builder: PeriodBuilder,
    context: KernelContext,
    *,
    neighbours: _Continuation | None = None,
) -> PeriodData:
    budget = context.budget
    port, frequency, gain = tone
    size = len(model.energies_ghz)
    period = 1 / abs(frequency)
    drive = model.drives[port]
    # Removing the common energy zero only changes an unobservable global phase.
    h0 = np.diag(model.energies_ghz - model.energies_ghz[0]).astype(complex)
    x, y = gain * drive.in_phase_ghz, gain * drive.quadrature_ghz
    magnus = None
    spectrum = None
    spectral = (
        _period_sambe.build(model, port, frequency, gain, budget, builder.work_limit)
        if builder.kind == "sambe"
        else None
    )
    if spectral is not None:
        spectrum, final = spectral
        times = np.array([0.0, period])
        coefficients = np.empty((0, 0, size, size), dtype=complex)
    elif builder.kind != "dop853":
        # Low carriers make Schrödinger DOP853 resolve many unobservable H0 turns.
        # CF4 exponentiates H0 exactly; only carrier motion needs approximation.
        tolerance = min(1e-4, budget * 0.1)
        continued = (
            _continued_prefixes(
                neighbours,
                _Hamiltonian(h0, x, y, frequency),
                gain,
                tolerance,
            )
            if neighbours is not None
            else None
        )
        if continued is None:
            times, coefficients = _magnus_build(h0, x, y, frequency, tolerance)
        else:
            times, coefficients = continued
        final = coefficients[-1]
        magnus = (h0, x, y, frequency)
        for array in (h0, x, y):
            array.setflags(write=False)
    else:
        # Keep budget scaling for tighter requests. The cap is calibrated for
        # population and coherent-projection playback through 10 us.
        tolerance = min(1e-8, budget * 1e-4)
        times, coefficients, final = _integrate_dense(
            (h0, x, y, frequency),
            np.eye(size, dtype=complex).ravel(),
            period,
            Tolerances(tolerance, tolerance * 0.01, period / 4, np.inf, 0),
        )
        coefficients = coefficients.reshape(-1, 8, size, size)
    bath = cached_secular_bath(context.source, model.level).lab_generator(model)
    entry = PeriodData(
        times,
        coefficients,
        _unitary(final.reshape(size, size)),
        bath,
        half_step(bath, period / 2),
        split_bound(model, *tone, context=context),
        magnus,
        spectrum,
    )
    for array in entry.retained_arrays():
        if not np.isfinite(array).all():
            raise RuntimeError("Floquet period preparation produced nonfinite data")
        array.setflags(write=False)
    return entry


def _build_anchor(
    model: SecularModel, tone: _Tone, context: KernelContext, *, carrier_axis: bool
) -> PeriodAnchor:
    period = _build(model, tone, PeriodBuilder("cf4"), context)
    if not carrier_axis:
        return PeriodAnchor(period)
    energies = model.energies_ghz - model.energies_ghz[0]
    interaction = (
        np.exp(2j * np.pi * period.times[:, None, None] * energies[None, :, None])
        * period.coefficients
    )
    return PeriodAnchor(period, interaction)


def _dependencies_reusable(
    dependencies: list[tuple[float, ResourceHandle[PeriodAnchor]]], consumer: float
) -> bool:
    """Return whether every dependency can still serve this consumer."""
    return bool(dependencies) and all(
        not handle.released
        and (
            consumer in handle.remaining_consumers
            or (not handle.sealed and consumer not in handle.actual_consumers)
        )
        for _, handle in dependencies
    )


def _prepare_entry(
    model: SecularModel, tone: _Tone, context: KernelContext
) -> PeriodData:
    # Both interpolation axes share admission, single-flight construction and
    # release. Only their physical coordinates and IP transform differ.
    from .._gain_plan import (
        admit_carrier_nodes,
        build_plan,
        carrier_anchor_resource,
        carrier_build_plan,
        gain_anchor_resource,
        period_builder,
    )

    port, frequency, gain = tone
    planned = build_plan(context, model, port, frequency, gain)
    carrier = (
        carrier_build_plan(context, model, port, frequency, gain)
        if planned is None
        else None
    )
    builder = (
        period_builder(model, port, frequency, gain) if planned is None else planned[1]
    )
    consumer = frequency if carrier is not None else gain
    if carrier is not None:
        coordinates = (
            (frequency,) if frequency in carrier.anchors_ghz else carrier.anchors_ghz
        )
        dependencies = [
            (a, carrier_anchor_resource(context, carrier, a)) for a in coordinates
        ]
    elif planned is not None:
        dependencies = [
            (a, gain_anchor_resource(context, planned[0], a)) for a in builder.anchors
        ]
    else:
        dependencies = []
    # Repeated keys never reopen a handed-off or released dependency.
    reusable = _dependencies_reusable(dependencies, consumer)
    if not reusable:
        return _build(model, tone, builder, context)
    for _, handle in dependencies:
        if not handle.sealed:
            handle.admit(consumer)
    neighbours = []
    for coordinate, handle in dependencies:
        anchor_tone = (
            _Tone(port, coordinate, gain)
            if carrier is not None
            else _Tone(port, frequency, coordinate)
        )
        anchor = handle.get(
            partial(
                _build_anchor,
                model,
                anchor_tone,
                context,
                carrier_axis=carrier is not None,
            )
        )
        neighbours.append(_Neighbour(coordinate, anchor.period, anchor.interaction))
    coarse_nodes = (
        admit_carrier_nodes(context, carrier, frequency)
        if carrier is not None
        else None
    )
    entry = (
        neighbours[0].period
        if len(dependencies) == 1 and dependencies[0][0] == consumer
        else _build(
            model,
            tone,
            builder,
            context,
            neighbours=_Continuation(neighbours, coarse_nodes),
        )
    )
    if coarse_nodes is not None:
        coarse_nodes.handoff(consumer)
    for _, handle in dependencies:
        handle.handoff(consumer)
    return entry


_PADE_RADIUS = 0.9504178996162932


@register_jitable
def _pade(matrix, identity):
    square = matrix @ matrix
    fourth = square @ square
    sixth = fourth @ square
    odd = matrix @ (8648640.0 * identity + 277200.0 * square + 1512.0 * fourth + sixth)
    even = 17297280.0 * identity + 1995840.0 * square + 25200.0 * fourth + 56.0 * sixth
    return np.ascontiguousarray(np.linalg.solve(even - odd, even + odd))


@register_jitable
def _hermitian_exponential(h, step):
    # Scaling and squaring with the [7/7] Pade approximant. Its double-
    # precision backward-error radius is 0.9504178996162932. Centering the
    # spectrum reduces scaling without changing the returned global phase.
    size = len(h)
    center = np.trace(h).real / size
    identity = np.eye(size, dtype=np.complex128)
    matrix = (-2j * np.pi * step) * (h - center * identity)
    norm = np.max(np.sum(np.abs(matrix), axis=0))
    squarings = max(0, int(np.ceil(np.log2(max(norm / _PADE_RADIUS, 1.0)))))
    matrix = matrix / 2.0**squarings
    result = _pade(matrix, identity)
    for _ in range(squarings):
        result = result @ result
    return np.exp(-2j * np.pi * step * center) * result


@register_jitable
def _magnus_nodes(h0, x, y, frequency, time, step):
    # Fourth-order commutator-free Magnus, two Gauss nodes and two exponentials.
    a = (3 - 2 * np.sqrt(3)) / 12
    b = (3 + 2 * np.sqrt(3)) / 12
    first = 2 * np.pi * frequency * (time + (0.5 - np.sqrt(3) / 6) * step)
    last = 2 * np.pi * frequency * (time + (0.5 + np.sqrt(3) / 6) * step)
    h1 = h0 + np.cos(first) * x + np.sin(first) * y
    h2 = h0 + np.cos(last) * x + np.sin(last) * y
    return a * h1 + b * h2, b * h1 + a * h2


@register_jitable
def _magnus_step(h0, x, y, frequency, time, step):
    left, right = _magnus_nodes(h0, x, y, frequency, time, step)
    return _hermitian_exponential(left, step) @ _hermitian_exponential(right, step)


_compiled_step = warmup_njit(
    "(_RO_MATRIX, _RO_MATRIX, _RO_MATRIX, float64, float64, float64)",
    nogil=True,
)(_magnus_step)


@warmup_njit("(_MATRIX, _MATRIX, _MATRIX, float64, int64)", nogil=True)
def _compiled_prefixes(h0, x, y, frequency, count):
    period = 1 / abs(frequency)
    times = np.linspace(0.0, period, count + 1)
    prefixes = np.empty((count + 1, len(h0), len(h0)), dtype=np.complex128)
    prefixes[0] = np.eye(len(h0), dtype=np.complex128)
    for j in range(count):
        prefixes[j + 1] = (
            _magnus_step(h0, x, y, frequency, times[j], period / count) @ prefixes[j]
        )
    return times, prefixes


def _batch_exponential(h, step):
    size = h.shape[-1]
    identity = np.eye(size, dtype=np.complex128)
    center = h.trace(axis1=-2, axis2=-1).real[:, None, None] / size
    matrix = (-2j * np.pi * step) * (h - center * identity)
    norm = np.max(np.sum(np.abs(matrix), axis=1), axis=1)
    squarings = np.ceil(np.log2(np.maximum(norm / _PADE_RADIUS, 1.0))).astype(int)
    matrix /= 2.0 ** squarings[:, None, None]
    result = _pade(matrix, identity)
    for level in range(squarings.max()):
        mask = squarings > level
        result[mask] = result[mask] @ result[mask]
    return np.exp(-2j * np.pi * step * center) * result


def _batch_cf4(size: int) -> bool:
    # Small matrices need the compiled loop. In the calibrated range, bounded
    # NumPy batches avoid loading two large JIT signatures on first use.
    return 16 <= size <= 32


def _magnus_prefixes(h0, x, y, frequency, count):
    if not _batch_cf4(len(h0)):
        return _compiled_prefixes(h0, x, y, frequency, count)
    period = 1 / abs(frequency)
    step = period / count
    times = np.linspace(0.0, period, count + 1)
    prefixes = np.empty((count + 1, len(h0), len(h0)), dtype=np.complex128)
    prefixes[0] = np.eye(len(h0), dtype=np.complex128)
    # Both nested grids contain a multiple of eight steps. Only the ordered
    # prefix product depends on the preceding step.
    for start in range(0, count, 8):
        nodes = times[start : start + 8, None, None]
        left, right = _magnus_nodes(h0, x, y, frequency, nodes, step)
        steps = _batch_exponential(left, step) @ _batch_exponential(right, step)
        for index, unitary in enumerate(steps, start):
            prefixes[index + 1] = unitary @ prefixes[index]
    return times, prefixes


def _magnus_build(h0, x, y, frequency, tolerance):
    period = 1 / abs(frequency)
    # Keep both grids away from a full spectral turn, where sampled carrier
    # motion can alias. The retained grid stays below half a spectral turn.
    width = spectral_width(h0, x, y)
    count = coarse_count(1.5 * period * width)
    _, coarse = _magnus_prefixes(h0, x, y, frequency, count)
    return _magnus_refine(_Hamiltonian(h0, x, y, frequency), tolerance, count, coarse)


def _magnus_refine(context, tolerance, count, coarse):
    h0, x, y, frequency = context
    # A rejected continuation has already built the independent coarse grid.
    for _ in range(12):
        finer = finer_count(count)
        times, fine = _magnus_prefixes(h0, x, y, frequency, finer)
        # Compare micromotion at eight phase intervals, not just U(T), where
        # errors can cancel. Both grids include these endpoints exactly.
        defects = coarse[:: count // 8] - fine[:: finer // 8]
        error = np.max(np.linalg.norm(defects, axis=(1, 2)))
        if error <= tolerance:
            return times, fine
        count = finer
        coarse = fine
    raise RuntimeError("Floquet Magnus preparation failed to converge")


@warmup_njit("(_RO_TIMES, _RO_DENSE, float64)", nogil=True)
def _dense(times, coefficients, time):
    step = min(np.searchsorted(times, time, side="right") - 1, len(times) - 2)
    step = max(0, step)
    scaled = (time - times[step]) / (times[step + 1] - times[step])
    result = np.zeros_like(coefficients[step, 0])
    for index in range(7):
        result += coefficients[step, 7 - index]
        if index % 2 == 0:
            result *= scaled
        else:
            result *= 1 - scaled
    return coefficients[step, 0] + result


@warmup_njit("(_RO_TIMES, _RO_DENSE, _RO_MATRIX, float64)", nogil=True)
def _dense_fundamental(times, coefficients, unitary, time):
    period = times[-1]
    local = time % period
    if local == 0:
        return unitary if time >= period else np.eye(len(unitary), dtype=np.complex128)
    value = _unitary(_dense(times, coefficients, local))
    if time >= period:
        value = value @ unitary
    return value


@warmup_njit(
    "(_DENSE_PERIOD, float64, float64, _MATRIX, _RO_SCALAR_HALF)",
    "(_DENSE_PERIOD, float64, float64, _MATRIX, _SCALAR_HALF)",
    nogil=True,
)
def _dense_row(entry, origin, duration, rho, tail_bath):
    # Keep endpoint playback, polar correction and all density steps in one
    # nogil call. Tiny dispatcher calls otherwise contend on the worker GIL.
    start = _dense_fundamental(entry.times, entry.coefficients, entry.unitary, origin)
    unitary = start @ entry.unitary @ start.conj().T
    period = entry.times[-1]
    count = int(duration // period)
    tail = duration - count * period
    result = advance(rho, unitary, entry.population_half, entry.coherence_half, count)
    if tail > 0:
        end = _dense_fundamental(
            entry.times, entry.coefficients, entry.unitary, origin + tail
        )
        result = advance(result, end @ start.conj().T, tail_bath[0], tail_bath[1], 1)
    return result


def _fundamental(entry: PeriodData, time: float) -> NDArray[np.complex128]:
    if entry.magnus is None and entry.spectrum is None:
        return _dense_fundamental(entry.times, entry.coefficients, entry.unitary, time)
    period = float(entry.times[-1])
    local = time % period
    if local == 0:
        # Exact boundaries need neither dense playback nor polar correction.
        return (
            entry.unitary
            if time >= period
            else np.eye(len(entry.unitary), dtype=complex)
        )
    if entry.spectrum is not None:
        value = _unitary(_period_sambe.endpoint(entry.spectrum, local))
        return value @ entry.unitary if time >= period else value
    index = min(
        int(np.searchsorted(entry.times, local, side="right")) - 1,
        len(entry.times) - 2,
    )
    assert entry.magnus is not None
    h0, x, y, frequency = entry.magnus
    step = _magnus_step if _batch_cf4(len(h0)) else _compiled_step
    value = (
        step(h0, x, y, frequency, entry.times[index], local - entry.times[index])
        @ entry.coefficients[index]
    )
    value = _unitary(value)
    if time >= period:
        value = value @ entry.unitary
    return value


def _subdivided_row(
    entry: PeriodData,
    origin: float,
    duration: float,
    rho: NDArray[np.complex128],
    subdivisions: int,
) -> NDArray[np.complex128]:
    period = float(entry.times[-1])
    step = period / subdivisions
    boundaries = [
        _fundamental(entry, origin + j * step) for j in range(subdivisions + 1)
    ]
    unitaries = np.array(
        [
            end @ start.conj().T
            for start, end in zip(boundaries[:-1], boundaries[1:], strict=True)
        ]
    )
    half = half_step(entry.bath, step / 2)
    count = int(duration // period)
    tail = duration - count * period
    whole = min(int(tail // step), subdivisions - 1)
    if isinstance(half, ScalarHalfStep):
        result = advance_segments(
            rho, unitaries, half.population, half.coherence, count
        )
        result = advance_segments(
            result, unitaries[:whole], half.population, half.coherence, 1
        )
    else:
        # Capped at the measured small-channel regime: construction and
        # squaring must amortize over many repeated, subdivided periods.
        if len(rho) <= 12 and subdivisions >= 16 and count >= 256:
            result = advance_grouped_power(rho, unitaries, half, count)
        else:
            result = advance_grouped(rho, unitaries, half, count)
        result = advance_grouped(result, unitaries[:whole], half, 1)
    residual = tail - whole * step
    if residual > 0:
        unitary = _fundamental(entry, origin + tail) @ boundaries[whole].conj().T
        result = advance_step(result, unitary, half_step(entry.bath, residual / 2), 1)
    return result


def _row(
    entry: PeriodData,
    frequency: float,
    theta: float,
    duration: float,
    rho: NDArray[np.complex128],
    budget: float,
) -> NDArray[np.complex128]:
    if duration == 0:
        return rho
    period = float(entry.times[-1])
    origin = (theta / (2 * np.pi * frequency)) % period
    subdivisions = entry.split.subdivisions(duration, budget)
    half = entry.half_period
    if isinstance(half, LabBathStep):
        # A forced or last-resort row can play after the grouped guard fails.
        subdivisions = min(subdivisions, MAX_SUBDIVISIONS)
    if subdivisions > 1:
        return _subdivided_row(entry, origin, duration, rho, subdivisions)
    count = int(duration // period)
    tail = duration - count * period
    if (
        isinstance(half, ScalarHalfStep)
        and entry.magnus is None
        and entry.spectrum is None
    ):
        tail_bath = scalar_half(entry.bath, tail / 2) if tail > 0 else half
        dense = _DensePeriod(
            entry.times,
            entry.coefficients,
            entry.unitary,
            half.population,
            half.coherence,
        )
        return _dense_row(dense, origin, duration, rho, tail_bath)
    start = _fundamental(entry, origin)
    unitary = start @ entry.unitary @ start.conj().T
    result = advance_step(rho, unitary, half, count)
    if tail > 0:
        tail_unitary = _fundamental(entry, origin + tail) @ start.conj().T
        result = advance_step(result, tail_unitary, half_step(entry.bath, tail / 2), 1)
    return result


class FloquetPeriodKernel:
    """One constant-tone Hilbert channel for arbitrary, possibly coherent inputs.

    Keys contain level, port, signed frequency in GHz and signed gain, never
    density, duration or start. Immutable payloads retain U(T) and endpoint data.
    Theta translates time by theta/(2*pi*f) mod T. Subperiods and fractional tails
    use the same trajectory with secular D/2,U,D/2 steps; density is not normalized.
    The common bath owner supplies the population and coherence maps, including
    transfer, and the bath rates for the density-free guard. The guard requires
    |f| >= 0.03 GHz and a subdivision count m in 1..64 satisfying
    duration*T**2*Gamma*V**2/m**2 <= 1.0. T=1/|f| is in ns,
    V=2*pi*|gain|*(||X||_2+||Y||_2) in rad/ns, and Gamma is the larger population
    generator norm/coherence decay in 1/ns. With transfer, the owner's estimate
    of its contribution to whole-row split error must fit budget. Playback uses
    the smallest such m.
    Rejected rows can try T6.

    Dispatch selects the builder and fixed gain dependencies. Below 1 GHz, Sambe competes with CF4's original coarse count c and first
    1.5x finer count d, both rounded to eight. Cutoffs 2/3 cost
    0.5*(5**3+7**3)=234 units versus c+d. The common Hilbert dimension cubed
    cancels. This single-threaded 16-level calibration never consults scheduling.
    Adjacent cutoffs compare physical U(q*T), q=0,1/8,...,1, with Frobenius defect
    <= min(1e-4,budget*0.1). The finer spectrum supplies arbitrary endpoints.
    Nonfinite data or sampled unitarity defect above 1e-4 decline. Refinement
    stops at cutoff 12 or before cumulative 0.5*(2*m+1)**3 cost exceeds c+d.
    Rejection preserves independent CF4 bitwise, without gain-anchor sharing.
    This calibrated check assumes cutoff convergence and representative samples,
    not a rigorous all-time error bound. Polar correction and dissipation persist.

    Non-spectral low carriers retain CF4 and scoped gain anchors, as in the README.

    Without transfer, unsubdivided 16-level rows with at least 4096 complete
    periods apply the same D/2,U,D/2 channel by real-matrix binary powering.
    Two real coordinate vectors preserve complex residuals without symmetrizing.
    The other scalar paths keep sequential half-bath/GEMM order. With transfer,
    rows of at most 12 levels, at least 16 subdivisions and at least 256 complete
    periods also use binary powering, after composing one ordered period with
    the owner's coupled half maps. Remainders still play the original steps.
    Powering changes rounding, not splitting or integration tolerances. Its
    matrices are transient (about 1.1 MiB per worker on the 16-level scalar
    path), never cached.

    Higher carriers use DOP853 with min(1e-8,budget*1e-4), max_step=T/4.
    This cap is calibrated through 10 us, not an arbitrary-duration error bound.
    One Newton polar step corrects endpoints before translation and composition.
    Invalid budgets/representatives/payloads raise ValueError; integration or
    nonfinite output raises RuntimeError without rerouting. nbytes charges all
    retained arrays, which remain immutable across reordered/split apply calls.
    """

    name = "floquet_period"
    guard_builds = False

    def guard(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> NDArray[np.bool_]:
        """Return row-local constant-tone, carrier and splitting-estimate validity."""
        return self.assess_guard(table, rows, context).accepted

    @staticmethod
    def _preconditions(
        table: SegmentTable, rows: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        executable = table.tones[rows] == 1
        selected = rows[executable]
        if len(selected):
            executable[executable] = table.constant_envelopes(selected) & (
                np.abs(table.tone_frequency_ghz[selected, 0]) >= MIN_FREQUENCY_GHZ
            )
        return executable

    def assess_guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> GuardResult:
        _check_budget(context.budget)
        executable = self._preconditions(table, rows)
        reason = "requires one constant tone with |carrier| >= 0.03 GHz at fixed flux"
        if not context.check_guard:
            return GuardResult(executable, precondition=reason)
        accepted = executable.copy()
        for index in np.flatnonzero(executable):
            row = rows[index]
            model = table.model(context.source, row)
            tone = _Tone(
                int(table.tone_port[row, 0]),
                float(table.tone_frequency_ghz[row, 0]),
                float(table.tone_amplitude[row, 0]),
            )
            bound = split_bound(model, *tone, context=context)
            duration = float(table.duration_ns[row])
            accepted[index] = (
                duration * bound.legacy_rate <= MAX_SPLIT_ESTIMATE * MAX_SUBDIVISIONS**2
                and bound.subdivisions(duration, context.budget) <= MAX_SUBDIVISIONS
            )
        return GuardResult(
            accepted, accuracy_failed=executable & ~accepted, precondition=reason
        )

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        """Encode level/port/frequency/gain, excluding duration, start and theta."""
        del context
        keys = np.empty(
            len(rows),
            dtype=[
                ("level", "<i8", table.level.shape[1]),
                ("shift", "S64"),
                ("port", "<i8"),
                ("frequency", "<f8"),
                ("gain", "<f8"),
            ],
        )
        keys["level"] = table.level[rows]
        keys["shift"] = table.shift_content[rows]
        if len(rows):
            if np.any(table.tones[rows] != 1):
                raise ValueError("Floquet period keys require one tone")
            keys["port"] = table.tone_port[rows, 0]
            keys["frequency"] = table.tone_frequency_ghz[rows, 0]
            keys["gain"] = table.tone_amplitude[rows, 0]
        return keys

    def cost(self, table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
        """Estimate density steps, proportional to duration times carrier frequency."""
        return 1 + table.duration_ns[rows] * np.abs(table.tone_frequency_ghz[rows, 0])

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> Prepared:
        """Build immutable periods with dispatch-selected builders/work ceilings.

        Keys and rows are aligned representatives that must satisfy the carrier
        and envelope requirements. Contexts carrying planner records reuse fixed gain dependencies;
        standalone WorkPlans use independent builders without gain sharing.
        """
        source, budget = context.source, context.budget
        _check_budget(budget)
        if len(keys) != len(rows) or not np.array_equal(
            keys, self.prepare_keys(table, rows, context)
        ):
            raise ValueError("Floquet period representatives must match keys")
        if not self._preconditions(table, rows).all():
            raise ValueError(
                "Floquet period representatives require a supported constant tone"
            )
        entries = []
        for key in keys:
            model = source.shifted_model(
                tuple(int(v) for v in key["level"]), bytes(key["shift"])
            )
            port, frequency, gain = (
                int(key["port"]),
                float(key["frequency"]),
                float(key["gain"]),
            )
            entries.append(_prepare_entry(model, _Tone(port, frequency, gain), context))
        return _Periods(tuple(entries))

    def guard_prepared(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> None:
        """Decline handoff: the scalar guard builds no propagator."""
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
        """Decline input binding: this channel applies to arbitrary densities."""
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
        """Advance aligned states in place; return all False without a posterior check.

        Uses only table duration, signed frequency and effective start theta.
        No refinement, normalization, retry or dispatch occurs here. Prepared
        data remain read-only across reordered/split calls and worker threads.
        """
        context.require_no_plan()
        budget = context.budget
        _check_budget(budget)
        if not isinstance(prepared, _Periods):
            raise ValueError("Floquet period requires its own prepared payload")
        for index, row in enumerate(rows):
            states[index] = _row(
                prepared.entries[int(key_index[index])],
                float(table.tone_frequency_ghz[row, 0]),
                float(table.tone_theta_rad[row, 0]),
                float(table.duration_ns[row]),
                states[index],
                budget,
            )
        if not np.isfinite(states).all():
            raise RuntimeError("Floquet period apply produced nonfinite density")
        return np.zeros(len(rows), dtype=np.bool_)
