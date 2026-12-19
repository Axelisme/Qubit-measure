"""State-conditioned coherent fields before scattering and calibration."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from functools import lru_cache
from struct import pack
from sys import getsizeof

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ._cavity_modes import flat_mode_integral
from ._constant import ConstantLine
from ._photon_trace import flat_photon_traces, photon_trace
from ._trajectories import PathFields, line_parameters
from .model import ReadoutModel, RealArray, Receiver, readonly_array
from .request import PiecewiseLinearEnvelope, ReadoutPulse


def cavity_fields(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    times_ns: RealArray,
    *,
    initial_field: NDArray[np.complex128] | None = None,
    initial_time_ns: float = 0.0,
) -> NDArray[np.complex128]:
    """Return coherent intracavity alpha, shaped (time,state,cavity), in sqrt(photons).

    model sets joint-state order, resonant frequencies, reciprocal shared-line
    damping and the rotating reference. pulses are incident fields in that
    reference's pulse-local convention. Pulse contributions add coherently,
    including ringdown and overlapping/different-start supports. times_ns is a
    finite nonempty strictly increasing emitted-ns vector.
    initial_field is a finite complex (cavity,) field shared by all states, in
    sqrt(photons) in model's rotating reference at initial_time_ns. None means
    zero. initial_time_ns is finite nonnegative absolute emitted ns, default 0,
    in the same origin as pulses and times_ns. Only pulse history at/after that
    time propagates; pulse-local envelopes and phases are never restarted.
    Omitting both equals explicit vacuum at t=0, including mid-pulse queries.
    Empty pulses retain homogeneous memory decay. Invalid fields/times raise
    ValueError. A query before initial_time_ns names both times in ValueError.

    States remain fixed branches: directional population rates do not mix them.
    Receiver delay, gain, offset, noise and mismatch scattering phases do not
    change intracavity fields. Output owns its complex128 storage. Invalid
    coordinates or envelope values raise ValueError; solver failure raises
    RuntimeError. All-flat pulse tuples use singular-safe ConstantLine
    propagators. Shaped tuples use the field ODE with rtol=1e-9 and atol=1e-11.
    """
    times = _cavity_times(times_ns)
    initial = _initial_field(initial_field, model.cavity_count)
    _validate_origin(initial_time_ns, float(times[0]))
    if pulses and all(pulse.envelope is None for pulse in pulses):
        return _flat_fields(model, pulses, times, initial, initial_time_ns)
    fields = _memory_fields(model, times, initial, initial_time_ns)
    for pulse in pulses:
        # Integrate near this carrier, then restore the caller's pulse-local
        # rotating coordinates. Absolute microwave frequencies need no ODE steps.
        carrier_model = replace(model, reference_frequency_ghz=pulse.frequency_ghz)
        path = PathFields(
            carrier_model,
            pulse,
            times,
            1e-9,
            1e-11,
            start_ns=initial_time_ns,
        )
        phase = np.exp(
            -2j
            * np.pi
            * (pulse.frequency_ghz - model.reference_frequency_ghz)
            * (times - pulse.start_ns)
        )
        fields += path.baseline(times) * phase[:, None, None]
    return fields


def cavity_photons(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    times_ns: RealArray,
    initial_field: NDArray[np.complex128] | None = None,
    initial_time_ns: float = 0.0,
) -> RealArray:
    """Return owned float64 photon numbers shaped (time, state, cavity).

    model supplies state order, cavity frequencies, shared-line damping and the
    rotating reference. States stay fixed; population rates and the receiver
    do not enter the result. pulses are coherent incident ReadoutPulse records
    in the model reference. Overlaps add as fields before taking |alpha|².
    Empty pulses leave only free decay. times_ns is a finite, nonempty,
    strictly increasing vector of absolute emitted times in ns.

    initial_field is a finite complex (cavity,) vector in sqrt(photons) in the
    model reference, shared by all states at initial_time_ns. None means vacuum.
    initial_time_ns is finite and nonnegative and uses the same absolute ns
    origin as pulses and queries. Earlier pulse history is not propagated;
    pulse-local carrier phase and envelope coordinates do not restart there.

    Use the closed form for constant envelopes, evaluated in batches across
    query times. Use the midpoint value of each shaped-pulse segment while the
    carrier keeps rotating. Split piecewise-linear envelopes at their knots and
    declared breakpoints, and subdivide until the change per segment is at most
    1/1024 of the envelope's peak magnitude. Split other callables at declared
    breakpoints and subdivide each interval uniformly. Use enough segments to
    make each at most 1/2048 of the pulse duration, with a minimum per interval
    of 512 or 2048 divided by the interval count (rounded down), whichever is
    smaller, but at least one. The grid does not depend on the query times.

    Invalid time coordinates, initial fields or nonfinite sampled incident
    values raise ValueError. Nonfinite analytic propagation raises RuntimeError.
    """
    times = _cavity_times(times_ns)
    initial = _initial_field(initial_field, model.cavity_count)
    _validate_origin(initial_time_ns, float(times[0]))
    near, converted, field = _near_carrier(model, pulses, initial, initial_time_ns)
    return photon_trace(near, converted, times, field, initial_time_ns)


def cavity_flat_photons(
    model: ReadoutModel, pulses: tuple[ReadoutPulse, ...], times_ns: RealArray
) -> RealArray:
    """Return (point, time, state, cavity) photons for independent flat tones.

    Supply one finite flat pulse from 0 ns per point, starting from vacuum,
    and a matching row of sorted nonnegative query ns (repeated times allowed).
    Invalid inputs raise ValueError; nonfinite propagation raises RuntimeError.
    """
    times = np.asarray(times_ns, dtype=np.float64)
    if (
        not pulses
        or times.ndim != 2
        or times.shape[0] != len(pulses)
        or not np.isfinite(times).all()
        or np.any(times < 0)
        or np.any(np.diff(times, axis=1) < 0)
        or any(p.start_ns != 0 or p.envelope is not None for p in pulses)
    ):
        raise ValueError("expected flat pulses from zero and sorted query rows")
    if times.shape[1] == 0:
        return np.empty((*times.shape, len(model.state_labels), model.cavity_count))
    # Use a frame fixed by the model, not by batch membership or order.
    near = replace(model, reference_frequency_ghz=float(model.frequencies_ghz[0, 0]))
    photons = flat_photon_traces(near, pulses, times)
    if photons is not None:
        return photons
    output = []
    for pulse, row in zip(pulses, times, strict=True):
        unique, index = np.unique(row, return_inverse=True)
        output.append(cavity_photons(model, (pulse,), unique)[index])
    return np.stack(output)


@dataclass(frozen=True)
class CavityFieldAverage:
    """Owned second moments in the ReadoutModel's fixed joint-state order.

    photons: (state,cavity) dimensionless time average of |alpha_s,r|².
    field_products: (state,cavity,state,cavity) complex128 average alpha_s,r conj(alpha_u,q),
        in photons. Flattening each (state,resonator) pair gives a Hermitian
        positive-semidefinite matrix, up to floating-point roundoff. photons is
        its real diagonal. Both include coherent carrier interference, not
        products of separately averaged fields. No population mixing occurs.
    """

    photons: RealArray
    field_products: NDArray[np.complex128]


@dataclass(frozen=True)
class CavitySpanResult:
    """Fixed-branch cavity products in model state order for one interval.

    average: owned same-time quadratic moments over the requested interval.
    final_fields: owned complex128 (state,cavity) fields at the interval end,
        in sqrt(photons) in the original model reference, including ringdown.
    """

    average: CavityFieldAverage
    final_fields: NDArray[np.complex128]


@dataclass(frozen=True, slots=True)
class _FlatSpan:
    products: NDArray[np.complex128]
    final: NDArray[np.complex128]


class CavityAverageCache:
    """Byte-bounded owner of exact flat second moments and span endpoints.

    max_bytes: nonnegative integer resident limit, default 64 MiB, fixed for this
        owner. Zero disables admission. Oversized results still return normally;
        existing entries remain, with no eviction. Calls must be serialized.
    hits/misses: cumulative flat lookups found/not found across average and span,
        including failed solves after lookup. Invalid and shaped/callable inputs
        bypass lookups; see each method for its other bypass conditions.
    resident_bytes: retained keys, whole owned array allocations and dictionary
        storage in bytes; zero after construction or clear(). Active calculation
        workspaces and caller-owned return arrays are outside this limit.

    Keys use exact model and pulse content, coordinates and initial fields.
    The shared capacity covers both entry kinds; only successful flat solves
    are admitted. Hits and misses return independent writable arrays.
    Constructor raises ValueError for a noninteger or negative capacity. Solver
    errors propagate without admission. This owner retains no model or callback.
    """

    def __init__(self, max_bytes: int = 64 * 1024**2) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("cavity cache max_bytes must be a nonnegative integer")
        self._max_bytes = max_bytes
        self.hits: int = 0
        self.misses: int = 0
        self.resident_bytes: int = 0
        self._results: dict[bytes, NDArray[np.complex128] | _FlatSpan] = {}
        self._payload_bytes = 0

    @property
    def max_bytes(self) -> int:
        """Fixed nonnegative resident capacity in bytes; zero disables admission."""
        return self._max_bytes

    def clear(self) -> None:
        """Release all resident content and storage, preserving hits/misses."""
        self._results = {}
        self._payload_bytes = 0
        self.resident_bytes = 0

    def span(
        self,
        model: ReadoutModel,
        pulses: tuple[ReadoutPulse, ...],
        start_ns: float,
        end_ns: float,
        *,
        initial_field: NDArray[np.complex128] | None = None,
        initial_time_ns: float = 0.0,
    ) -> CavitySpanResult:
        """Return owned second moments and all-state fields at the interval end.

        Inputs have the same units, fixed state order and history as average().
        The endpoints must also be valid for cavity_fields as float64 query
        times: finite, strictly increasing and not before initial_time_ns.
        Rounding can make distinct endpoints coincide and raise ValueError.

        For a nonempty flat pulse tuple starting from memory at start_ns, one
        solve supplies both products when the solvers use the same boundaries
        and the inputs have an exact key. Two-cavity spans with at most one
        active tone per subinterval use closed-form mode integrals if the modes
        and drive are well conditioned. Other flat spans use the general
        coherent integrator. Pulses starting at or after end_ns keep their
        timing, carrier and phase but their amplitudes do not affect reuse.
        Inputs that cannot share a solve use separate solvers without admission.
        Invalid input or solver failures propagate without a partial result.
        """
        initial = _average_initial(
            model, start_ns, end_ns, initial_field, initial_time_ns
        )
        if (
            not pulses
            or any(p.envelope is not None for p in pulses)
            or not _same_flat_timeline(start_ns, end_ns, initial_time_ns)
        ):
            return _uncached_span(
                model, pulses, start_ns, end_ns, initial, initial_time_ns
            )
        # ADR-0078: ADC owns the exact content key and both solver products.
        key = _flat_span_key(
            model, pulses, (start_ns, end_ns, initial_time_ns), initial
        )
        if key is None:
            return _uncached_span(
                model, pulses, start_ns, end_ns, initial, initial_time_ns
            )
        cached = self._results.get(key)
        if isinstance(cached, _FlatSpan):
            self.hits += 1
            return CavitySpanResult(
                _field_average(cached.products.copy()), cached.final.copy()
            )
        self.misses += 1
        near, converted, memory = _near_carrier(model, pulses, initial, initial_time_ns)
        solved = _single_tone_integral(near, converted, start_ns, end_ns, memory)
        if solved is None:
            solved = _flat_integral(
                near, converted, start_ns, end_ns, memory, initial_time_ns
            )
        # Use the same two query times and rotation as cavity_fields applies.
        times = np.array([start_ns, end_ns], dtype=np.float64)
        delta = near.reference_frequency_ghz - model.reference_frequency_ghz
        final = solved.final.copy()
        final *= _reference_rotation(delta, times)[-1]
        self._admit(key, _FlatSpan(solved.products.copy(), final.copy()))
        return CavitySpanResult(_field_average(solved.products), final)

    def average(
        self,
        model: ReadoutModel,
        pulses: tuple[ReadoutPulse, ...],
        start_ns: float,
        end_ns: float,
        *,
        initial_field: NDArray[np.complex128] | None = None,
        initial_time_ns: float = 0.0,
    ) -> CavityFieldAverage:
        """Return owned second moments with exact flat-content reuse.

        model fixes joint-state order and ns/GHz units. pulses are ordered
        coherent ReadoutPulse inputs, with absolute supports and local phases.
        Finite absolute emitted endpoints require end_ns > start_ns >=
        initial_time_ns. initial_field is a finite complex (cavity,) shared field in
        sqrt(photons) in model's reference at initial_time_ns (finite nonnegative
        ns). None means vacuum; the default origin is zero. History, cross-state
        and cross-carrier products and ringdown follow cavity_field_average.
        Shaped/callable inputs bypass reuse and retain its quadrature tolerances.
        Invalid inputs raise ValueError; solver/convergence failures propagate
        without admission. Capacity exhaustion still returns the computed result.
        Result arrays are writable independent copies on hits and misses.
        """
        initial = _average_initial(
            model, start_ns, end_ns, initial_field, initial_time_ns
        )
        if any(p.envelope is not None for p in pulses) or not (
            pulses or np.any(initial)
        ):
            return cavity_field_average(
                model,
                pulses,
                start_ns,
                end_ns,
                initial_field=initial,
                initial_time_ns=initial_time_ns,
            )
        near, converted, memory = _near_carrier(model, pulses, initial, initial_time_ns)
        key = _flat_key(near, converted, (start_ns, end_ns, initial_time_ns), memory)
        products = self._results.get(key)
        if isinstance(products, np.ndarray):
            self.hits += 1
            return _field_average(products.copy())
        self.misses += 1
        result = cavity_field_average(
            model,
            pulses,
            start_ns,
            end_ns,
            initial_field=initial,
            initial_time_ns=initial_time_ns,
        )
        self._admit(key, result.field_products.copy())
        return result

    def _admit(self, key: bytes, owned: NDArray[np.complex128] | _FlatSpan) -> None:
        payload = self._payload_bytes + getsizeof(key) + getsizeof(owned)
        if isinstance(owned, _FlatSpan):
            payload += getsizeof(owned.products) + getsizeof(owned.final)
        if payload > self.max_bytes:
            return
        candidate = self._results | {key: owned}
        resident = payload + getsizeof(candidate)
        if resident <= self.max_bytes:
            self._results = candidate
            self._payload_bytes = payload
            self.resident_bytes = resident


def _same_flat_timeline(start: float, end: float, origin: float) -> bool:
    # Both flat solvers must build the same boundaries. Narrow NumPy scalars
    # can round differences in the integral before the field query uses float64.
    return (
        all(
            type(t) in (float, np.float64, int) and float(t) == t
            for t in (start, end, origin)
        )
        and origin == start
        and np.signbit(origin) == np.signbit(start)
    )


def _uncached_span(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    start: float,
    end: float,
    initial: NDArray[np.complex128],
    origin: float,
) -> CavitySpanResult:
    average = cavity_field_average(
        model, pulses, start, end, initial_field=initial, initial_time_ns=origin
    )
    fields = cavity_fields(
        model,
        pulses,
        np.array([start, end]),
        initial_field=initial,
        initial_time_ns=origin,
    )
    return CavitySpanResult(average, fields[-1].copy())


def cavity_field_average(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    start_ns: float,
    end_ns: float,
    *,
    initial_field: NDArray[np.complex128] | None = None,
    initial_time_ns: float = 0.0,
) -> CavityFieldAverage:
    """Average intracavity second moments over finite end_ns > start_ns.

    Endpoints are absolute emitted ns, before receiver delay. Pulse history from
    initial_time_ns, including ringdown, is retained. Pulse-local phase is the
    ReadoutPulse convention used by cavity_fields: amplitude*envelope(local)*
    exp(-2*pi*i*(carrier-reference)*local+i*phase). Products use the same-time
    alpha times conjugate-alpha convention and are invariant under a common
    rotating frame. No calibration, scattering mismatch or population-rate
    mixing is applied. initial_field is a finite complex (cavity,) field shared by
    all states at initial_time_ns in sqrt(photons), in model's reference. None
    means zero. initial_time_ns is finite nonnegative absolute emitted ns in the
    same origin as pulses/start/end, default 0. Only subsequent pulse history
    propagates; pulse-local envelopes and phases are never restarted. Omitting
    both equals explicit vacuum at t=0 even for a mid-pulse interval. Empty pulses
    propagate memory. Invalid fields/times raise ValueError. start_ns before
    initial_time_ns raises ValueError naming both times. Inputs are unchanged.

    Flat contents use ConstantLine propagators and singular-safe analytic
    quadratic integrals, including cross-carrier terms. Shaped contents use
    vacuum-field ODEs (rtol=1e-9, atol=1e-11) and quadrature split at pulse/corner
    boundaries and 1/kappa, converging at rtol=1e-7, atol=1e-13. Invalid intervals
    or envelope values raise ValueError; nonconvergence/nonfinite propagation
    raises RuntimeError. Result arrays own their storage and have no time axis.
    """
    initial = _average_initial(model, start_ns, end_ns, initial_field, initial_time_ns)
    c = model.cavity_count
    n = len(model.state_labels)
    products = np.zeros((n, c, n, c), dtype=np.complex128)
    if pulses or np.any(initial):
        near, pulses, initial = _near_carrier(model, pulses, initial, initial_time_ns)
        if all(pulse.envelope is None for pulse in pulses):
            # The integrator advances fields to accumulate moments; only span returns them.
            products = _flat_integral(
                near, pulses, start_ns, end_ns, initial, initial_time_ns
            ).products
        else:
            products = _shaped_average(
                near, pulses, start_ns, end_ns, initial, initial_time_ns
            )
    return _field_average(products)


def _field_average(products: NDArray[np.complex128]) -> CavityFieldAverage:
    n, c = products.shape[:2]
    photons = products.reshape(c * n, c * n).diagonal().real.reshape(n, c).copy()
    return CavityFieldAverage(photons, products)


def _average_initial(
    model: ReadoutModel,
    start: float,
    end: float,
    initial_field: NDArray[np.complex128] | None,
    origin: float,
) -> NDArray[np.complex128]:
    if not np.isfinite([start, end]).all() or end <= start:
        raise ValueError("cavity average interval must be finite and positive")
    initial = _initial_field(initial_field, model.cavity_count)
    _validate_origin(origin, start)
    return initial


def _near_carrier(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    initial: NDArray[np.complex128],
    origin: float,
) -> tuple[ReadoutModel, tuple[ReadoutPulse, ...], NDArray[np.complex128]]:
    # Pulse-local phases need +2*pi*delta_f*start so every field rotates together.
    near = replace(
        model,
        reference_frequency_ghz=(
            pulses[0].frequency_ghz if pulses else model.reference_frequency_ghz
        ),
    )
    delta_f = near.reference_frequency_ghz - model.reference_frequency_ghz
    converted = tuple(
        replace(pulse, phase_rad=pulse.phase_rad + 2 * np.pi * delta_f * pulse.start_ns)
        for pulse in pulses
    )
    return near, converted, initial * np.exp(2j * np.pi * delta_f * origin)


def _flat_key(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    times: tuple[float, float, float],
    initial: NDArray[np.complex128],
) -> bytes:
    # Keep the legacy average-only key over the carrier-converted inputs.
    receiver = model.receiver
    background = repr(
        (receiver.extra_ripples, receiver.roughness, receiver.band_edges)
    ).encode("ascii")
    return b"".join(
        (
            b"cavity-flat-average-v1\0",
            _flat_model_labels(model, len(pulses)),
            pack("!Q", len(background)),
            background,
            pack("!12d", *_model_scalars(model), *times),
            _flat_model_arrays(model, initial),
            *(_flat_pulse_key(pulse) for pulse in pulses),
        )
    )


def _flat_span_key(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    times: tuple[float, float, float],
    initial: NDArray[np.complex128],
) -> bytes | None:
    # Subclasses may change solver behavior without changing the recorded data.
    if type(model) is not ReadoutModel or any(
        type(p) is not ReadoutPulse for p in pulses
    ):
        return None
    scalars = _model_scalars(model)
    # Pack the common native floats together, retaining the typed encoding
    # for receiver settings that can carry other numeric scalar types.
    if all(type(value) is float for value in scalars):
        model_bits = b"F" + pack("!9d", *scalars)
    else:
        model_bits = _tagged_scalar_bits(scalars)
    timing = _tagged_scalar_bits(times)
    background = _tagged_scalar_bits(_span_background_scalars(model))
    if model_bits is None or timing is None or background is None:
        return None

    parts = [
        b"cavity-flat-span\0",
        _flat_model_labels(model, len(pulses)),
        _span_model_arrays(model, initial),
        model_bits,
        timing,
        background,
    ]
    for pulse in pulses:
        pulse_bits = _span_pulse_bits(pulse, times[1])
        if pulse_bits is None:
            return None
        parts.append(pulse_bits)
    return b"".join(parts)


def _span_model_arrays(model: ReadoutModel, initial: NDArray[np.complex128]) -> bytes:
    receiver = model.receiver
    if type(receiver) is not Receiver and (
        receiver.offset.shape != (2,)
        or receiver.noise_covariance.shape != (2, 2)
        or receiver.offset.dtype != np.dtype(np.float64)
        or receiver.noise_covariance.dtype != np.dtype(np.float64)
    ):
        return b"T" + _flat_model_arrays(model, initial)
    # Validated model and receiver arrays have fixed dtypes; state and cavity
    # counts determine every shape. Store those counts once, and retain every
    # element's bits, including signed zeros and otherwise unused model fields.
    parts = [array.tobytes() for array in _model_arrays(model, initial)]
    parts.insert(0, bytes((model.cavity_count,)))
    return b"".join(parts)


def _span_background_scalars(model: ReadoutModel) -> Iterator[object]:
    receiver = model.receiver
    yield len(receiver.extra_ripples)
    for wave in receiver.extra_ripples:
        yield from (wave.depth, wave.period_mhz, wave.phase_deg)
    roughness = receiver.roughness
    yield roughness is not None
    if roughness is not None:
        # The spectral arrays are derived from the seed.
        yield from (roughness.amplitude, roughness.correlation_mhz, roughness.seed)
    edges = receiver.band_edges
    yield edges is not None
    if edges is not None:
        for edge in (edges.low, edges.high):
            yield edge is not None
            if edge is not None:
                yield from (edge.corner_ghz, edge.rolloff_db_per_ghz)


def _span_pulse_bits(pulse: ReadoutPulse, end: float) -> bytes | None:
    # Future amplitudes cannot contribute. Keep their carriers and corners.
    amplitude = 0j if pulse.start_ns >= end else pulse.amplitude
    coordinates = (pulse.start_ns, pulse.end_ns, pulse.frequency_ghz, pulse.phase_rad)
    if type(amplitude) is complex and not pulse.breakpoints_ns:
        tags = tuple(_FLOAT64_TAGS.get(type(value), 0) for value in coordinates)
        if all(tags):
            return b"P" + pack(
                "!4B6d", *tags, *coordinates, amplitude.real, amplitude.imag
            )
    return _tagged_scalar_bits(
        (*coordinates, amplitude, len(pulse.breakpoints_ns), *pulse.breakpoints_ns)
    )


_FLOAT64_TAGS: dict[type, int] = {float: 1, np.float64: 2}


def _tagged_scalar_bits(values: Iterable[object]) -> bytes | None:
    parts = [b"T"]
    for value in values:
        encoded = _scalar_bits(value)
        if encoded is None:
            return None
        parts.append(encoded)
    return b"".join(parts)


def _scalar_bits(value: object) -> bytes | None:
    # Type tags distinguish scalars that compare equal but promote differently.
    if type(value) is float:
        return b"f" + pack("!d", value)
    if type(value) is complex:
        return b"c" + pack("!2d", value.real, value.imag)
    if type(value) is int:
        size = (value.bit_length() + 8) // 8
        return b"i" + pack("!Q", size) + value.to_bytes(size, "big", signed=True)
    if type(value) is bool:
        return b"b" + bytes((value,))
    if isinstance(value, (np.bool_, np.integer, np.floating, np.complexfloating)):
        dtype = value.dtype
        # Unrecognized subclasses and extended floats with padding bypass reuse.
        if (
            type(value) is dtype.type
            and dtype.kind in "biufc"
            and dtype.char not in {"g", "G"}
        ):
            return b"n" + pack("!B", dtype.num) + value.tobytes()
    return None


def _flat_model_labels(model: ReadoutModel, pulse_count: int) -> bytes:
    labels = tuple(
        text.encode("utf-8") for text in (model.identity, *model.state_labels)
    )
    header = pack(
        f"!{len(labels) + 2}Q", len(model.state_labels), pulse_count, *map(len, labels)
    )
    return b"".join((header, *labels))


def _model_scalars(model: ReadoutModel) -> tuple[float, ...]:
    receiver = model.receiver
    return (
        model.reference_frequency_ghz,
        receiver.gain,
        receiver.phase_rad,
        receiver.time_of_flight_ns,
        receiver.ripple_depth,
        receiver.ripple_period_ghz,
        receiver.ripple_phase_rad,
        receiver.slope_db_per_ghz,
        receiver.pivot_ghz,
    )


def _model_arrays(
    model: ReadoutModel, initial: NDArray[np.complex128]
) -> tuple[RealArray | NDArray[np.complex128], ...]:
    receiver = model.receiver
    return (
        model.frequencies_ghz,
        model.kappa_internal_per_ns,
        model.kappa_external_per_ns,
        model.rates_per_ns,
        model.mismatch_phase_rad,
        receiver.offset,
        receiver.noise_covariance,
        initial,
    )


def _flat_model_arrays(model: ReadoutModel, initial: NDArray[np.complex128]) -> bytes:
    parts: list[bytes] = []
    for array in _model_arrays(model, initial):
        dtype = array.dtype.str.encode("ascii")
        parts.extend(
            (
                pack("!QQ", len(dtype), array.ndim),
                dtype,
                pack(f"!{array.ndim}Q", *array.shape),
                array.tobytes(),
            )
        )
    return b"".join(parts)


def _flat_pulse_key(pulse: ReadoutPulse) -> bytes:
    return pack(
        "!6dQ",
        pulse.start_ns,
        pulse.end_ns,
        pulse.amplitude.real,
        pulse.amplitude.imag,
        pulse.frequency_ghz,
        pulse.phase_rad,
        len(pulse.breakpoints_ns),
    ) + pack(f"!{len(pulse.breakpoints_ns)}d", *pulse.breakpoints_ns)


def _cavity_times(times_ns: RealArray) -> RealArray:
    times = readonly_array(times_ns, "cavity times")
    if times.ndim != 1 or not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("cavity times must be nonempty and strictly increasing")
    return times


def _initial_field(
    value: NDArray[np.complex128] | None,
    cavities: int,
) -> NDArray[np.complex128]:
    if value is None:
        return np.zeros(cavities, dtype=np.complex128)
    field = np.array(value, dtype=np.complex128, copy=True)
    if field.shape != (cavities,) or not np.isfinite(field).all():
        raise ValueError(f"initial field must be a finite complex ({cavities},) vector")
    return field


def _validate_origin(origin: float, query: float) -> None:
    if not np.isfinite(origin) or origin < 0:
        raise ValueError("initial time must be finite and nonnegative")
    if query < origin:
        raise ValueError(f"query time {query} precedes initial time {origin}")


def _memory_fields(
    model: ReadoutModel,
    times: RealArray,
    initial: NDArray[np.complex128],
    origin: float,
) -> NDArray[np.complex128]:
    if not np.any(initial):
        return np.zeros(
            (len(times), len(model.state_labels), model.cavity_count),
            dtype=np.complex128,
        )
    a, _ = line_parameters(model)
    propagators = free_field_propagators(a, times - origin)
    return np.einsum("tsru,u->tsr", propagators, initial)


def free_field_propagators(
    a: NDArray[np.complex128], elapsed: RealArray | float
) -> NDArray[np.complex128]:
    """Return fixed-state free propagators for scalar or vector elapsed ns."""
    generator = -np.asarray(elapsed)[..., None, None, None] * a
    return np.asarray(expm(generator), dtype=np.complex128)


def fixed_state_line(a: NDArray[np.complex128], v: RealArray) -> ConstantLine:
    """Build the analytic constant-carrier workspace without state transitions."""
    return ConstantLine(np.zeros((len(a), len(a))), a, v, v.astype(np.complex128))


def _boundaries(
    pulses: tuple[ReadoutPulse, ...], start: float, end: float, kappa: float = 0.0
) -> RealArray:
    corners = {start, end} | {
        float(t)
        for pulse in pulses
        for t in (
            pulse.start_ns,
            pulse.end_ns,
            *pulse.breakpoints_ns,
            *(
                pulse.start_ns + pulse.envelope.knots_ns
                if isinstance(pulse.envelope, PiecewiseLinearEnvelope)
                else ()
            ),
        )
        if start < t < end
    }
    corners = sorted(corners)
    points = [start]
    for left, right in zip(corners[:-1], corners[1:], strict=True):
        count = max(1, int(np.ceil((right - left) * kappa)))
        points.extend(np.linspace(left, right, count + 1)[1:])
    return np.array(points)


def _flat_fields(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    times: RealArray,
    initial: NDArray[np.complex128],
    origin: float,
) -> NDArray[np.complex128]:
    # Work near the carrier to avoid exponentiating the absolute GHz rotation.
    near = replace(model, reference_frequency_ghz=pulses[0].frequency_ghz)
    delta = near.reference_frequency_ghz - model.reference_frequency_ghz
    pulses = tuple(
        replace(pulse, phase_rad=pulse.phase_rad + 2 * np.pi * delta * pulse.start_ns)
        for pulse in pulses
    )
    a, v = line_parameters(near)
    n = len(model.state_labels)
    line = fixed_state_line(a, v)
    boundaries = np.unique(
        np.concatenate((_boundaries(pulses, origin, float(times[-1])), times))
    )
    fields = np.tile(initial * np.exp(2j * np.pi * delta * origin), (n, 1))
    output = np.empty((len(times), n, model.cavity_count), dtype=np.complex128)
    cursor = 0
    if times[0] == origin:
        output[0] = fields
        cursor = 1
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        active = tuple(
            pulse for pulse in pulses if pulse.start_ns <= left < pulse.end_ns
        )
        incidents = np.array(
            [pulse.incident(left, near.reference_frequency_ghz) for pulse in active],
            dtype=np.complex128,
        )
        omegas = np.array(
            [
                2 * np.pi * (pulse.frequency_ghz - near.reference_frequency_ghz)
                for pulse in active
            ]
        )
        fields = line.coherent_step(fields, incidents, omegas, float(right - left))
        if cursor < len(times) and right == times[cursor]:
            output[cursor] = fields
            cursor += 1
    output *= _reference_rotation(delta, times)
    return output


def _reference_rotation(delta: float, times: RealArray) -> NDArray[np.complex128]:
    return np.exp(-2j * np.pi * delta * times)[:, None, None]


def _single_tone_integral(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    start: float,
    end: float,
    initial: NDArray[np.complex128],
) -> _FlatSpan | None:
    if model.cavity_count != 2:
        return None
    boundaries = _boundaries(pulses, start, end)
    segments: list[tuple[float, float, complex]] = []
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        active = tuple(p for p in pulses if p.start_ns <= left < p.end_ns)
        if len(active) > 1:
            return None
        if active:
            pulse = active[0]
            omega = 2 * np.pi * (pulse.frequency_ghz - model.reference_frequency_ghz)
            incident = pulse.incident(left, model.reference_frequency_ghz)
        else:
            omega, incident = 0.0, 0j
        segments.append((float(right - left), omega, incident))
    generator, coupling = line_parameters(model)
    solved = flat_mode_integral(-generator, coupling, initial, segments, end - start)
    return _FlatSpan(*solved) if solved is not None else None


def _flat_integral(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    start: float,
    end: float,
    initial: NDArray[np.complex128],
    origin: float,
) -> _FlatSpan:
    n = len(model.state_labels)
    a, v = line_parameters(model)
    line = fixed_state_line(a, v)
    boundaries = _boundaries(pulses, origin, end)
    boundaries = np.unique(np.append(boundaries, start))
    fields = np.tile(initial, (n, 1))
    c = model.cavity_count
    products = np.zeros((n, c, n, c), dtype=np.complex128)
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        active = tuple(
            pulse for pulse in pulses if pulse.start_ns <= left < pulse.end_ns
        )
        incidents = np.array(
            [pulse.incident(left, model.reference_frequency_ghz) for pulse in active],
            dtype=np.complex128,
        )
        omegas = np.array(
            [
                2 * np.pi * (pulse.frequency_ghz - model.reference_frequency_ghz)
                for pulse in active
            ]
        )
        fields, integral = line.coherent_integral(
            fields, incidents, omegas, float(right - left)
        )
        if left >= start:
            products += integral
    return _FlatSpan(products / (end - start), fields)


def _shaped_average(
    model: ReadoutModel,
    pulses: tuple[ReadoutPulse, ...],
    start: float,
    end: float,
    initial: NDArray[np.complex128],
    origin: float,
) -> NDArray[np.complex128]:
    # Prepare each dense baseline once, not once per quadrature refinement.
    paths = [
        PathFields(
            replace(model, reference_frequency_ghz=pulse.frequency_ghz),
            pulse,
            np.array([end]),
            1e-9,
            1e-11,
            start_ns=origin,
        )
        for pulse in pulses
    ]
    kappa = float(np.max(model.kappa_internal_per_ns + model.kappa_external_per_ns))
    boundaries = _boundaries(pulses, start, end, kappa)
    half = np.diff(boundaries) / 2
    mid = (boundaries[1:] + boundaries[:-1]) / 2
    previous = None
    for order in (16, 32, 64, 128, 256, 512, 1024):
        nodes, weights = _gauss_rule(order)
        times = (mid[:, None] + half[:, None] * nodes).ravel()
        scaled = (half[:, None] * weights).ravel() / (end - start)
        fields = _memory_fields(model, times, initial, origin)
        for pulse, path in zip(pulses, paths, strict=True):
            phase = np.exp(
                -2j
                * np.pi
                * (pulse.frequency_ghz - model.reference_frequency_ghz)
                * (times - pulse.start_ns)
            )
            fields += path.baseline(times) * phase[:, None, None]
        products = np.einsum("t,tsr,tuq->sruq", scaled, fields, fields.conj())
        if previous is not None and np.allclose(
            products, previous, rtol=1e-7, atol=1e-13
        ):
            return products
        previous = products
    raise RuntimeError("cavity segment average did not converge")


@lru_cache(maxsize=7)
def _gauss_rule(order: int) -> tuple[RealArray, RealArray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights
