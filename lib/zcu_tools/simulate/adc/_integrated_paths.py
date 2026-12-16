"""Exact discrete path sums; noiseless baselines are reusable, never shot LUTs."""

from collections.abc import Callable
from dataclasses import replace
from struct import pack
from typing import NamedTuple

import numpy as np
from numba import njit, types
from numpy.typing import NDArray

from zcu_tools.simulate.compilation import warmup_njit

from ._jump_paths import PATH_RATES_TYPE, JumpPaths, PathRates, PathStep, draw_waves
from ._mode_basis import cavity_mode_basis
from ._time import adc_to_device_time_ns
from ._trajectories import PathFields
from .model import ReadoutModel, RealArray
from .request import ReadoutPulse, SampleGrid, flat_incident

_DRIVEN_GRID_BYTES = 4 * 1024**2


class _Wave(NamedTuple):
    """Mutable workspace owned by one materialization, never a prepare cache.

    states: int64 (shot,) current model-state indices. left: float64 (shot,)
    current segment starts in emitted ns. memory: complex128 (shot,cavity) cavity
    amplitudes relative to that state's vacuum baseline at left. Kernels update
    these arrays in place; the tuple only groups the coherent path state.
    """

    states: NDArray[np.int64]
    left: RealArray
    memory: NDArray[np.complex128]


class _GridSums(NamedTuple):
    """Noiseless one-grid inputs, owned by the per-content path workspace.

    times: float64 (sample,) increasing emitted ns. oscillator: complex128
    (sample,) ADC demodulation including the reference-frame delay phase.
    prefix: complex128 (sample+1,state) cumulative weighted vacuum output.
    samples: complex128 (sample,state) weighted vacuum output at each actual
    sample, retained separately so overlapping trace windows agree bitwise.
    powers/sums: complex128 (state,bit,cavity,cavity) binary homogeneous step powers and
    discrete sums. uniform: True only for an exactly uniform stored grid.
    These arrays contain no sampled paths, noisy IQ or jump-time lookup tables.
    """

    times: RealArray
    oscillator: NDArray[np.complex128]
    prefix: NDArray[np.complex128]
    samples: NDArray[np.complex128]
    powers: NDArray[np.complex128]
    sums: NDArray[np.complex128]
    uniform: bool


class _ProjectedPrefix(NamedTuple):
    """Eligible states map to packed cumulative rows; -1 uses direct sums."""

    state_rows: NDArray[np.int64]
    rows: NDArray[np.complex128]


complex128 = types.complex128
float64 = types.float64
int64 = types.int64
_STEP_ARRAYS = (int64[::1], float64[::1], int64[::1])
_PATH_STEP = types.NamedTuple(_STEP_ARRAYS, PathStep)
_PATH_WAVE = types.NamedTuple((int64[::1], float64[::1], complex128[:, ::1]), _Wave)
_PATH_STATE = (_PATH_WAVE, _PATH_STEP)
_CAVITY_GENERATORS = complex128[:, :, ::1]
_SCATTERING = complex128[::1]
_GRID_SUMS = types.NamedTuple(
    (float64[::1], complex128[::1], complex128[:, ::1], complex128[:, ::1])
    + (complex128[:, :, :, ::1], complex128[:, :, :, ::1], types.boolean),
    _GridSums,
)
_GRID_OBSERVATION = (_CAVITY_GENERATORS, _SCATTERING, _GRID_SUMS, *_PATH_STATE)
_FLAT_PULSE = types.Tuple((float64, float64, complex128, float64))
_COUPLING = types.Tuple((complex128[:, ::1], types.boolean[::1]))
_FLAT_DRIVE = (_CAVITY_GENERATORS, complex128[::1], _FLAT_PULSE, _COUPLING)


@warmup_njit("(complex128[:, ::1], float64)", nogil=True)
def _exp2(matrix, duration):
    """Exact scalar or two-dimensional exponential, including defective modes."""
    if matrix.shape[0] == 1:
        return np.exp(matrix * duration)
    mean, reduced, root = _exp2_terms(matrix)
    cosine, sine = _exp2_weights(mean, root, duration)
    return cosine * np.eye(2, dtype=np.complex128) + sine * reduced


# The exp2 helpers only run inlined inside the warmed callers.
@njit(inline="always", cache=True)
def _exp2_terms(matrix):
    mean = (matrix[0, 0] + matrix[1, 1]) / 2
    reduced = matrix - mean * np.eye(2, dtype=np.complex128)
    root = np.sqrt(reduced[0, 0] ** 2 + reduced[0, 1] * reduced[1, 0])
    return mean, reduced, root


@njit(inline="always", cache=True)
def _exp2_weights(mean, root, duration):
    z = root * duration
    if abs(z) < 1e-5:
        scale = np.exp(mean * duration)
        cosine = scale * (1 + z * z / 2 + z**4 / 24)
        sine = scale * duration * (1 + z * z / 6 + z**4 / 120)
    else:
        plus = np.exp((mean + root) * duration)
        minus = np.exp((mean - root) * duration)
        cosine = (plus + minus) / 2
        sine = (plus - minus) / (2 * root)
    return cosine, sine


@njit(inline="always", cache=True)
def _exp2_into(terms, duration, identity, matrix):
    mean, reduced, root = terms
    cosine, sine = _exp2_weights(mean, root, duration)
    for i in range(2):
        for j in range(2):
            matrix[i, j] = cosine * identity[i, j] + sine * reduced[i, j]


@warmup_njit("(complex128[:, ::1], float64)", nogil=True)
def _integral2(matrix, duration):
    """Scaling/squaring phi1 without a spectral division or inverse guard."""
    size = np.max(np.abs(matrix)) * duration * 2
    scale = max(0, int(np.ceil(np.log2(size / 0.5)))) if size > 0.5 else 0
    step = duration / 2.0**scale
    z = matrix * step
    term = np.eye(matrix.shape[0], dtype=np.complex128)
    exponential = term.copy()
    integral = term.copy()
    for order in range(1, 25):
        term = term @ z / order
        exponential += term
        integral += term / (order + 1)
    integral *= step
    for _ in range(scale):
        integral += exponential @ integral
        exponential = exponential @ exponential
    return integral


@warmup_njit(
    "(*_FLAT_DRIVE, float64[::1], none)",
    "(*_FLAT_DRIVE, float64[::1], int64[:, ::1])",
    "(*_FLAT_DRIVE, float64[::1], Optional(int64[:, ::1]))",
    nogil=True,
)
def _flat_baselines(a, v, pulse, driven_solution, times, state_pairs):
    start, stop, incident, omega = pulse
    coupling, safe = driven_solution
    columns = len(a) if state_pairs is None else 2
    fields = np.zeros((len(times), columns, len(v)), dtype=np.complex128)
    for index, time in enumerate(times):
        if time <= start:
            continue
        driven = min(time, stop) - start
        for column in range(columns):
            state = column if state_pairs is None else state_pairs[index, column]
            if safe[state]:
                field = incident * (
                    np.exp(-1j * omega * driven) * coupling[state]
                    - _exp2(-a[state], driven) @ coupling[state]
                )
            else:
                shifted = -a[state] + 1j * omega * np.eye(len(v), dtype=np.complex128)
                field = (_integral2(shifted, driven) @ v) * incident
                field *= np.exp(-1j * omega * driven)
            if time > stop:
                field = _exp2(-a[state], time - stop) @ field
            fields[index, column] = field
    return fields


@warmup_njit(
    "(_CAVITY_GENERATORS, complex128, float64, complex128[:, ::1], float64[::1])",
    nogil=True,
)
def _driven_grid_baselines(a, incident, omega, coupling, ages):
    """Evaluate the original forced-field arithmetic at exact pulse ages."""
    fields = np.empty((len(ages), len(a), 2), dtype=np.complex128)
    carriers = np.exp(-1j * omega * ages)
    identity = np.eye(2, dtype=np.complex128)
    # Reuse scratch storage rather than allocating a matrix and vector per age.
    propagator = np.empty((2, 2), dtype=np.complex128)
    propagated = np.empty(2, dtype=np.complex128)
    for state in range(len(a)):
        terms = _exp2_terms(-a[state])
        for i, age in enumerate(ages):
            # Same exponential entries and BLAS matvec as _flat_baselines.
            _exp2_into(terms, age, identity, propagator)
            np.dot(propagator, coupling[state], propagated)
            for cavity in range(2):
                fields[i, state, cavity] = incident * (
                    carriers[i] * coupling[state, cavity] - propagated[cavity]
                )
    # Match accumulation starting from zero in VacuumFields.baseline.
    return fields + 0j


@warmup_njit(
    "(complex128[:, ::1], _SCATTERING, float64[::1], complex128[::1])",
    nogil=True,
)
def _build_projected_prefix(a, scattering, times, oscillator):
    rows = np.zeros((len(times) + 1, len(scattering)), dtype=np.complex128)
    for i, time in enumerate(times):
        propagator = _exp2(-a, time - times[0])
        rows[i + 1] = rows[i] + oscillator[i] * (scattering @ propagator)
    return rows


@warmup_njit(
    "(*_GRID_OBSERVATION, none)",
    "(*_GRID_OBSERVATION, "
    "types.NamedTuple((int64[::1], complex128[:, :, ::1]), _ProjectedPrefix))",
    nogil=True,
)
def _segment_sums(a, scattering, grid, wave, step, projected=None):
    shots, right, _ = step
    times, oscillator, prefix, _, powers, sums, uniform = grid
    states, left, memory = wave
    output = np.zeros(len(shots), dtype=np.complex128)
    for index, shot in enumerate(shots):
        state = states[shot]
        first = np.searchsorted(times, left[shot])
        last = np.searchsorted(times, right[index])
        output[index] = prefix[last, state] - prefix[first, state]
        if first == last or not np.any(memory[shot]):
            continue
        if uniform:
            vector = _exp2(-a[state], times[first] - left[shot]) @ memory[shot]
            count = last - first
            total = np.zeros(len(scattering), dtype=np.complex128)
            bit = 0
            while count:
                if count & 1:
                    total += sums[state, bit] @ vector
                    vector = powers[state, bit] @ vector
                bit += 1
                count >>= 1
            output[index] -= oscillator[first] * (scattering @ total)
        elif projected is not None and projected.state_rows[state] >= 0:
            rows = projected.rows[projected.state_rows[state]]
            # Factor E(t-left) as E(t-reference) E(reference-left).
            at_reference = _exp2(-a[state], times[0] - left[shot]) @ memory[shot]
            output[index] -= (rows[last] - rows[first]) @ at_reference
        else:
            for sample in range(first, last):
                field = _exp2(-a[state], times[sample] - left[shot]) @ memory[shot]
                output[index] -= oscillator[sample] * (scattering @ field)
    return output


@warmup_njit("(*_GRID_OBSERVATION, complex128[:, ::1])", nogil=True)
def _segment_traces(a, scattering, grid, wave, step, output):
    shots, right, _ = step
    times, oscillator, _, samples, _, _, _ = grid
    states, left, memory = wave
    for index, shot in enumerate(shots):
        state = states[shot]
        first = np.searchsorted(times, left[shot])
        last = np.searchsorted(times, right[index])
        # Lookback samples have zero physical field; they remain zero until
        # receiver offset and noise are added after all segments.
        for sample in range(first, last):
            output[shot, sample] = samples[sample, state]
            if np.any(memory[shot]):
                field = _exp2(-a[state], times[sample] - left[shot]) @ memory[shot]
                output[shot, sample] -= oscillator[sample] * (scattering @ field)


@warmup_njit(
    "(_CAVITY_GENERATORS, Tuple(_STEP_ARRAYS), complex128[:, :, ::1], _PATH_WAVE, boolean)",
    "(_CAVITY_GENERATORS, _PATH_STEP, complex128[:, :, ::1], _PATH_WAVE, boolean)",
    nogil=True,
)
def _jump_memory(a, step, baselines, wave, paired):
    """Update cavity memory in place for the jumps in ``step``.

    ``baselines`` has shape (jump, column, cavity). Row i contains vacuum
    fields at ``step``'s i-th jump time, aligned with its shot and destination.
    If ``paired=True``, columns 0 and 1 are (source, destination) for that jump.
    Otherwise, columns are indexed by model state.
    """
    shots, jumps, targets = step
    states, left, memory = wave
    for index, shot in enumerate(shots):
        state = states[shot]
        source, target = (0, 1) if paired else (state, targets[index])
        memory[shot] = (
            _exp2(-a[state], jumps[index] - left[shot]) @ memory[shot]
            + baselines[index, source]
            - baselines[index, target]
        )


type _ComplexArray = NDArray[np.complex128]
type DrivenCoupling = tuple[_ComplexArray, NDArray[np.bool_]]
type DrivenSolve = Callable[[_ComplexArray, _ComplexArray, float], DrivenCoupling]
# One waveform per live batch, with a bounded exact-age table. Arrays are
# replaced, never updated in place, so concurrent builders can share snapshots.
type DrivenGrid = dict[bytes, tuple[RealArray, _ComplexArray]]


def solve_driven_coupling(
    a: _ComplexArray, v: _ComplexArray, omega: float
) -> DrivenCoupling:
    """Use a guarded driven solve; singular/cancellation cases keep phi1."""
    coupling = np.zeros((len(a), len(v)), dtype=np.complex128)
    safe = np.zeros(len(a), dtype=np.bool_)
    shift = 1j * omega * np.eye(len(v))
    for state, generator in enumerate(a):
        shifted = generator - shift
        if np.linalg.cond(shifted) >= 1e4:
            continue
        value = np.linalg.solve(shifted, v)
        if (
            np.isfinite(value).all()
            and np.finfo(float).eps * np.linalg.norm(value, ord=np.inf) <= 1e-13
            and np.linalg.norm(shifted @ value - v, ord=np.inf) <= 1e-13
        ):
            coupling[state], safe[state] = value, True
    return coupling, safe


class VacuumFields:
    """Deterministic vacuum fields shared by both integrated path observers.

    Keep one content's calibrated carriers, cavity generator, and sample times
    in emitted ns. `start` is the earliest pulse start; `end` is the last
    sample time, clamped to `start`. A flat carrier uses a guarded driven solve
    (or phi1 if singular). A shaped carrier uses a tolerance-controlled dense
    vacuum solve. Neither stores shot data or interpolates flat jump times.
    """

    def __init__(
        self,
        model: ReadoutModel,
        pulses: tuple[ReadoutPulse, ...],
        grids: tuple[SampleGrid, ...],
        rtol: float,
        atol: float,
        *,
        driven_solve: DrivenSolve = solve_driven_coupling,
    ) -> None:
        # Linear propagation, including jump memory, commutes with a constant
        # factor per carrier. Weight noiseless baselines before superposition;
        # the conjugation below then gives B(f) in microwave IQ, not conj(B(f)).
        pulses = tuple(
            replace(
                p,
                amplitude=p.amplitude
                * np.conj(model.receiver.background(p.frequency_ghz)),
            )
            for p in pulses
        )
        self.model, self.pulses, self.grids = model, pulses, grids
        self.start = min(pulse.start_ns for pulse in pulses)
        self.v = np.asarray(
            np.sqrt(model.kappa_external_per_ns / 2), dtype=np.complex128
        )
        self.scattering = self.v * np.exp(-1j * model.mismatch_phase_rad)
        self.a = np.array(
            [
                np.diag(model.kappa_internal_per_ns / 2 + 2j * np.pi * detuning)
                + np.outer(self.v, self.v)
                for detuning in model.frequencies_ghz - model.reference_frequency_ghz
            ]
        )
        # A maximum damping row sum bounds backwards memory amplification.
        self.damping_bound = float(self.a[0].real.sum(axis=1).max())
        delay = model.receiver.time_of_flight_ns
        self.times = tuple(
            adc_to_device_time_ns(grid.times_ns, time_of_flight_ns=delay)
            for grid in grids
        )
        all_times = np.unique(np.concatenate(self.times))
        self.end = max(self.start, float(all_times[-1]))
        self.path_fields = tuple(
            PathFields(model, pulse, all_times, rtol, atol)
            if pulse.envelope is not None
            else None
            for pulse in pulses
        )
        self.couplings = tuple(
            driven_solve(
                self.a,
                self.v,
                2 * np.pi * (pulse.frequency_ghz - model.reference_frequency_ghz),
            )
            for pulse in pulses
        )

    def grid(self, read: int) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Return demodulation and vacuum scattering at the actual sample times."""
        return self._grid_scattering(read, self.baseline(self.times[read]))

    def _grid_scattering(
        self, read: int, baseline: NDArray[np.complex128], *, flat: bool = False
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        grid, times = self.grids[read], self.times[read]
        ref = self.model.reference_frequency_ghz
        if flat and type(pulse := self.pulses[0]) is ReadoutPulse:
            incident = flat_incident(pulse, times, ref)
        else:
            incident = np.array(
                [
                    sum(pulse.incident(float(t), ref) for pulse in self.pulses)
                    for t in times
                ]
            )
        outgoing = incident[:, None] - baseline @ self.scattering
        omega = 2 * np.pi * grid.detuning_ghz(ref)
        delay_phase = np.exp(2j * np.pi * ref * self.model.receiver.time_of_flight_ns)
        oscillator = (
            np.exp(1j * omega * grid.times_ns - 1j * grid.phase_rad) * delay_phase
        )
        return oscillator, outgoing * oscillator[:, None]

    def baseline(self, times, state_pairs: NDArray[np.int64] | None = None):
        """Sum carrier baselines in order, for all states or flat jump pairs.

        state_pairs selects the (source, destination) columns for each time.
        It is only supplied when every carrier is flat.
        """
        columns = len(self.a) if state_pairs is None else 2
        fields = np.zeros(
            (len(times), columns, self.model.cavity_count), dtype=np.complex128
        )
        for pulse, path_fields, driven_solution in zip(
            self.pulses, self.path_fields, self.couplings, strict=True
        ):
            if path_fields is not None:
                fields += path_fields.baseline(times)
            else:
                omega = (
                    2
                    * np.pi
                    * (pulse.frequency_ghz - self.model.reference_frequency_ghz)
                )
                fields += _flat_baselines(
                    self.a,
                    self.v,
                    (
                        pulse.start_ns,
                        pulse.end_ns,
                        pulse.amplitude * np.exp(1j * pulse.phase_rad),
                        omega,
                    ),
                    driven_solution,
                    times,
                    state_pairs,
                )
        return fields

    def iq(self, outgoing: NDArray[np.complex128], samples: int) -> RealArray:
        """Calibrate sums (or one trace sample per element) without receiver noise."""
        if not np.isfinite(outgoing).all():
            raise RuntimeError("readout paths produced nonfinite fields")
        receiver = self.model.receiver
        # Background is already included carrier-wise in the fields and memory.
        calibrated = np.conj(outgoing) * receiver.gain * np.exp(1j * receiver.phase_rad)
        iq = np.stack((calibrated.real, calibrated.imag), axis=-1)
        iq += samples * receiver.offset
        return iq


def vacuum_prefix(samples: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Prefix discrete vacuum sums in sample order, with a leading zero row."""
    return np.concatenate(
        (np.zeros((1, samples.shape[1]), complex), np.cumsum(samples, axis=0))
    )


class IntegratedPaths(VacuumFields):
    """General discrete sums/traces with exact CTMC cavity memory.

    Validated inputs are retained for one content. Uniform grids use exact
    binary geometric sums. Irregular grids use projected prefixes when a jump
    wave saves enough work to build them. No shot data survives evaluation.
    """

    def __init__(
        self,
        model: ReadoutModel,
        pulses: tuple[ReadoutPulse, ...],
        grids: tuple[SampleGrid, ...],
        rtol: float,
        atol: float,
    ) -> None:
        super().__init__(model, pulses, grids, rtol, atol)
        self._projected_rows: dict[tuple[int, int], NDArray[np.complex128]] = {}
        self.plans = [self._grid_sums(read) for read in range(len(grids))]

    def _grid_sums(self, read: int) -> _GridSums:
        times = self.times[read]
        oscillator, samples = self.grid(read)
        omega = (
            2
            * np.pi
            * self.grids[read].detuning_ghz(self.model.reference_frequency_ghz)
        )
        # No tolerance-based resampling: only exactly uniform stored grids
        # use the geometric route. All others keep their original times.
        uniform = len(times) == 1 or np.all(np.diff(times) == times[1] - times[0])
        bits = max(1, len(times).bit_length())
        c = self.model.cavity_count
        powers = np.empty((len(self.a), bits, c, c), complex)
        sums = np.empty_like(powers)
        dt = float(times[1] - times[0]) if len(times) > 1 else 0.0
        for state, a in enumerate(self.a):
            powers[state, 0] = _exp2(-a + 1j * omega * np.eye(c), dt)
            sums[state, 0] = np.eye(c)
            for bit in range(1, bits):
                previous = powers[state, bit - 1]
                sums[state, bit] = (
                    sums[state, bit - 1] + previous @ sums[state, bit - 1]
                )
                powers[state, bit] = previous @ previous
        return _GridSums(
            times,
            oscillator,
            vacuum_prefix(samples),
            samples,
            powers,
            sums,
            bool(uniform),
        )

    def _projected_prefix(self, read, wave, shots, right) -> _ProjectedPrefix | None:
        grid = self.plans[read]
        times = grid.times
        # Bound backwards amplification by exp(8) to avoid subtracting tiny
        # late propagators from a prefix dominated by early samples.
        if (
            grid.uniform
            or len(shots) < 3
            or self.damping_bound * (times[-1] - times[0]) > 8
        ):
            return None
        has_memory = np.any(wave.memory[shots] != 0, axis=1)
        first = np.searchsorted(times, wave.left[shots[has_memory]])
        last = np.searchsorted(times, right[has_memory])
        saved = np.bincount(
            wave.states[shots[has_memory]],
            weights=np.maximum(last - first - 1, 0),
            minlength=len(self.a),
        )
        # Require twice the build's exponential count to cover row math and
        # selection overhead. This wave pays on its own, even in a cold acquire.
        states = np.flatnonzero(saved >= 2 * len(times))
        if not len(states):
            return None
        state_rows = np.full(len(self.a), -1, dtype=np.int64)
        state_rows[states] = np.arange(len(states))
        rows = []
        for state in states:
            key = (read, int(state))
            row = self._projected_rows.get(key)
            if row is None:
                row = _build_projected_prefix(
                    self.a[state], self.scattering, grid.times, grid.oscillator
                )
                # Concurrent evaluations may build the same row independently.
                # Only publish completed arrays; neither evaluator mutates them.
                row = self._projected_rows.setdefault(key, row)
            rows.append(row)
        return _ProjectedPrefix(state_rows, np.stack(rows))

    def evaluate(
        self, paths: JumpPaths, *, traces: bool = False
    ) -> tuple[RealArray, ...]:
        """Observe a shared path without RNG draws, returning one array per read.

        paths covers this workspace's pulse origin and latest emitted sample.
        traces=False returns (shot,IQ) discrete sums per grid; True returns
        (shot,sample,IQ) traces. Calibration/offset occur once after coherent
        carrier superposition. The caller owns receiver noise and rounding.
        """
        states = paths.initial.copy()
        left = np.full(len(states), paths.start, dtype=np.float64)
        memory = np.zeros((len(states), self.model.cavity_count), complex)
        wave = _Wave(states, left, memory)
        output = [
            np.zeros(
                (len(states), len(grid.times_ns)) if traces else (len(states),), complex
            )
            for grid in self.grids
        ]
        pair_jumps = (
            not traces
            and len(self.a) > 2
            and all(pulse.envelope is None for pulse in self.pulses)
        )
        for index, step in enumerate(paths.steps):
            active, right, targets = step
            for read, grid in enumerate(self.plans):
                if traces:
                    _segment_traces(
                        self.a, self.scattering, grid, wave, step, output[read]
                    )
                    continue
                # All shots still have vacuum memory on the first wave.
                projected = (
                    self._projected_prefix(read, wave, active, right) if index else None
                )
                output[read][active] += _segment_sums(
                    self.a, self.scattering, grid, wave, step, projected
                )
            moving = targets >= 0
            shots, jumps, destinations = active[moving], right[moving], targets[moving]
            if len(shots):
                state_pairs = (
                    np.column_stack((states[shots], destinations))
                    if pair_jumps
                    else None
                )
                baselines = self.baseline(jumps, state_pairs)
                _jump_memory(
                    self.a, (shots, jumps, destinations), baselines, wave, pair_jumps
                )
                states[shots], left[shots] = destinations, jumps
        return tuple(
            self.iq(outgoing, 1 if traces else len(grid.times_ns))
            for grid, outgoing in zip(self.grids, output, strict=True)
        )


class _FlatGrid(NamedTuple):
    """Deterministic prefixes at the emitted sample times of one read.

    vacuum: complex128 (sample+1, state) demodulated vacuum sums; memory:
    complex128 (state, sample+1, mode) projected homogeneous sums referenced
    to the first sample.
    """

    times: RealArray
    vacuum: NDArray[np.complex128]
    memory: NDArray[np.complex128]


class _FlatModes(NamedTuple):
    """Each state's decay exponents, cavity-to-mode basis, and modal scattering."""

    decay: NDArray[np.complex128]
    inverse: NDArray[np.complex128]
    scattering: NDArray[np.complex128]


_FLAT_GRID = types.NamedTuple(
    (float64[::1], complex128[:, ::1], complex128[:, :, ::1]), _FlatGrid
)
_FLAT_MODES = types.NamedTuple(
    (complex128[:, ::1], complex128[:, :, ::1], complex128[:, ::1]), _FlatModes
)
_DRAW_INPUTS = (int64[::1], types.UniTuple(float64, 2), PATH_RATES_TYPE, types.npy_rng)


@warmup_njit("(_FLAT_MODES, float64[::1], complex128[::1])", nogil=True)
def _memory_prefix(modes, times, oscillator):
    states, count = modes.decay.shape
    rows = np.zeros((states, len(times) + 1, count), np.complex128)
    for state in range(states):
        for i, time in enumerate(times):
            for mode in range(count):
                decay = modes.decay[state, mode]
                rows[state, i + 1, mode] = rows[state, i, mode] + (
                    oscillator[i]
                    * modes.scattering[state, mode]
                    * np.exp(-decay * (time - times[0]))
                )
    return rows


@warmup_njit("(_FLAT_MODES, _FLAT_GRID, *_PATH_STATE, complex128[::1])", nogil=True)
def _jumped_sums(modes, grid, wave, step, output):
    """Accumulate a wave's vacuum and two-mode memory prefix differences."""
    for i, shot in enumerate(step.shots):
        state = wave.states[shot]
        left = wave.left[shot]
        first = np.searchsorted(grid.times, left)
        last = np.searchsorted(grid.times, step.right[i])
        if first != last:
            # E(t-left) = E(t-reference) E(reference-left), at actual times.
            at_reference = modes.inverse[state] @ wave.memory[shot]
            at_reference *= np.exp(-modes.decay[state] * (grid.times[0] - left))
            rows = grid.memory[state]
            output[shot] += (grid.vacuum[last, state] - grid.vacuum[first, state]) - (
                (rows[last] - rows[first]) @ at_reference
            )


@warmup_njit("(*_FLAT_DRIVE, *_PATH_STATE)", nogil=True)
def _advance_flat_memory(a, v, pulse, coupling, wave, step):
    paired = len(a) > 2
    pairs = None
    if paired:
        pairs = np.column_stack((wave.states[step.shots], step.targets))
    # Preserve the baseline accumulation from zero used by VacuumFields.
    baselines = _flat_baselines(a, v, pulse, coupling, step.right, pairs) + 0j
    _jump_memory(a, step, baselines, wave, paired)
    for i, shot in enumerate(step.shots):
        wave.states[shot] = step.targets[i]
        wave.left[shot] = step.right[i]


@warmup_njit(
    "(Tuple(_FLAT_DRIVE), Tuple((_FLAT_MODES, UniTuple(_FLAT_GRID, 1))), *_DRAW_INPUTS)",
    "(Tuple(_FLAT_DRIVE), Tuple((_FLAT_MODES, UniTuple(_FLAT_GRID, 2))), *_DRAW_INPUTS)",
    nogil=True,
)
def _draw_flat_integrals(drive, prefixes, initial, window, rates, rng):
    """Draw the original waves and integrate only the shots that jump."""
    a, v, pulse, coupling = drive
    modes, tables = prefixes
    start, end = window
    # Draw all waves and integrate jumped segments in one compiled call.
    steps = draw_waves(initial, start, end, rates, rng)
    jumped = steps[1].shots if len(steps) > 1 else initial[:0]
    output = np.empty((len(tables), len(jumped)), dtype=np.complex128)
    if not len(jumped):
        return steps, jumped, output
    first = steps[0]
    times, targets = first.right[jumped], first.targets[jumped]
    states = initial[jumped]
    wave = _Wave(
        states,
        np.full(len(jumped), start),
        np.zeros((len(jumped), len(v)), np.complex128),
    )
    for read, grid in enumerate(tables):
        origin = np.searchsorted(grid.times, start)
        for i, time in enumerate(times):
            right = np.searchsorted(grid.times, time)
            output[read, i] = (
                grid.vacuum[right, states[i]] - grid.vacuum[origin, states[i]]
            )
    _advance_flat_memory(
        a, v, pulse, coupling, wave, PathStep(np.arange(len(jumped)), times, targets)
    )
    for index in range(1, len(steps)):
        step = steps[index]
        local = PathStep(np.searchsorted(jumped, step.shots), step.right, step.targets)
        for read, grid in enumerate(tables):
            _jumped_sums(modes, grid, wave, local, output[read])
        moving = local.targets >= 0
        if np.any(moving):
            _advance_flat_memory(
                a,
                v,
                pulse,
                coupling,
                wave,
                PathStep(
                    local.shots[moving], local.right[moving], local.targets[moving]
                ),
            )
    return steps, jumped, output


@warmup_njit(
    "(float64[:, :, ::1], none, float64[::1])",
    "(float64[:, :, ::1], float64[:, :, ::1], float64[::1])",
    nogil=True,
)
def _needs_rounding(clean, noise, margins):
    eps = np.finfo(np.float64).eps
    for shot in range(clean.shape[0]):
        for read in range(clean.shape[1]):
            for iq in range(2):
                value = clean[shot, read, iq]
                scale = abs(value)
                if noise is not None:
                    sample = noise[shot, read, iq]
                    scale += abs(sample)
                    value += sample
                if not np.isfinite(value):
                    return True
                if 0.5 - abs(value - np.rint(value)) <= margins[read] + 4 * eps * scale:
                    return True
    return False


class FlatRawPaths(VacuumFields):
    """One eligible event/content's deterministic flat raw plan.

    No-jump IQ comes from the shared vacuum prefix. Only shots with a first
    jump allocate memory and visit segment boundaries. Keep the original
    cavity basis for memory transfers so the forced baselines and jump updates
    use exactly the same arithmetic as general raw evaluation.
    """

    def prepare_prefixes(self, driven_grid: DrivenGrid | None = None) -> bool:
        """Build read tables if the two-mode factorization is well conditioned."""
        first_sample = min(float(times[0]) for times in self.times)
        span = self.end - min(first_sample, self.start)
        # Near coalescence, keep the singular-safe general arithmetic rather
        # than factoring the homogeneous response in a badly conditioned basis.
        decomposition = cavity_mode_basis(self.a, max_condition=100)
        if decomposition is None:
            return False
        decay, basis, inverse, condition = decomposition
        coalescent = self.model.cavity_count == 2 and np.any(
            np.abs(decay[:, 0] - decay[:, 1])
            <= 64 * np.finfo(float).eps * np.max(np.abs(decay), axis=-1)
        )
        # A numerically negative decay would invalidate the forward-decay bound.
        if coalescent or np.any(decay.real < 0):
            return False
        # A contributing segment starts no later than its last sample. A jump
        # before the first sample only decays on the way to that reference;
        # even if the reference precedes the pulse, backtracking stays in the grid.
        decay_max = float(np.max(decay.real))
        growth_logs = [decay_max * float(t[-1] - t[0]) for t in self.times]
        # In the cavity basis, V exp(decay * dt) V^-1 can amplify by condition
        # times the modal growth. Keep the exp(8) cap in that basis as well.
        basis_growth = float(np.log(condition))
        if not all(
            np.isfinite(growth) and basis_growth + growth <= 8 for growth in growth_logs
        ):
            return False
        self.modes = _FlatModes(decay, inverse, self.scattering @ basis)
        # A memory term uses V and V^-1 once, with diagonal factors in between,
        # so the change of basis costs one condition factor in the margin.
        margins = [
            condition * self._roundoff(read, span, growth)
            for read, growth in enumerate(growth_logs)
        ]
        if not all(0 <= margin < 0.5 for margin in margins):
            return False
        tables, means = [], []
        for read in range(len(margins)):
            built = self._make_table(read, driven_grid)
            if built is None:
                return False
            table, mean = built
            tables.append(table)
            means.append(mean)
        self.tables = tuple(tables)
        # Calibrated vacuum sums stay in NumPy at the receiver's precision.
        self.means = tuple(means)
        self.margins = np.array(margins)
        (pulse,) = self.pulses
        self.drive = (
            pulse.start_ns,
            pulse.end_ns,
            pulse.amplitude * np.exp(1j * pulse.phase_rad),
            2 * np.pi * (pulse.frequency_ghz - self.model.reference_frequency_ghz),
        )
        return True

    def _roundoff(self, read: int, span: float, growth_log: float) -> float:
        """Conservative roundoff budget for changing the memory-sum factorization."""
        (pulse,) = self.pulses
        grid = self.grids[read]
        driven = max(0.0, min(self.end, pulse.end_ns) - self.start)
        # Contractivity gives ||field|| <= |drive| * driven * ||v||. Also,
        # completing the square in the port term gives E' <= -loss*E + |drive|²/2
        # for E = ||field||², in every state, with the field continuous at jumps.
        loss = float(np.min(self.model.kappa_internal_per_ns))
        energy_time = min(driven, 1 / loss) if loss > 0 else driven
        field = abs(pulse.amplitude) * min(
            driven * np.linalg.norm(self.v), np.sqrt(energy_time / 2)
        )
        # The vacuum and path fields each obey this bound; their difference
        # can have twice the amplitude. After the drive both are contractive.
        envelope = abs(pulse.amplitude) + 2 * field * np.linalg.norm(self.scattering)
        count = len(grid.times_ns)
        omega = 2 * np.pi * grid.detuning_ghz(self.model.reference_frequency_ghz)
        # Uniform sums advance from the first sample's oscillator, while the
        # prefix uses absolute phases. Bound rounding before subtraction:
        # omega*t and phase can be large even when their difference is small.
        phase_work = abs(omega) * np.max(np.abs(grid.times_ns)) + abs(grid.phase_rad)
        # At most one nonempty segment contributes per sample. Keep the full
        # propagation span for the exponential arguments, not just the window.
        work = count + span * np.max(np.abs(self.a)) + phase_work
        return float(
            32
            * np.finfo(float).eps
            * work
            * np.exp(growth_log)
            * count
            * envelope
            * abs(self.model.receiver.gain)
        )

    def _driven_grid_fields(
        self, times: RealArray, memo: DrivenGrid | None
    ) -> _ComplexArray:
        ((coupling, safe),) = self.couplings
        (pulse,) = self.pulses
        if (
            self.model.cavity_count != 2
            or type(pulse) is not ReadoutPulse
            or type(pulse.start_ns) not in (float, np.float64)
            or type(pulse.end_ns) not in (float, np.float64)
            or times.dtype != np.dtype(np.float64)
            or not pulse.start_ns < times[0] <= times[-1] <= pulse.end_ns
            or not np.all(safe)
        ):
            return self.baseline(times)
        ages = times - pulse.start_ns
        omega = 2 * np.pi * (pulse.frequency_ghz - self.model.reference_frequency_ghz)
        incident = pulse.amplitude * np.exp(1j * pulse.phase_rad)
        if type(omega) not in (float, np.float64) or type(incident) not in (
            complex,
            np.complex128,
        ):
            return self.baseline(times)
        if (
            memo is None
            or ages.nbytes + len(ages) * coupling.nbytes > _DRIVEN_GRID_BYTES
        ):
            return _driven_grid_baselines(self.a, incident, omega, coupling, ages)
        # All observers share one model. Only reuse at exactly the same positive
        # float64 age, with identical drive bits. Demodulation still uses the
        # original absolute times; no approximate translation or rounding gate.
        key = pack("!?3d", type(omega) is float, omega, incident.real, incident.imag)
        if (prior := memo.get(key)) is None:
            fields = _driven_grid_baselines(self.a, incident, omega, coupling, ages)
            memo.clear()
            memo[key] = ages, fields
            return fields
        known, fields = prior
        indexes = np.minimum(np.searchsorted(known, ages), len(known) - 1)
        found = known[indexes] == ages
        if np.all(found):
            return fields[indexes]
        missing = ages[~found]
        new_fields = _driven_grid_baselines(self.a, incident, omega, coupling, missing)
        result = fields[indexes]
        result[~found] = new_fields
        if not np.any(found):
            memo[key] = ages, new_fields
        elif (len(known) + len(missing)) * (
            ages.itemsize + coupling.nbytes
        ) <= _DRIVEN_GRID_BYTES:
            combined = np.concatenate((known, missing))
            order = np.argsort(combined)
            memo[key] = combined[order], np.concatenate((fields, new_fields))[order]
        return result

    def _make_table(
        self, read: int, driven_grid: DrivenGrid | None
    ) -> tuple[_FlatGrid, RealArray] | None:
        times = self.times[read]
        baseline = self._driven_grid_fields(times, driven_grid)
        oscillator, samples = self._grid_scattering(read, baseline, flat=True)
        vacuum = vacuum_prefix(samples)
        first = np.searchsorted(times, self.start)
        outgoing = vacuum[-1] - vacuum[first]
        if not np.isfinite(outgoing).all():
            # The general observer reports nonfinite fields only for drawn states.
            return None
        mean = self.iq(outgoing, len(times))
        memory = _memory_prefix(self.modes, times, oscillator)
        return _FlatGrid(times, vacuum, memory), mean

    def draw_flat(
        self,
        initial: NDArray[np.int64],
        end: float,
        rates: PathRates,
        rng: np.random.Generator,
    ) -> tuple[RealArray, JumpPaths, NDArray[np.int64]]:
        """Draw paths and return noiseless (shot, read, IQ) and jumped shot indices."""
        steps, jumped, outgoing = _draw_flat_integrals(
            (self.a, self.v, self.drive, self.couplings[0]),
            (self.modes, self.tables),
            initial,
            (float(self.start), end),
            rates,
            rng,
        )
        paths = JumpPaths(initial, self.start, tuple(steps))
        values = (
            self.means[0][initial, None]
            if len(self.means) == 1
            else np.stack([mean[initial] for mean in self.means], axis=1)
        )
        if len(jumped):
            for read, (grid, sums) in enumerate(
                zip(self.tables, outgoing, strict=True)
            ):
                values[jumped, read] = self.iq(sums, len(grid.times))
        return values, paths, jumped

    def needs_exact_rounding(self, clean: RealArray, noise: RealArray | None) -> bool:
        """Is a jumped IQ close enough to a half-integer to need general sums?"""
        # Include the last receiver offset/noise addition in the error margin.
        return bool(_needs_rounding(clean, noise, self.margins))
