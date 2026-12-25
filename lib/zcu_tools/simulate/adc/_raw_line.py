"""Batch-local, deterministic line data for raw ADC path observers."""

from struct import pack
from threading import Lock
from typing import NamedTuple

import numpy as np
from numba import types
from numpy.typing import NDArray

from zcu_tools.simulate.compilation import warmup_njit

from .._reuse import NumericField, ReuseStore, numeric_key
from ..rebuild import current_trace, fingerprint
from ._mode_basis import cavity_mode_basis
from ._trajectories import line_parameters
from .model import ReadoutModel, RealArray

type _ComplexArray = NDArray[np.complex128]
type DrivenCoupling = tuple[_ComplexArray, NDArray[np.bool_]]

_TAIL_BYTES = 16 * 1024**2


class FlatModes(NamedTuple):
    """Each state's decay exponents, cavity-to-mode basis, and modal scattering."""

    decay: NDArray[np.complex128]
    inverse: NDArray[np.complex128]
    scattering: NDArray[np.complex128]


FLAT_MODES = types.NamedTuple(
    (types.complex128[:, ::1], types.complex128[:, :, ::1], types.complex128[:, ::1]),
    FlatModes,
)


@warmup_njit("(FLAT_MODES, float64[::1], complex128[::1])", nogil=True)
def _memory_tails(modes, gaps, oscillator):
    states, count = modes.decay.shape
    samples = len(oscillator)
    rows = np.zeros((states, samples + 1, count), np.complex128)
    for state in range(states):
        for mode in range(count):
            decay = modes.decay[state, mode]
            tail = 0j
            for i in range(samples - 1, -1, -1):
                if i + 1 < samples:
                    tail *= np.exp(-decay * gaps[i])
                tail += oscillator[i] * modes.scattering[state, mode]
                rows[state, i, mode] = tail
    return rows


def _solve_driven_coupling(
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


class _RetainedCoupling(NamedTuple):
    """Read-only driven solution and per-state eligibility for the fast path."""

    solution: _ComplexArray
    safe: NDArray[np.bool_]


class RawLine:
    """Noiseless propagator inputs for one fixed model in a raw batch.

    a and v are the per-state cavity generators and the port coupling.
    scattering includes the per-cavity mismatch phase. real_gain is set only
    for an unrotated float64 receiver with no offset. A flat, single-ADC
    batch shares this line; general observers use their own.
    """

    def __init__(
        self, model: ReadoutModel, coupling_store: ReuseStore | None = None
    ) -> None:
        self._model = model
        self._event_fields: tuple[NumericField, NumericField] | None = None
        self._coupling_store = coupling_store
        self.a, coupling = line_parameters(model)
        self.v = coupling.astype(np.complex128)
        self.scattering = self.v * np.exp(-1j * model.mismatch_phase_rad)
        receiver = model.receiver
        self.real_gain = (
            float(receiver.gain)
            if type(receiver.gain) in (float, np.float64)
            and type(receiver.phase_rad) in (float, np.float64)
            and receiver.phase_rad == 0
            and not receiver.offset.any()
            else None
        )
        self._lock = Lock()
        self._active = True
        self._driven: dict[tuple[type, bytes], DrivenCoupling] = {}
        self._tails: dict[tuple[bytes, bytes], _ComplexArray] = {}
        self._tail_bytes = 0
        self._modes: FlatModes | None = None
        self._modes_ready = False

    def retire(self) -> None:
        """Drop cached values and disable reuse without interrupting in-flight work."""
        with self._lock:
            self._active = False
            self._coupling_store = None
            self._event_fields = None
            self._driven.clear()
            self._tails.clear()
            self._tail_bytes = 0
            self._modes = None
            self._modes_ready = False

    def event_fields(self, model: ReadoutModel) -> tuple[NumericField, NumericField]:
        """Return the fixed model and modes fields of this batch's event keys.

        Pass the immutable model that supplied this line or get ValueError.
        Retired lines still encode by value but no longer retain the fields.
        """
        if model is not self._model:
            raise ValueError("event model does not belong to this line")
        modes = self.modes
        with self._lock:
            if self._event_fields is None:
                fields = NumericField(model), NumericField(modes)
                if self._active:
                    self._event_fields = fields
                return fields
            return self._event_fields

    def coupling(self, omega: float) -> DrivenCoupling:
        """Return the guarded solve and safe-state mask for this rad/ns detuning."""
        trace = current_trace.get()
        if type(omega) not in (float, np.float64):
            value = _solve_driven_coupling(self.a, self.v, omega)
            if trace is not None:
                trace.record("coupling", "build", stage="solve", reason="unsupported")
            return value

        key = type(omega), pack("!d", omega)
        with self._lock:
            if (cached := self._driven.get(key)) is not None:
                if trace is not None:
                    trace.record("coupling", "hit", stage="line")
                return cached
            store = self._coupling_store
            shared_key = None
            if store is not None and store.enabled:
                # Version includes the solve strategy and all safety thresholds.
                shared_key = numeric_key((1, self.a, self.v, omega))
                shared = store.get(_RetainedCoupling, shared_key)
                if shared is not None:
                    if trace is not None:
                        trace.record(
                            "coupling",
                            "hit",
                            stage="shared",
                            key=fingerprint(shared_key),
                        )
                    # Keep the batch's writable Numba signatures on both paths.
                    value = shared.solution.copy(), shared.safe.copy()
                    return self._remember(key, value)

        value = _solve_driven_coupling(self.a, self.v, omega)
        if trace is not None:
            trace.record(
                "coupling",
                "build",
                stage="solve",
                key=fingerprint(shared_key) if shared_key is not None else None,
            )
        with self._lock:
            if not self._active:
                return value
            if store is not None and shared_key is not None:
                product = _RetainedCoupling(value[0].copy(), value[1].copy())
                product.solution.flags.writeable = False
                product.safe.flags.writeable = False
                store.put(shared_key, product, trace)
            return self._remember(key, value)

    def _remember(
        self, key: tuple[type, bytes], value: DrivenCoupling
    ) -> DrivenCoupling:
        """Admit a live result under the line lock without replacing a racing solve."""
        if len(self._driven) < 128:
            return self._driven.setdefault(key, value)
        return value

    @property
    def modes(self) -> FlatModes | None:
        """Return this line's guarded mode basis, or None for general sums."""
        with self._lock:
            if self._modes_ready:
                return self._modes
        result = self._compute_modes()
        with self._lock:
            if self._active:
                if not self._modes_ready:
                    self._modes = result
                    self._modes_ready = True
                return self._modes
        return result

    def _compute_modes(self) -> FlatModes | None:
        decomposition = cavity_mode_basis(self.a, max_condition=100)
        if decomposition is None:
            return None
        decay, basis, inverse, _ = decomposition
        coalescent = decay.shape[1] == 2 and np.any(
            np.abs(decay[:, 0] - decay[:, 1])
            <= 64 * np.finfo(float).eps * np.max(np.abs(decay), axis=-1)
        )
        # A growing mode would amplify errors along the window.
        if coalescent or np.any(decay.real < 0):
            return None
        return FlatModes(decay, inverse, self.scattering @ basis)

    def memory_tails(
        self, modes: FlatModes, times: RealArray, oscillator: _ComplexArray
    ) -> _ComplexArray:
        """Sum unit modal memory from each sample to the end of one exact grid.

        Return (state, sample+1, mode) rows. Row i takes sample i as time zero,
        so every term decays, however long the grid is. The last row is zero.
        The oscillator still uses absolute time. Windows with the same bits in
        their sample gaps and oscillator share one read-only table. Only the live
        line's own cached basis can share. Stop admitting new rows at the byte cap.
        """
        gaps = np.diff(times)
        if times.dtype != np.float64 or oscillator.dtype != np.complex128:
            return _memory_tails(modes, gaps, oscillator)
        key = gaps.tobytes(), oscillator.tobytes()
        with self._lock:
            shared_basis = self._modes is modes
            if shared_basis and (cached := self._tails.get(key)) is not None:
                return cached
        rows = _memory_tails(modes, gaps, oscillator)
        if shared_basis:
            cost = sum(map(len, key)) + rows.nbytes
            with self._lock:
                if (
                    self._active
                    and self._tail_bytes + cost <= _TAIL_BYTES
                    and key not in self._tails
                ):
                    self._tails[key] = rows
                    self._tail_bytes += cost
        return rows
