"""Batch-local, deterministic line data for raw ADC path observers."""

from struct import pack
from threading import Lock
from typing import NamedTuple

import numpy as np
from numba import types
from numpy.typing import NDArray

from zcu_tools.simulate.compilation import warmup_njit

from ._mode_basis import cavity_mode_basis
from ._trajectories import line_parameters
from .model import ReadoutModel, RealArray

type _ComplexArray = NDArray[np.complex128]
type DrivenCoupling = tuple[_ComplexArray, NDArray[np.bool_]]

_PREFIX_BYTES = 16 * 1024**2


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


class RawLine:
    """Noiseless propagator inputs for one fixed model in a raw batch.

    a and v are the per-state cavity generators and the port coupling.
    scattering includes the per-cavity mismatch phase. real_gain is set only
    for an unrotated float64 receiver with no offset. A flat, single-ADC
    batch shares this line. Its exact-rounding fallback borrows that line;
    other general observers use their own.
    """

    def __init__(self, model: ReadoutModel) -> None:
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
        self._prefixes: dict[tuple[bytes, bytes], _ComplexArray] = {}
        self._prefix_bytes = 0
        self._modes: tuple[FlatModes, float] | None = None
        self._modes_ready = False

    def retire(self) -> None:
        """Drop cached values and disable reuse without interrupting in-flight work."""
        with self._lock:
            self._active = False
            self._driven.clear()
            self._prefixes.clear()
            self._prefix_bytes = 0
            self._modes = None
            self._modes_ready = False

    def coupling(self, omega: float) -> DrivenCoupling:
        """Return the guarded solve and safe-state mask for this rad/ns detuning."""
        if type(omega) not in (float, np.float64):
            return _solve_driven_coupling(self.a, self.v, omega)
        key = type(omega), pack("!d", omega)
        with self._lock:
            if (cached := self._driven.get(key)) is not None:
                return cached
        value = _solve_driven_coupling(self.a, self.v, omega)
        with self._lock:
            if self._active and len(self._driven) < 128:
                return self._driven.setdefault(key, value)
        return value

    @property
    def modes(self) -> tuple[FlatModes, float] | None:
        """Return this line's guarded basis and condition, or None for general sums."""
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

    def _compute_modes(self) -> tuple[FlatModes, float] | None:
        decomposition = cavity_mode_basis(self.a, max_condition=100)
        if decomposition is None:
            return None
        decay, basis, inverse, condition = decomposition
        coalescent = decay.shape[1] == 2 and np.any(
            np.abs(decay[:, 0] - decay[:, 1])
            <= 64 * np.finfo(float).eps * np.max(np.abs(decay), axis=-1)
        )
        # A negative decay would invalidate the forward-decay bound.
        if coalescent or np.any(decay.real < 0):
            return None
        return FlatModes(decay, inverse, self.scattering @ basis), condition

    def memory_prefix(
        self, modes: FlatModes, times: RealArray, oscillator: _ComplexArray
    ) -> _ComplexArray:
        """Integrate modal memory on one exact grid, referenced to its first sample.

        Only the elapsed times enter the exponents. The oscillator still uses
        absolute time. Compare both arrays bit for bit, not fitted grid spacing.
        Only the live line's own cached basis can share the read-only table.
        Stop admitting new rows at the byte cap.
        """
        if times.dtype != np.float64 or oscillator.dtype != np.complex128:
            return _memory_prefix(modes, times, oscillator)
        key = (times - times[0]).tobytes(), oscillator.tobytes()
        with self._lock:
            shared_basis = self._modes is not None and self._modes[0] is modes
            if shared_basis and (cached := self._prefixes.get(key)) is not None:
                return cached
        rows = _memory_prefix(modes, times, oscillator)
        if shared_basis:
            cost = sum(map(len, key)) + rows.nbytes
            with self._lock:
                if (
                    self._active
                    and self._prefix_bytes + cost <= _PREFIX_BYTES
                    and key not in self._prefixes
                ):
                    self._prefixes[key] = rows
                    self._prefix_bytes += cost
        return rows
