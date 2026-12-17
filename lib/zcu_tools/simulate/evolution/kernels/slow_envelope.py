"""Exact dissipative DC channels and phase-aware nonzero-carrier propagation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..kernel import ApplyContext, GuardResult, KernelContext, Prepared, SegmentTable
from ..secular import SecularModel
from ._dyson_model import commutator
from ._secular import (
    LabBathStep,
    cached_secular_bath,
    secular_bath_ode,
    split_lab_bath_step,
)

# This mesh scale uses the density calibration target, not a caller budget
# or a certificate for the full time-ordered dissipative propagator.
_MESH_ERROR_SCALE = 2e-3


def _midpoint_steps(
    duration: float, frequency: float, subdivisions: int, drive_rate: float
) -> int:
    carrier_steps = duration * abs(frequency) * subdivisions
    # Midpoint quadrature of the sinusoidal drive generator contributes at
    # most h³ ||G''|| / 24 per hold. Resolve this term as well as the carrier.
    curvature = drive_rate * (2 * np.pi * frequency) ** 2
    curvature_steps = duration * np.cbrt(curvature / (24 * _MESH_ERROR_SCALE))
    return max(1, int(np.ceil(max(carrier_steps, curvature_steps))))


def _phase_aware_unitaries(
    h0: NDArray[np.complex128],
    x: NDArray[np.complex128],
    y: NDArray[np.complex128],
    phases: NDArray[np.float64],
    omega: float,
    dt: float,
) -> NDArray[np.complex128]:
    """Build bathed steps in playback order using the midpoint-centered correction.

    The matrices are in GHz; phases are midpoint angles in radians.
    omega is signed radians/ns, and dt is the step duration in ns.
    """
    unitaries = np.empty((phases.size, *h0.shape), dtype=np.complex128)
    carrier_matrix = x - 1j * y
    # Bound the temporary matrix stacks independently of the channel's step count.
    block_steps = 32
    for first in range(0, phases.size, block_steps):
        stop = min(first + block_steps, phases.size)
        theta = phases[first:stop, None, None]
        midpoint = h0 + np.cos(theta) * x + np.sin(theta) * y
        eigenvalues, eigenvectors = np.linalg.eigh(2 * np.pi * midpoint)
        eigenvectors_h = eigenvectors.conj().swapaxes(-2, -1)
        carrier = np.pi * np.exp(1j * theta) * carrier_matrix
        carrier = eigenvectors_h @ carrier @ eigenvectors
        delta = eigenvalues[..., :, None] - eigenvalues[..., None, :]

        # np.sinc(q) is sin(pi*q)/(pi*q); these arguments encode sin(z)/z.
        a = (
            dt
            * carrier
            * (
                np.sinc((delta + omega) * dt / (2 * np.pi))
                - np.sinc(delta * dt / (2 * np.pi))
            )
        )
        correction = a + a.conj().swapaxes(-2, -1)
        correction_values, correction_vectors = np.linalg.eigh(correction)
        correction_unitary = (
            correction_vectors * np.exp(-1j * correction_values[..., None, :])
        ) @ correction_vectors.conj().swapaxes(-2, -1)

        half_phase = np.exp(-0.5j * eigenvalues * dt)
        unitaries[first:stop] = (
            eigenvectors
            @ (half_phase[..., :, None] * correction_unitary * half_phase[..., None, :])
            @ eigenvectors_h
        )
    return unitaries


@dataclass(frozen=True)
class _Channel:
    unitaries: NDArray[np.complex128]
    half_step: LabBathStep | None

    @property
    def nbytes(self) -> int:
        step = self.half_step
        if step is None:
            return self.unitaries.nbytes
        return self.unitaries.nbytes + sum(
            array.nbytes for array in (step.populations, step.decay, *step.blocks)
        )


@dataclass(frozen=True)
class _DCChannel:
    propagator: NDArray[np.complex128]

    @property
    def nbytes(self) -> int:
        return self.propagator.nbytes


@dataclass(frozen=True)
class _Prepared:
    channels: tuple[_Channel | _DCChannel, ...]

    @property
    def nbytes(self) -> int:
        return sum(channel.nbytes for channel in self.channels)


def _dc_channel(
    model: SecularModel, hamiltonian: NDArray[np.complex128], duration: float
) -> _DCChannel:
    # ADR-0078: the owner supplies the bath; embed its terms in this exact
    # channel's dense row-major Liouvillian, without splitting H from the bath.
    bath = secular_bath_ode(model, include_transfer=True)
    size = len(hamiltonian)
    generator = commutator(hamiltonian)
    entries = np.arange(size**2)
    generator[entries, entries] -= bath.coherence_decay.ravel()
    populations = np.arange(size) * (size + 1)
    # The Hamiltonian commutator has no population-to-population entries.
    generator[np.ix_(populations, populations)] = bath.population_generator
    generator[bath.transfer_target, bath.transfer_source] += bath.transfer_coefficient
    propagator = np.asarray(expm(duration * generator), dtype=np.complex128)
    propagator.setflags(write=False)
    return _DCChannel(propagator)


def _scalar_bath(
    state: NDArray[np.complex128], step: LabBathStep
) -> NDArray[np.complex128]:
    diagonal = step.populations @ np.diag(state)
    result = state * step.decay
    np.fill_diagonal(result, diagonal)
    return result


def _advance_midpoints(
    state: NDArray[np.complex128], channel: _Channel
) -> NDArray[np.complex128]:
    step = channel.half_step
    if step is None:
        for unitary in channel.unitaries:
            state = unitary @ state @ unitary.conj().T
    elif len(step.blocks.rows):
        state = np.ascontiguousarray(state)
        for unitary in channel.unitaries:
            state = split_lab_bath_step(state, unitary, step)
    else:
        for unitary in channel.unitaries:
            state = _scalar_bath(state, step)
            state = unitary @ state @ unitary.conj().T
            state = _scalar_bath(state, step)
    return state


def low_carrier(frequency_ghz: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return where signed carriers have magnitude strictly below 30 MHz.

    frequency_ghz is an array in cycles/ns; the returned boolean array has the
    same shape. Exact +/-0.03 GHz belongs to plateau propagation, not slow
    midpoint-held propagation. Dispatch and this kernel share this comparison.
    """
    from .floquet_period import MIN_FREQUENCY_GHZ

    return np.abs(frequency_ghz) < MIN_FREQUENCY_GHZ


class SlowEnvelopeKernel:
    """Single constant-tone full-Hamiltonian propagation, without RWA.

    For nonzero-carrier rows with a bath, the grid uses the source's configured
    carrier subdivisions per period (default 20), with the grouped bath owner's
    transfer-split estimate as a lower bound, without midpoint-curvature
    refinement. Each bathed unitary retains the within-step carrier phase in a
    centered interaction picture between the owner's secular bath half-steps.
    Bath-free nonzero-carrier rows use the midpoint unitary and its
    curvature-refined grid.
    Dissipative DC instead exponentiates the complete constant Lindblad generator
    on row-major densities, without bath splitting; bath-free DC uses one unitary.
    The DC density channel stores O(M**4) complex values for M levels.
    Time is ns, carrier is signed GHz and theta is the phase at row
    start. Prepare keys include phase, gain, duration, level, shift, port and
    segment policy; the engine namespaces them by kernel and source identity.
    Prepared arrays contain no density and are immutable. This calibrated
    approximation does not adapt to the requested budget or certify error for
    arbitrary models, pulse strengths or coherences. The guard admits constant
    tones strictly below 30 MHz, matching the dispatch domain boundary.
    """

    name = "slow_envelope"
    guard_builds = False

    def guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.bool_]:
        """Accept one constant tone with carrier magnitude strictly below 30 MHz."""
        del context

        if not table.tone_frequency_ghz.shape[1]:
            return np.zeros(len(rows), dtype=np.bool_)
        return (
            (table.tones[rows] == 1)
            & table.constant_envelopes(rows)
            & low_carrier(table.tone_frequency_ghz[rows, 0])
        )

    def assess_guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> GuardResult:
        return GuardResult(
            self.guard(table, rows, context),
            precondition="requires one constant tone with |carrier| < 0.03 GHz at fixed flux",
        )

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        """Encode every model/channel input, including the subdivision policy."""
        keys = np.empty(
            len(rows),
            dtype=[
                ("level", "<i8", (table.level.shape[1],)),
                ("shift", "S64"),
                ("port", "<i8"),
                ("frequency", "<f8"),
                ("amplitude", "<f8"),
                ("duration", "<f8"),
                ("theta", "<f8"),
                ("segments", "<i8"),
            ],
        )
        keys["level"] = table.level[rows]
        keys["shift"] = table.shift_content[rows]
        keys["port"] = table.tone_port[rows, 0]
        keys["frequency"] = table.tone_frequency_ghz[rows, 0]
        keys["amplitude"] = table.tone_amplitude[rows, 0]
        keys["duration"] = table.duration_ns[rows]
        keys["theta"] = table.tone_theta_rad[rows, 0]
        keys["segments"] = context.source.slow_envelope_segments_per_period
        return keys

    def cost(self, table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
        """Estimate relative work by carrier cycles, with a one-step minimum."""
        return np.maximum(
            1.0, table.duration_ns[rows] * np.abs(table.tone_frequency_ghz[rows, 0])
        )

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> Prepared:
        """Build an exact dissipative DC channel or nonzero-carrier split steps."""
        del table, rows
        channels: list[_Channel | _DCChannel] = []
        for key in keys:
            level = tuple(int(v) for v in key["level"])
            model = context.source.shifted_model(level, bytes(key["shift"]))
            duration, frequency = float(key["duration"]), float(key["frequency"])
            drive = model.drives[int(key["port"])]
            x = float(key["amplitude"]) * drive.in_phase_ghz
            y = float(key["amplitude"]) * drive.quadrature_ghz
            h0 = np.diag(model.energies_ghz).astype(np.complex128)
            phase = float(key["theta"])
            has_bath = np.any(model.rates_per_ns) or np.any(model.dephasing_per_ns)
            if frequency == 0 and has_bath:
                h = h0 + np.cos(phase) * x + np.sin(phase) * y
                channels.append(_dc_channel(model, h, duration))
                continue
            bath = cached_secular_bath(context.source, level) if has_bath else None
            omega = 2 * np.pi * frequency
            steps = 1
            if frequency != 0:
                # The commutator's induced norm is at most twice the
                # Hamiltonian norm, with 2π converting GHz to radians/ns.
                drive_rate = float(
                    4 * np.pi * (np.linalg.norm(x, 2) + np.linalg.norm(y, 2))
                )
                if bath is None:
                    steps = _midpoint_steps(
                        duration, frequency, int(key["segments"]), drive_rate
                    )
                else:
                    # The phase-aware unitary integrates the within-step drive
                    # difference, so its scalar-bath grid keeps only the
                    # configured carrier subdivisions. Grouped transfer below
                    # still imposes the bath owner's original split estimate.
                    carrier_steps = duration * abs(frequency) * int(key["segments"])
                    steps = max(1, int(np.ceil(carrier_steps)))
                if bath is not None and model.coherence_groups:
                    # ADR-0078: the free Bohr/transfer commutator survives as
                    # the carrier approaches DC. Keep the owner's T*h² term.
                    defect = bath.split_rates(model).transfer_defect(
                        drive_rate, abs(omega) * drive_rate
                    )
                    steps = max(
                        steps,
                        int(
                            np.ceil(
                                duration
                                * np.sqrt(duration * defect / _MESH_ERROR_SCALE)
                            )
                        ),
                    )
            dt = duration / steps
            if bath is None:
                unitaries = []
                for step in range(steps):
                    theta = phase + omega * dt * (step + 0.5)
                    h = h0 + np.cos(theta) * x + np.sin(theta) * y
                    unitaries.append(expm(-2j * np.pi * dt * h))
                u = np.asarray(unitaries, dtype=np.complex128)
            else:
                phases = phase + omega * dt * (np.arange(steps, dtype=np.float64) + 0.5)
                u = _phase_aware_unitaries(h0, x, y, phases, omega, dt)
            u.setflags(write=False)
            half_step = bath.lab_step(model, dt / 2) if bath is not None else None
            channels.append(_Channel(u, half_step))
        return _Prepared(tuple(channels))

    def guard_prepared(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> None:
        """Build no guard payload; ordinary preparation owns the channels."""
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
        """Keep model-only channels, without binding an input density."""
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
        """Apply the DC channel or split steps; return False without a certificate."""
        context.require_no_plan()
        del table
        if not isinstance(prepared, _Prepared):
            raise ValueError("slow_envelope requires its own prepared payload")
        for index, key in enumerate(key_index):
            channel = prepared.channels[int(key)]
            state = states[index]
            if isinstance(channel, _DCChannel):
                states[index] = (channel.propagator @ state.ravel()).reshape(
                    state.shape
                )
                continue
            states[index] = _advance_midpoints(state, channel)
        return np.zeros(len(rows), dtype=np.bool_)
