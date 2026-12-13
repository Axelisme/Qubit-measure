"""Constant Stark tone plus weak probe, in an extended-zone Floquet frame.

The two tones may use different ports. The larger absolute gain is the Stark
slot (ties choose the first slot). Source instance and budget namespace the
evolve-local frames; keys encode flux level, shift content, Stark port, frequency and gain.
All probe parameters and both start phases remain excluded from frame keys.

P8 probe limits are r <= .1, population transfer <= .02 and r2 <= .05
(the two-photon check is enabled for |probe gain| >= .1). The linewidth is
sqrt(Gamma**2 + duration**-2), without dividing Gamma by 2*pi. Since guard
keeps the same probe limits for all inputs, transfer is bounded in trace norm
for *every* input.
An additional exponential-series remainder bounds orders >= 3 by budget.

Floquet validity requires assigned bare-mode overlap >= .5, modal condition
<= 1e8, maximum Re(lambda) <= 1e-10/ns, and unitary/periodic residual <= 1e-9.
The norm sum of *all* omitted harmonics (including k=+/-1) bounds k=0's
error by Duhamel's formula. Drive harmonics use spectral norms; bath harmonics
use sqrt(||B||_1 ||B||_inf), which dominates the spectral norm without an SVD.
Bounding all omitted harmonics is stricter than a sampled k=0 versus +/-1
comparison. Harmonic truncation and quadrature convergence must each fit a third
of budget. Probe limits or Dyson-remainder failures use a one-period propagator
of H_F+D0 plus the probe, binary powering, and direct remainder integration. Frames needing more than 4096 phase
samples (spectral span including drive / Stark frequency > 128) are rejected.
When the original Duhamel guard rejects, calibrated finite-Fourier admission
retains bath/probe modal edges with |i*nu-lambda_i+lambda_j| <= 0.1/ns, including
exact resonance, in a sparse interaction-picture ODE. Other |k|<=4 coefficients
use an averaging omission bound; every sampled |k|>4 coefficient enters the tail.
A resolvent bound covers each complete 2 MHz probe bin, not only its center.
This is not a per-segment error guarantee. Four assumptions remain uncertified:
sample-grid-external aliasing, full finite-Fourier generator contractivity,
global ODE error, and directed rounding of norms and eigensystems.
Rows refused by both paths can use their actual row input density. The guard
uses a known timeline initial density or leaves the check pending until apply.
Only modal Dyson playback is eligible for this admission: the state-dependent
k=0 omission plus convergence and frame charges must fit 2B/3, and the
existing second-order Dyson remainder must fit B/3. See the derivation in
``docs/discussions/2026-12-13-floquet-state-bound.md``.
No density is clipped or renormalized.
Apply leaves state-refused rows unevolved for the scheduler to reselect.
This module never calls another kernel.
"""

from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eig

from .._carrier_fold import FoldedDrive
from ..kernel import (
    ApplyContext,
    ApplyResult,
    GuardPreparation,
    GuardResult,
    KernelContext,
    Prepared,
    SegmentTable,
)
from ..secular import ModelSource, SecularModel
from ..workplan import FactKey
from . import _floquet_k0
from . import _floquet_sidebands as sb
from . import _floquet_state_bound as state_bound
from . import _floquet_state_model as state_model
from ._floquet_frame import FramePorts, fourier_averages, frame_samples
from ._floquet_plan import FloquetAdmission, FloquetPlan, StateCheck
from ._floquet_policy import (
    MAX_PHASE_SAMPLES,
    MAX_SAMPLING_RATIO,
    phase_sample_count,
    probe_bin_center,
)


@dataclass(frozen=True)
class _Entry:
    frequency: float
    ports: FramePorts
    energies: NDArray[np.float64]
    rotations: NDArray[np.complex128]
    harmonic: NDArray[np.float64]
    bath: NDArray[np.complex128]
    x: NDArray[np.complex128]
    y: NDArray[np.complex128]
    omitted: NDArray[np.float64]
    strengths: NDArray[np.float64]
    bath_omitted: float
    convergence: NDArray[np.float64]
    frame_error: float
    lam: NDArray[np.complex128]
    modes: NDArray[np.complex128]
    inverse: NDArray[np.complex128]
    couplings: NDArray[np.complex128]
    valid: bool
    sidebands: sb.Frame | None = None
    state_grid: state_model.StateGrid | None = None
    kick_committed: bool = False

    def modal_data(self) -> _floquet_k0.ModalData:
        return (
            self.lam,
            self.modes,
            self.inverse,
            self.rotations,
            self.harmonic,
            self.couplings,
        )

    @property
    def nbytes(self) -> int:
        sideband_bytes = 0 if self.sidebands is None else self.sidebands.nbytes
        grid_bytes = 0 if self.state_grid is None else self.state_grid.nbytes
        return (
            sideband_bytes
            + grid_bytes
            + sum(
                a.nbytes
                for a in (
                    self.energies,
                    self.rotations,
                    self.harmonic,
                    self.bath,
                    self.x,
                    self.y,
                    self.omitted,
                    self.strengths,
                    self.convergence,
                    self.lam,
                    self.modes,
                    self.inverse,
                    self.couplings,
                )
            )
        )


@dataclass(frozen=True)
class _Prepared:
    entries: tuple[_Entry | None, ...]
    keys: NDArray[np.void]

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + sum(
            entry.nbytes for entry in self.entries if entry is not None
        )


def _comm(h: NDArray[np.complex128]) -> NDArray[np.complex128]:
    eye = np.eye(len(h))
    return -2j * np.pi * (np.kron(h, eye) - np.kron(eye, h.T))


def _slots(table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.argmax(np.abs(table.tone_amplitude[rows, :2]), axis=1).astype(np.int64)


def _fourier_norm(values: NDArray[np.complex128]) -> float:
    # Spectral norms in Hilbert-Schmidt coordinates give an input-independent
    # bound, unlike checking a single stationary initial density.
    return float(sum(np.linalg.norm(a, 2) for a in values[1:]))


def _bath_fourier_norm(values: NDArray[np.complex128]) -> float:
    """Bound every omitted bath harmonic with sqrt(||B||_1 ||B||_inf).

    This dominates the spectral norm without a singular-value solve. Summing
    both signs directly needs no Hermitian pairing or roundoff residual.
    """
    magnitudes = np.abs(values[1:])
    columns = magnitudes.sum(axis=1).max(axis=1)
    rows = magnitudes.sum(axis=2).max(axis=1)
    return float(np.sqrt(columns * rows).sum())


def _sampling_extent(model: SecularModel, port: int, amplitude: float) -> np.float64:
    drive = model.drives[port]
    extent = float(np.ptp(model.energies_ghz)) + 2 * abs(amplitude) * (
        np.linalg.norm(drive.in_phase_ghz, 2) + np.linalg.norm(drive.quadrature_ghz, 2)
    )
    return np.float64(extent)


def _build(
    model: SecularModel,
    tone: tuple[int, float, float],
    parameters: NDArray[np.float64],
    checked: NDArray[np.bool_],
    budget: float,
) -> _Entry | None:
    port, frequency, amplitude = tone
    if frequency <= 0:
        raise ValueError("Floquet Stark frequency must be positive")
    count = int(phase_sample_count(_sampling_extent(model, port, amplitude), frequency))
    if count > MAX_PHASE_SAMPLES:
        raise RuntimeError("Floquet frame exceeds phase sampling limit")
    energies, rotations, residual, overlap = frame_samples(
        model, (port, frequency, amplitude), count
    )
    if not (residual <= 1e-9 and overlap >= 0.5):
        return None
    physical_count = next(
        (p for p, drive in enumerate(model.drives) if isinstance(drive, FoldedDrive)),
        len(model.drives),
    )
    probes = parameters[:, -1]
    virtual = set(probes[probes >= physical_count].astype(np.int64).tolist())
    if port >= physical_count:
        virtual.add(port)
    ports = FramePorts(physical_count, tuple(sorted(virtual)))
    check_guard = bool(np.any(checked))
    bath, x, y, convergence = fourier_averages(
        model, rotations, port, ports, check_guard=check_guard
    )
    l0 = _comm(np.diag(energies).astype(complex)) + bath[0]
    decomposition = eig(l0)
    lam = np.asarray(decomposition[0], dtype=np.complex128)
    modes = np.asarray(decomposition[1], dtype=np.complex128)
    condition = np.linalg.cond(modes)
    if not (condition <= 1e8 and np.max(lam.real) <= 1e-10):
        return None
    inverse = np.linalg.inv(modes).astype(np.complex128)
    couplings = np.array(
        [
            [inverse @ _comm((xx - sign * 1j * yy) / 2) @ modes for sign in (-1, 1)]
            for xx, yy in zip(x[0], y[0], strict=True)
        ]
    )
    coefficients = np.fft.fft(rotations, axis=0) / count
    harmonic = np.asarray(np.fft.fftfreq(count) * count, dtype=np.float64)
    omitted, strengths = np.empty(0), np.empty(0)
    bath_omitted = frame_error = np.inf
    if check_guard:
        omitted = np.array(
            [_fourier_norm(x[:, p]) + _fourier_norm(y[:, p]) for p in range(x.shape[1])]
        )
        strengths = np.array(
            [
                min(
                    np.linalg.norm(xx, 2) + np.linalg.norm(yy, 2),
                    np.linalg.norm((xx - 1j * yy) / 2, 2)
                    + np.linalg.norm((xx + 1j * yy) / 2, 2),
                )
                for xx, yy in zip(x[0], y[0], strict=True)
            ],
            dtype=np.float64,
        )
        edge = np.abs(harmonic) >= count / 4
        frame_error = float(4 * sum(np.linalg.norm(c, 2) for c in coefficients[edge]))
        bath_omitted = _bath_fourier_norm(bath)
    # Full harmonics are construction scratch, never resident or evolve facts.
    # Keep owned zero modes so returning the entry releases the large arrays.
    bath_zero, x_zero, y_zero = bath[0].copy(), x[0].copy(), y[0].copy()
    arrays = (
        energies,
        coefficients,
        harmonic,
        bath_zero,
        x_zero,
        y_zero,
        omitted,
        strengths,
        convergence,
        lam,
        modes,
        inverse,
        couplings,
    )
    for array in arrays:
        array.flags.writeable = False
    entry = _Entry(
        frequency,
        ports,
        energies,
        coefficients,
        harmonic,
        bath_zero,
        x_zero,
        y_zero,
        omitted,
        strengths,
        bath_omitted,
        convergence,
        frame_error,
        lam,
        modes,
        inverse,
        couplings,
        True,
    )
    if not check_guard:
        return entry
    active = ports.remap(parameters[checked])
    legacy, sidebands = _admission(entry, active, budget)
    if sidebands.any():
        # Use the original samples, without the former FFT/ifft roundtrip and
        # second full bath transform. Only compact candidates survive the build.
        entry = replace(
            entry, sidebands=sb.build(bath, x, y, frequency, (modes, inverse), _comm)
        )
    if _state_candidates(entry, active, legacy, budget).size:
        entry = replace(entry, state_grid=state_model.state_grid(rotations, bath, x, y))
    return entry


def _sideband_plan(entry: _Entry, parameters: NDArray[np.float64]) -> sb.Plan:
    if entry.sidebands is None:
        raise RuntimeError("Floquet sideband candidates were not prepared")
    return sb.plan(entry.sidebands, entry.lam, entry.modes, entry.inverse, parameters)


def _legacy_acceptance(
    entry: _Entry, parameters: NDArray[np.float64], budget: float
) -> NDArray[np.bool_]:
    return _floquet_k0.legacy_mask(
        (entry.energies, entry.bath, entry.x, entry.y),
        (
            entry.valid,
            entry.omitted,
            entry.bath_omitted,
            entry.convergence,
            entry.frame_error,
        ),
        parameters,
        budget,
    )


def _admission(
    entry: _Entry, parameters: NDArray[np.float64], budget: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return legacy accepts and rejected rows eligible for sideband certificates."""
    legacy = _legacy_acceptance(entry, parameters, budget)
    sideband = (
        (~legacy)
        & entry.valid
        & (
            entry.convergence[parameters[:, 6].astype(np.int64)] * parameters[:, 0]
            + entry.frame_error
            <= budget / 40
        )
        # This existing sideband refusal does not apply to legacy accepts.
        & ~(np.ptp(entry.lam.real) * parameters[:, 0] > 14)
    )
    return legacy, sideband


def _state_candidates(
    entry: _Entry,
    parameters: NDArray[np.float64],
    accepted: NDArray[np.bool_],
    budget: float,
) -> NDArray[np.int64]:
    durations, ports = parameters[:, 0], parameters[:, -1].astype(np.int64)
    convergence = entry.convergence[ports] * durations + entry.frame_error
    candidates = np.flatnonzero(
        ~accepted & (durations > 0) & (convergence <= 2 * budget / 3)
    )
    if not candidates.size:
        return candidates
    modal = _floquet_k0.dyson_mask(
        (entry.energies, entry.bath, entry.x, entry.y),
        entry.strengths,
        parameters[candidates],
        budget,
    )
    return candidates[modal]


def _entry_admission(
    entry: _Entry,
    parameters: NDArray[np.float64],
    rows: NDArray[np.int64],
    budget: float,
) -> tuple[NDArray[np.bool_], dict[int, FloquetAdmission]]:
    """Compute current-row decisions using already covered model-only data."""
    accepted, eligible = _admission(entry, parameters, budget)
    legacy = np.flatnonzero(accepted)
    modal = _floquet_k0.dyson_mask(
        (entry.energies, entry.bath, entry.x, entry.y),
        entry.strengths,
        parameters[legacy],
        budget,
    )
    admissions = {
        int(rows[member]): FloquetAdmission("modal" if use_modal else "periodic")
        for member, use_modal in zip(legacy, modal, strict=True)
    }
    for local in np.flatnonzero(eligible):
        if entry.sidebands is None:
            raise RuntimeError("Floquet sideband candidates were not prepared")
        port = int(parameters[local, -1])
        center = probe_bin_center(parameters[local, 3])
        if not any(
            p == port and c.center == center for p, c in entry.sidebands.certificates
        ):
            # Early certification stopped only after every current bin row failed.
            continue
        selected_plan = _sideband_plan(entry, parameters[local])
        accepted[local] = selected_plan.bound <= budget * 0.95
        if accepted[local]:
            for array in (
                selected_plan.rows,
                selected_plan.columns,
                selected_plan.values,
                selected_plan.exponents,
            ):
                array.setflags(write=False)
            admissions[int(rows[local])] = FloquetAdmission("sidebands", selected_plan)
    return accepted, admissions


def _build_state_model(
    entry: _Entry, key: np.void, source: ModelSource
) -> state_model.StateModel:
    grid = entry.state_grid
    if grid is None:
        raise RuntimeError("Floquet state-bound grid was not prepared")
    model = source.shifted_model(
        tuple(int(v) for v in key["level"]), bytes(key["shift"])
    )
    return state_model.build_state_model(
        entry.frequency,
        entry.energies,
        entry.modal_data(),
        _comm(np.diag(entry.energies).astype(complex)) + entry.bath,
        entry.bath,
        grid.collect(model, int(key["port"]), entry.ports),
    )


def _state_convergence(
    entry: _Entry,
    parameters: NDArray[np.float64],
    accepted: NDArray[np.bool_],
    budget: float,
) -> dict[int, float]:
    """Collect affordable convergence charges before splitting kick cost."""
    candidates = _state_candidates(entry, parameters, accepted, budget)
    if not len(candidates):
        return {}
    grid = entry.state_grid
    if grid is None:
        raise RuntimeError("Floquet state-bound grid was not prepared")
    charges = {}
    for index in candidates:
        duration, _, _, _, gain, _, port_value = parameters[index]
        port = int(port_value)
        nyquist = grid.bath_nyquist + abs(gain) * grid.probe_nyquist[port]
        convergence = float(
            duration * max(entry.convergence[port], nyquist) + entry.frame_error
        )
        if convergence <= 2 * budget / 3:
            charges[int(index)] = convergence
    return charges


def _certify_sidebands(
    entry: _Entry, parameters: NDArray[np.float64], budget: float
) -> _Entry:
    _, eligible = _admission(entry, parameters, budget)
    if not eligible.any():
        return entry
    if entry.sidebands is None:
        raise RuntimeError("Floquet sideband preparation failed")
    frame = sb.prepare(
        entry.sidebands,
        entry.lam,
        entry.modes,
        entry.inverse,
        parameters[eligible],
        budget=budget,
    )
    return replace(entry, sidebands=frame)


def _pin_commits_kick(
    entry: _Entry,
    parameters: NDArray[np.float64],
    pins: NDArray[np.int64],
    budget: float,
) -> bool:
    """Decide from the complete frame inventory, without running a pin's density check."""
    if entry.state_grid is None or not len(pins):
        return False
    active = entry.ports.remap(parameters)
    legacy = _legacy_acceptance(entry, active, budget)
    charges = _state_convergence(entry, active, legacy, budget)
    if not charges:
        return False
    indices = np.fromiter(charges, dtype=np.int64)
    selected = active[indices]
    certified = _certify_sidebands(entry, selected, budget)
    # This preview only needs sideband acceptance, not its playback plans.
    accepted, _ = _entry_admission(certified, selected, pins[indices], budget)
    return bool(np.any(~accepted))


def _state_admission(
    prepared: _Prepared,
    table: SegmentTable,
    rows: NDArray[np.int64],
    parameters: NDArray[np.float64],
    accepted: NDArray[np.bool_],
    context: KernelContext,
) -> dict[int, FloquetAdmission]:
    """Admit affordable modal rows now, or defer only the density-dependent check."""
    entry = prepared.entries[0]
    if entry is None:
        raise RuntimeError("Floquet state admission requires a valid frame")
    charges = _state_convergence(entry, parameters, accepted, context.budget)
    if not charges:
        return {}
    indices = np.fromiter(charges, dtype=np.int64)
    price = context.price_floquet_state
    if price is not None:
        offered = price(rows[indices], kick_committed=entry.kick_committed)
        indices = indices[np.isin(rows[indices], offered)]
        if not len(indices):
            return {}
    key = prepared.keys[0]
    identity = (context.source, context.budget, key.tobytes())
    model = context.work_plan.fact(
        FactKey(("floquet-state-model", *identity), state_model.StateModel),
        partial(_build_state_model, entry, key, context.source),
    )
    admissions = {}
    for index in indices:
        row = int(rows[index])
        check = StateCheck(model, charges[int(index)])
        density = context.timeline_input(table, row)
        if density is None:
            accepted[index] = True
            admissions[row] = FloquetAdmission("modal", state_check=check)
            continue
        duration, phase, _, _, _, _, port = parameters[index]
        path_key = FactKey(
            ("floquet-state-path", *identity, duration, phase, density.tobytes()),
            state_bound.InitialPath,
        )
        path = context.work_plan.fact(
            path_key, partial(state_bound.initial_path, model, duration, phase, density)
        )
        if check.accepts(
            parameters[index], path, entry.strengths[int(port)], context.budget
        ):
            accepted[index] = True
            admissions[row] = FloquetAdmission("modal")
    return admissions


def _parameters(table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
    stark = _slots(table, rows)
    probe = 1 - stark
    duration = table.duration_ns[rows]
    phase = table.tone_theta_rad[rows, stark]
    return np.column_stack(
        (
            duration,
            phase,
            phase + 2 * np.pi * table.tone_frequency_ghz[rows, stark] * duration,
            table.tone_frequency_ghz[rows, probe],
            table.tone_amplitude[rows, probe],
            table.tone_theta_rad[rows, probe],
            table.tone_port[rows, probe],
        )
    ).astype(np.float64)


def _advance(
    entry: _Entry,
    parameters: NDArray[np.float64],
    states: NDArray[np.complex128],
    budget: float,
    dyson: NDArray[np.bool_],
) -> None:
    """Play the guard's two k=0 batches, preserving their numerical path."""
    selected = states[dyson].copy()
    if len(selected):
        _floquet_k0.advance_modal(
            entry.modal_data(),
            parameters[dyson],
            selected,
        )
        states[dyson] = selected
    selected = states[~dyson].copy()
    if len(selected):
        _floquet_k0.advance_periodic(
            (
                _comm(np.diag(entry.energies).astype(complex)) + entry.bath,
                np.array([_comm(x) for x in entry.x]),
                np.array([_comm(y) for y in entry.y]),
                entry.rotations,
                entry.harmonic,
            ),
            parameters[~dyson],
            selected,
            budget,
        )
        states[~dyson] = selected


def _candidate_positions(
    table: SegmentTable, rows: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Locate structurally valid constant two-tone rows before frame admission."""
    if table.tone_port.shape[1] < 2:
        return np.empty(0, dtype=np.int64)
    constants = np.array([e.kind == "constant" for e in table.envelopes])
    envelopes = np.maximum(0, table.tone_envelope[rows, :2])
    constant = (
        constants[envelopes].all(axis=1)
        if len(constants)
        else np.zeros(len(rows), dtype=bool)
    )
    stark = _slots(table, rows)
    frequency = table.tone_frequency_ghz[rows, stark]
    return np.flatnonzero((table.tones[rows] == 2) & constant & (frequency > 0))


class FloquetKernel:
    """C5 Floquet preparation and density evolution for constant two-tone rows.

    Original Duhamel accepts retain modal Dyson/periodic apply. Rejected rows
    may use calibrated finite-Fourier admission: retain slow bath/probe modal
    edges within 0.1/ns, average the other |k|<=4 terms and charge all sampled
    higher harmonics to the tail. Aliasing outside the sample grid, full
    finite-Fourier contractivity, global ODE error and directed rounding of
    norms/eigensystems remain uncertified. Refused rows can use the finite-Fourier
    state bound for modal Dyson playback only. Apply checks pending rows on
    their actual input before evolving them;
    see ``docs/discussions/2026-12-13-floquet-state-bound.md``.

    Methods accept the SegmentTable/ModelSource contract in ns/GHz/rad.
    prepare raises RuntimeError on failed numerical construction; apply
    requires this kernel's prepared payload and advances states in place.
    """

    name = "floquet"
    guard_builds = True

    def guard(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> NDArray[np.bool_]:
        """Return provisional admission for constant two-tone rows."""
        return self.guard_prepared(table, rows, context).accepted

    def guard_prepared(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> GuardResult:
        """Return k=0, retained-sideband or state-bound admissions and reusable frames.

        Each key's immutable model-only payload can replace prepare for the
        same source and budget. plan retains each accepted global row's
        modal/periodic choice or sideband equation separately from cacheable
        frames. No preparation or decision is retained on this kernel.
        """
        source, budget = context.source, context.budget
        preparations: list[GuardPreparation] = []
        admissions: dict[int, FloquetAdmission] = {}
        accepted = np.zeros(len(rows), dtype=bool)
        executable = np.zeros(len(rows), dtype=bool)
        reason = "requires two constant tones, a positive Stark carrier, a frame within sampling limits and a valid modal basis"
        positions = _candidate_positions(table, rows)
        if not len(positions):
            return GuardResult(accepted, precondition=reason)
        selected = rows[positions]
        keys, representatives, inverse = np.unique(
            self.prepare_keys(table, selected, context),
            return_index=True,
            return_inverse=True,
        )
        params = _parameters(table, selected)
        for key_index, representative in enumerate(representatives):
            level = tuple(int(v) for v in keys[key_index]["level"])
            model = source.shifted_model(level, bytes(keys[key_index]["shift"]))
            key = keys[key_index]
            ratio = _sampling_extent(
                model, int(key["port"]), float(key["gain"])
            ) / float(key["frequency"])
            if ratio > MAX_SAMPLING_RATIO:
                continue
            prepared = self.prepare(
                keys[key_index : key_index + 1],
                table,
                selected[representative : representative + 1],
                context,
            )
            members = np.flatnonzero(inverse == key_index)
            entry = prepared.entries[0]
            if entry is None:
                continue
            executable[positions[members]] = True
            if not context.check_guard:
                preparations.append(
                    GuardPreparation(keys[key_index : key_index + 1], prepared)
                )
                admissions.update(
                    (int(row), FloquetAdmission("periodic"))
                    for row in selected[members]
                )
                continue
            active_parameters = entry.ports.remap(params[members])
            entry = _certify_sidebands(entry, active_parameters, budget)
            prepared = _Prepared((entry,), prepared.keys)
            preparations.append(
                GuardPreparation(keys[key_index : key_index + 1], prepared)
            )
            passed, plans = _entry_admission(
                entry, active_parameters, selected[members], budget
            )
            plans.update(
                _state_admission(
                    prepared,
                    table,
                    selected[members],
                    active_parameters,
                    passed,
                    context,
                )
            )
            accepted[positions[members]] = passed
            admissions.update(plans)
            admissions.update(
                (int(row), FloquetAdmission("periodic"))
                for row in selected[members[~passed]]
            )
        pending = {
            row for row, plan in admissions.items() if plan.state_check is not None
        }
        return GuardResult(
            accepted if context.check_guard else executable,
            tuple(preparations),
            FloquetPlan(admissions),
            accuracy_failed=executable & ~accepted if context.check_guard else None,
            precondition=reason,
            needs_state=np.isin(rows, tuple(pending)) if pending else None,
        )

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        """Encode level, Stark port/frequency/gain; probe and phases are excluded."""
        del context
        keys = np.empty(
            len(rows),
            dtype=[
                ("level", "i8", (table.level.shape[1],)),
                ("shift", "S64"),
                ("port", "i8"),
                ("frequency", "f8"),
                ("gain", "f8"),
            ],
        )
        keys["level"] = table.level[rows]
        keys["shift"] = table.shift_content[rows]
        stark = _slots(table, rows)
        keys["port"] = table.tone_port[rows, stark]
        keys["frequency"] = table.tone_frequency_ghz[rows, stark]
        keys["gain"] = table.tone_amplitude[rows, stark]
        return keys

    def cost(self, table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
        """Finite relative estimates; modal work is independent of carrier cycles."""
        return np.ones(len(table.duration_ns[rows]))

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> _Prepared:
        """Resolve one evolve-local frame per key, independent of density.

        The complete table's same-key candidates decide whether construction
        needs sidebands. Full Fourier averages are consumed inside that build;
        only the compact immutable entry survives in the returned preparation.
        WorkPlan owns the exact-source/budget/key frame until evolve exit,
        including invalid frames and frames whose rows are all refused. Prefix
        and deferred classifications borrow the same fact. Probe-bin
        certificates remain row-local guard products, not shared decisions.
        """
        source, budget = context.source, context.budget
        if budget <= 0 or not np.array_equal(
            keys, self.prepare_keys(table, rows, context)
        ):
            raise ValueError(
                "Floquet requires positive budget and aligned representative rows"
            )
        inventory = context.work_plan.complete_table
        if inventory is None:
            inventory = table
        entries = []
        for index, key in enumerate(keys):
            fact = FactKey(("floquet-frame", source, budget, key.tobytes()), _Prepared)
            prepared = context.work_plan.fact(
                fact,
                partial(
                    self._prepare_frame, keys[index : index + 1], inventory, context
                ),
            )
            entries.append(prepared.entries[0])
        owned_keys = keys.copy()
        owned_keys.setflags(write=False)
        return _Prepared(tuple(entries), owned_keys)

    def _prepare_frame(
        self, keys: NDArray[np.void], table: SegmentTable, context: KernelContext
    ) -> _Prepared:
        """Build one compact frame using the complete evolve's sideband demand."""
        key = keys[0]
        model = context.source.shifted_model(
            tuple(int(v) for v in key["level"]), bytes(key["shift"])
        )
        candidates = np.arange(len(table.timeline), dtype=np.int64)
        candidates = candidates[_candidate_positions(table, candidates)]
        candidate_keys = self.prepare_keys(table, candidates, context)
        matching = candidates[candidate_keys == key]
        parameters = _parameters(table, matching)
        checked = np.fromiter(
            (int(row) not in context.work_plan.unchecked_rows for row in matching),
            dtype=bool,
            count=len(matching),
        )
        if not context.check_guard and context.work_plan.complete_table is None:
            checked[:] = False
        try:
            context.work_plan.routing.built(self.name, 1)
            entry = _build(
                model,
                (int(key["port"]), float(key["frequency"]), float(key["gain"])),
                parameters,
                checked,
                context.budget,
            )
            # This can run lazily: the full inventory and checked pins are
            # fixed before execution, regardless of which worker needs the frame.
            if entry is not None and context.checked_floquet_pins:
                pinned = np.isin(matching, tuple(context.checked_floquet_pins))
                if _pin_commits_kick(
                    entry, parameters[pinned], matching[pinned], context.budget
                ):
                    entry = replace(entry, kick_committed=True)
        except np.linalg.LinAlgError as error:
            raise RuntimeError("Floquet modal construction failed") from error
        owned_keys = keys.copy()
        owned_keys.setflags(write=False)
        return _Prepared((entry,), owned_keys)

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
    ) -> NDArray[np.bool_] | ApplyResult:
        """Advance arbitrary densities, retaining start and end micromotion.

        context.plan must be this family's merged guard_prepared plan for the same
        table/source/budget. Only pending checks read the actual input density.
        Missing plan or wrong payload raises ValueError; another plan type raises
        TypeError. Missing row admission or nonfinite density raises RuntimeError
        with its segment.

        Refused rows are unchanged. Return their mask in ApplyResult if any,
        otherwise return an all-False exceedance mask. No post-apply check.
        """
        budget, plan = context.budget, context.plan
        if not isinstance(prepared, _Prepared):
            raise ValueError("Floquet requires its own prepared payload")
        if plan is None:
            raise ValueError("Floquet requires a row plan")
        if not isinstance(plan, FloquetPlan):
            raise TypeError("Floquet requires its own row plan")
        parameters = _parameters(table, rows)
        rejected = None
        for key in np.unique(key_index):
            positions = np.flatnonzero(key_index == key)
            entry = prepared.entries[int(key)]
            if entry is None:
                raise RuntimeError(
                    f"Floquet invalid frame at segments {rows[positions]}"
                )
            decisions = plan.for_rows(rows[positions])
            active_parameters = entry.ports.remap(parameters[positions])
            chunk = states[positions]
            if any(decision.state_check is not None for decision in decisions):
                keep = _check_playback(
                    entry, active_parameters, decisions, chunk, context
                )
                if not keep.all():
                    if rejected is None:
                        rejected = np.zeros(len(rows), dtype=bool)
                    rejected[positions[~keep]] = True
                    positions, active_parameters, chunk = (
                        positions[keep],
                        active_parameters[keep],
                        chunk[keep],
                    )
                    decisions = [
                        d for d, passed in zip(decisions, keep, strict=True) if passed
                    ]
            if len(positions):
                _play_admissions(entry, active_parameters, decisions, chunk, budget)
                if not np.isfinite(chunk).all():
                    raise RuntimeError(
                        f"Floquet nonfinite density at segments {rows[positions]}"
                    )
                states[positions] = chunk
        exceeded = np.zeros(len(rows), dtype=bool)
        return exceeded if rejected is None else ApplyResult(exceeded, rejected)


def _check_playback(
    entry: _Entry,
    parameters: NDArray[np.float64],
    decisions: list[FloquetAdmission],
    states: NDArray[np.complex128],
    context: ApplyContext,
) -> NDArray[np.bool_]:
    """Resolve pending checks, or use periodic playback for a forced refusal."""
    # ADR-0078: the guard uses the actual segment input before playback.
    keep = np.ones(len(decisions), dtype=bool)
    for i, decision in enumerate(decisions):
        check = decision.state_check
        if check is None:
            continue
        if context.play_after_refusal:
            decisions[i] = FloquetAdmission("periodic")
            continue
        duration, phase, _, _, _, _, port = parameters[i]
        path = state_bound.initial_path(check.model, duration, phase, states[i])
        keep[i] = check.accepts(
            parameters[i], path, entry.strengths[int(port)], context.budget
        )
    return keep


def _play_admissions(
    entry: _Entry,
    parameters: NDArray[np.float64],
    decisions: list[FloquetAdmission],
    states: NDArray[np.complex128],
    budget: float,
) -> None:
    """Apply the admitted equations without changing legacy playback batching."""
    old = np.array([d.variant != "sidebands" for d in decisions], dtype=bool)
    modal = np.array([d.variant == "modal" for d in decisions], dtype=bool)
    if old.all():
        _advance(entry, parameters, states, budget, modal)
        return
    legacy = states[old]
    _advance(entry, parameters[old], legacy, budget, modal[old])
    states[old] = legacy
    for local in np.flatnonzero(~old):
        p = parameters[local]
        selected = decisions[local].plan
        if selected is None:
            raise RuntimeError("Floquet sideband admission requires a plan")
        start = _floquet_k0.rotation(entry.rotations, entry.harmonic, p[1])
        end = _floquet_k0.rotation(entry.rotations, entry.harmonic, p[2])
        states[local] = sb.advance(
            selected,
            (entry.lam, entry.modes, entry.inverse),
            start,
            end,
            p[0],
            states[local],
        )
