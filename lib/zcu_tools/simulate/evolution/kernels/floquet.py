"""Constant Stark tone plus weak probe, in an extended-zone Floquet frame.

The two tones may use different ports. The larger absolute gain is the Stark
slot (ties choose the first slot). Source instance and budget namespace the
evolve-local frames; keys encode flux level, shift content, Stark port, frequency and gain.
All probe parameters and both start phases remain excluded from frame keys.

P8 probe limits are r <= .1, population transfer <= .02 and r2 <= .05
(the two-photon check is enabled for |probe gain| >= .1). The linewidth is
sqrt(Gamma**2 + duration**-2), without dividing Gamma by 2*pi. Since guard
cannot read density, transfer is bounded in trace norm for *every* input.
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
No density is clipped or renormalized.
Only Floquet-invalid rows return to the engine; this module never calls
another kernel.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.fft import fft
from scipy.integrate import solve_ivp
from scipy.linalg import eig, schur
from scipy.optimize import linear_sum_assignment

from .._carrier_fold import FoldedDrive
from ..kernel import (
    ApplyContext,
    GuardPreparation,
    GuardResult,
    KernelContext,
    Prepared,
    RowPlan,
    SegmentTable,
)
from ..secular import SecularModel
from ..workplan import FactKey
from . import _floquet_k0
from . import _floquet_sidebands as sb
from ._floquet_policy import (
    MAX_PHASE_SAMPLES,
    MAX_SAMPLING_RATIO,
    phase_sample_count,
    probe_bin_center,
)
from ._secular import coherence_decay


@dataclass(frozen=True)
class _FramePorts:
    """Physical port prefix plus only the virtual ports used by this frame."""

    physical_count: int
    virtual: tuple[int, ...]

    def index(self, port: int) -> int:
        return (
            port
            if port < self.physical_count
            else self.physical_count + self.virtual.index(port)
        )

    def remap(self, parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        virtual = parameters[:, -1] >= self.physical_count
        if not virtual.any():
            return parameters
        ports = parameters[virtual, -1].astype(np.int64)
        frame_ports = np.asarray(self.virtual, dtype=np.int64)
        indices = np.searchsorted(frame_ports, ports)
        if np.any(indices == len(frame_ports)) or np.any(frame_ports[indices] != ports):
            raise ValueError(
                "Floquet probe port was not in the complete frame inventory"
            )
        result = parameters.copy()
        result[virtual, -1] = self.physical_count + indices
        return result


@dataclass(frozen=True)
class _Entry:
    frequency: float
    ports: _FramePorts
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

    @property
    def nbytes(self) -> int:
        return (0 if self.sidebands is None else self.sidebands.nbytes) + sum(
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


@dataclass(frozen=True)
class _Prepared:
    entries: tuple[_Entry | None, ...]
    keys: NDArray[np.void]

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + sum(
            entry.nbytes for entry in self.entries if entry is not None
        )


@dataclass(frozen=True)
class FloquetAdmission:
    """One accepted row's numerical route and optional retained-sideband plan.

    variant: modal second-order Dyson, periodic k=0, or retained sidebands.
    plan: the guard's phase/gain-specific sparse equation for sidebands only.
    """

    variant: Literal["modal", "periodic", "sidebands"]
    plan: sb.Plan | None = None


@dataclass(frozen=True)
class FloquetPlan:
    """Immutable global-row admission map from one guard call.

    admissions contains executable rows. Accuracy-refused and unchecked rows
    carry a periodic k=0 equation; accepted rows keep their original plan. It belongs to the same table/source/budget and
    expires with this evolve; it is independent of density and frame LRU keys.
    """

    admissions: Mapping[int, FloquetAdmission]

    def __post_init__(self) -> None:
        object.__setattr__(self, "admissions", MappingProxyType(dict(self.admissions)))

    @property
    def nbytes(self) -> int:
        """Array bytes in row plans, separate from model-only frame storage."""
        return sum(
            array.nbytes
            for admission in self.admissions.values()
            if admission.plan is not None
            for array in (
                admission.plan.rows,
                admission.plan.columns,
                admission.plan.values,
                admission.plan.exponents,
            )
        )

    @classmethod
    def merge(cls, plans: Iterable[RowPlan]) -> "FloquetPlan":
        """Combine disjoint guard-call decisions into one family plan.

        Empty input gives an empty plan. Raises TypeError for another family's
        plan and ValueError for overlapping global rows. No numerical work is
        repeated and the sparse equations retain their immutable arrays.
        """
        admissions: dict[int, FloquetAdmission] = {}
        for plan in plans:
            if not isinstance(plan, cls):
                raise TypeError("Floquet requires its own row plan")
            if admissions.keys() & plan.admissions.keys():
                raise ValueError("Floquet guard plans must cover disjoint rows")
            admissions.update(plan.admissions)
        return cls(admissions)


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


def _frame_samples(model: SecularModel, row: tuple[int, float, float], count: int):
    port, frequency, amplitude = row
    size = len(model.energies_ghz)
    drive = model.drives[port]
    period = 1 / frequency

    def rhs(time, flat):
        phase = 2 * np.pi * frequency * time
        h = np.diag(model.energies_ghz) + amplitude * (
            np.cos(phase) * drive.in_phase_ghz + np.sin(phase) * drive.quadrature_ghz
        )
        return (-2j * np.pi * h @ flat.reshape(size, size)).ravel()

    times = np.linspace(0, period, count + 1)
    solution = solve_ivp(
        rhs,
        (0, period),
        np.eye(size, dtype=complex).ravel(),
        method="DOP853",
        rtol=2e-12,
        atol=2e-14,
        t_eval=times,
        max_step=period / count,
    )
    if not solution.success:
        raise RuntimeError(f"Floquet period integration failed: {solution.message}")
    final = solution.y[:, -1].reshape(size, size)
    decomposition = schur(final, output="complex")
    triangular = np.asarray(decomposition[0], dtype=np.complex128)
    vectors = np.asarray(decomposition[1], dtype=np.complex128)
    _, assignment = linear_sum_assignment(-(np.abs(vectors) ** 2))
    vectors = vectors[:, assignment]
    energies = -np.angle(np.diag(triangular)[assignment]) / (2 * np.pi * period)
    energies += np.round((model.energies_ghz - energies) / frequency) * frequency
    rotations = np.array(
        [
            solution.y[:, j].reshape(size, size)
            @ (vectors * np.exp(2j * np.pi * energies * t))
            for j, t in enumerate(times)
        ]
    )
    residual = max(
        float(np.max(abs(final.conj().T @ final - np.eye(size)))),
        float(np.max(abs(rotations[-1] - vectors))),
    )
    overlap = float(np.min(abs(np.diag(vectors)) ** 2))
    return energies, rotations[:-1], residual, overlap


def _fourier_averages(samples: NDArray[np.complex128], *, check_guard: bool):
    """Return all harmonics and the even-sample zero mode.

    The array is overwritten by its transform; callers must not reuse samples.
    """
    count = len(samples)
    # The coarse zero mode is the mean of every other sample, so it needs no
    # transform. Compute it before the in-place full transform.
    coarse_zero = samples[::2].sum(axis=0) / (count // 2) if check_guard else None
    fourier = np.asarray(
        fft(samples, axis=0, overwrite_x=True, workers=1), dtype=np.complex128
    )
    fourier /= count
    return fourier, coarse_zero


def _averages(
    model: SecularModel,
    rotations: NDArray[np.complex128],
    stark_port: int,
    ports: _FramePorts,
    *,
    check_guard: bool,
):
    """Return harmonics and, when requested, each probe's zero-mode convergence bound."""
    count, size, _ = rotations.shape
    loss = model.rates_per_ns.sum(axis=0)
    gamma = coherence_decay(model)
    # Population rows use the transfer matrix, which already contains -loss.
    np.fill_diagonal(gamma, loss)
    baths = np.empty((count, size * size, size * size), dtype=np.complex128)
    drives = model.drives[: ports.physical_count] + tuple(
        model.drives[p] for p in ports.virtual
    )
    xs = np.zeros((count, len(drives), size, size), dtype=np.complex128)
    ys = np.zeros_like(xs)
    active_x = [
        (p, d.in_phase_ghz) for p, d in enumerate(drives) if np.any(d.in_phase_ghz)
    ]
    active_y = [
        (p, d.quadrature_ghz) for p, d in enumerate(drives) if np.any(d.quadrature_ghz)
    ]
    for index, rotation in enumerate(rotations):
        adjoint = rotation.conj().T
        # The secular bath is diagonal coherence loss plus population transfer.
        # pairs[i,a,c] = conj(R[i,a])*R[i,c] contracts each part with two
        # small dense products, without a full Liouville basis transform.
        # Transfer already has (a,b,c,d) order. Decay starts in (a,c,b,d)
        # order, so its middle axes must be swapped for row-major rho.
        pairs = (rotation.conj()[:, :, None] * rotation[:, None, :]).reshape(
            size, size * size
        )
        decay = (pairs.T @ gamma @ pairs.conj()).reshape((size,) * 4)
        transfer = (pairs.T @ model.rates_per_ns @ pairs.conj()).reshape((size,) * 4)
        baths[index] = (transfer - decay.transpose(0, 2, 1, 3)).reshape(
            size * size, size * size
        )
        for port, matrix in active_x:
            xs[index, port] = adjoint @ matrix @ rotation
        for port, matrix in active_y:
            ys[index, port] = adjoint @ matrix @ rotation
    bath, coarse_bath = _fourier_averages(baths, check_guard=check_guard)
    del baths
    x, coarse_x = _fourier_averages(xs, check_guard=check_guard)
    y, coarse_y = _fourier_averages(ys, check_guard=check_guard)
    if coarse_bath is None or coarse_x is None or coarse_y is None:
        return bath, x, y, np.empty(0)
    errors = np.maximum(
        np.max(abs(x[0] - coarse_x), axis=(1, 2)),
        np.max(abs(y[0] - coarse_y), axis=(1, 2)),
    )
    # The shared bound covers all physical ports and the Stark port. A virtual
    # probe adds only its own error, leaving other rows' admission unchanged.
    common_error = np.max(
        errors[: ports.physical_count], initial=errors[ports.index(stark_port)]
    )
    convergence = np.maximum(
        errors, max(np.linalg.norm(bath[0] - coarse_bath, 2), common_error)
    )
    return bath, x, y, convergence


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
    energies, rotations, residual, overlap = _frame_samples(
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
    ports = _FramePorts(physical_count, tuple(sorted(virtual)))
    check_guard = bool(np.any(checked))
    bath, x, y, convergence = _averages(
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
    if (
        check_guard
        and _admission(entry, ports.remap(parameters[checked]), budget)[1].any()
    ):
        # Use the original samples, without the former FFT/ifft roundtrip and
        # second full bath transform. Only compact candidates survive the build.
        entry = replace(
            entry,
            sidebands=sb.build(bath, x, y, frequency, (modes, inverse), _comm),
        )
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
            (
                entry.lam,
                entry.modes,
                entry.inverse,
                entry.rotations,
                entry.harmonic,
                entry.couplings,
            ),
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
    """C5 state-independent Floquet preparation and density evolution.

    Original Duhamel accepts retain modal Dyson/periodic apply. Rejected rows
    may use calibrated finite-Fourier admission: retain slow bath/probe modal
    edges within 0.1/ns, average the other |k|<=4 terms and charge all sampled
    higher harmonics to the tail. Aliasing outside the sample grid, full
    finite-Fourier contractivity, global ODE error and directed rounding of
    norms/eigensystems remain uncertified. This is not a budget guarantee.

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
        """Return validity for two constant tones, never reading initial density."""
        return self.guard_prepared(table, rows, context).accepted

    def guard_prepared(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> GuardResult:
        """Return combined k=0/retained-sideband admission and reusable preparations.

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
            _, eligible = _admission(entry, active_parameters, budget)
            if eligible.any():
                if entry.sidebands is None:
                    raise RuntimeError("Floquet sideband preparation failed")
                frame = sb.prepare(
                    entry.sidebands,
                    entry.lam,
                    entry.modes,
                    entry.inverse,
                    active_parameters[eligible],
                    budget=budget,
                )
                entry = replace(entry, sidebands=frame)
                prepared = _Prepared((entry,), prepared.keys)
            preparations.append(
                GuardPreparation(keys[key_index : key_index + 1], prepared)
            )
            passed, plans = _entry_admission(
                entry, active_parameters, selected[members], budget
            )
            accepted[positions[members]] = passed
            admissions.update(plans)
            admissions.update(
                (int(row), FloquetAdmission("periodic"))
                for row in selected[members[~passed]]
            )
        return GuardResult(
            accepted if context.check_guard else executable,
            tuple(preparations),
            FloquetPlan(admissions),
            accuracy_failed=executable & ~accepted if context.check_guard else None,
            precondition=reason,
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
    ) -> NDArray[np.bool_]:
        """Advance arbitrary densities, retaining start and end micromotion.

        context.plan must be this family's merged guard_prepared plan for the same
        table/source/budget. No admission or sparse equation is recomputed here.
        Missing plan or wrong payload raises ValueError; another plan type raises
        TypeError. Missing row admission or nonfinite density raises RuntimeError
        with its segment.

        Return an all-False bool mask aligned with rows; no post-apply check.
        """
        budget, plan = context.budget, context.plan
        if not isinstance(prepared, _Prepared):
            raise ValueError("Floquet requires its own prepared payload")
        if plan is None:
            raise ValueError("Floquet requires a row plan")
        if not isinstance(plan, FloquetPlan):
            raise TypeError("Floquet requires its own row plan")
        parameters = _parameters(table, rows)
        for key in np.unique(key_index):
            positions = np.flatnonzero(key_index == key)
            entry = prepared.entries[int(key)]
            if entry is None:
                raise RuntimeError(
                    f"Floquet invalid frame at segments {rows[positions]}"
                )
            decisions = []
            for row in rows[positions]:
                decision = plan.admissions.get(int(row))
                if decision is None:
                    raise RuntimeError(f"Floquet guard failed at segments {[int(row)]}")
                decisions.append(decision)
            active_parameters = entry.ports.remap(parameters[positions])
            chunk = states[positions].copy()
            old = np.array([d.variant != "sidebands" for d in decisions], dtype=bool)
            modal = np.array([d.variant == "modal" for d in decisions], dtype=bool)
            if old.all():
                # Preserve the incumbent apply batch and its numerical path.
                _advance(entry, active_parameters, chunk, budget, modal)
            else:
                legacy = chunk[old].copy()
                _advance(entry, active_parameters[old], legacy, budget, modal[old])
                chunk[old] = legacy
            for local in np.flatnonzero(~old):
                p = active_parameters[local]
                selected = decisions[local].plan
                if selected is None:
                    raise RuntimeError("Floquet sideband admission requires a plan")
                start = _floquet_k0.rotation(entry.rotations, entry.harmonic, p[1])
                end = _floquet_k0.rotation(entry.rotations, entry.harmonic, p[2])
                chunk[local] = sb.advance(
                    selected,
                    (entry.lam, entry.modes, entry.inverse),
                    start,
                    end,
                    p[0],
                    chunk[local],
                )
            if not np.isfinite(chunk).all():
                raise RuntimeError(
                    f"Floquet nonfinite density at segments {rows[positions]}"
                )
            states[positions] = chunk
        return np.zeros(len(rows), dtype=np.bool_)
