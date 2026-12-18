"""Midpoint-frozen carrier periods, with Chebyshev/Fourier unitary tables."""

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from .._carrier_fold import FoldedDrive
from ..kernel import ApplyContext, GuardResult, KernelContext, Prepared, SegmentTable
from ..secular import SecularModel
from ._period_table import (
    PeriodEntry,
    PeriodPlayback,
    PeriodPrepared,
    UnitaryTable,
    advance_tail,
    band_keys,
    envelopes,
    periods,
)
from ._secular import cached_secular_bath
from ._shaped import drive_bounds
from ._workload_facts import envelope_bounds
from .dop853 import prepare_models


def _unitary_table(
    model: SecularModel, port: int, frequency: float, bound: float
) -> NDArray[np.complex128]:
    """Return amplitude/phase coefficients for the row's actual drive port."""
    size = len(model.energies_ghz)
    angles = np.pi * (np.arange(8) + 0.5) / 8
    amplitudes = bound * (1 + np.cos(angles)) / 2
    phases = 2 * np.pi * np.arange(16) / 16
    transform = 2 / 8 * np.cos(np.arange(8)[:, None] * angles)
    transform[0] /= 2
    # A common energy shift is unobservable and reduces low-carrier ODE work.
    energies = model.energies_ghz
    h0 = np.diag(energies - (energies[0] + energies[-1]) / 2)
    drive = model.drives[port]
    fft_scale = 1 / 16
    if isinstance(drive, FoldedDrive):
        # Sample relative to the first folded line so clock translations
        # do not rotate the physical lattice or its aliased harmonics.
        phases -= drive.phase_rad
        # Express the fit in the original theta coordinate used by playback.
        # Match its FFT mode convention, including Nyquist at -8.
        modes = np.fft.fftfreq(16, d=1 / 16)
        fft_scale = np.exp(1j * modes[None, :, None, None] * drive.phase_rad) / 16

    def rhs(time: float, flat: NDArray[np.complex128]) -> NDArray[np.complex128]:
        z = amplitudes[:, None] * np.exp(
            1j * (phases[None, :] + 2 * np.pi * frequency * time)
        )
        h = (
            h0
            + z.real[..., None, None] * drive.in_phase_ghz
            + z.imag[..., None, None] * drive.quadrature_ghz
        )
        return (-2j * np.pi * (h @ flat.reshape(8, 16, size, size))).ravel()

    solution = solve_ivp(
        rhs,
        (0, 1 / abs(frequency)),
        np.broadcast_to(np.eye(size, dtype=complex), (8, 16, size, size))
        .copy()
        .ravel(),
        method="DOP853",
        rtol=2e-11,
        atol=2e-13,
        max_step=1 / (32 * abs(frequency)),
        t_eval=[1 / abs(frequency)],
    )
    if not solution.success:
        raise RuntimeError(f"period table preparation: {solution.message}")
    values = solution.y[:, -1].reshape(8, 16, size, size)
    coefficients = np.einsum(
        "ab,bkij->akij", transform, np.fft.fft(values, axis=1) * fft_scale
    )
    return np.asarray([coefficients], dtype=np.complex128)


class PeriodTableKernel:
    """Shaped one-tone kernel; the engine owns amortized preparation dispatch.

    Keys contain flux level, port, signed carrier and a power-of-two amplitude
    band. The engine namespaces keys by ModelSource identity. Phase, gain,
    envelope and duration can vary at apply. Eight Chebyshev nodes cover [0, 2**band]; sixteen Fourier samples
    cover phase. Zero carrier uses a kernel-local DC direct-integration path,
    retained for standalone and injected-registry callers. Default Engine costs
    put terminal DOP853 before period_table for DC, so it is not an Engine fast
    path. Model-only guards limit envelope motion, bandwidth and secular
    splitting; their calibrated allowance is 1e-2 rather than the general
    per-segment budget.
    """

    name = "period_table"
    guard_builds = False

    def guard(
        self,
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> NDArray[np.bool_]:
        """Check model-only envelope, interpolation and splitting estimates.

        Rejected rows need direct integration. These calibrated estimates do
        not certify arbitrary multilevel dynamics against the segment budget.
        No density is read and no trial evolution is performed.
        """
        return self.assess_guard(table, rows, context).accepted

    def assess_guard(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> GuardResult:
        executable = table.tones[rows] == 1
        reason = "requires one tone at fixed flux"
        if not context.check_guard or not np.any(executable):
            return GuardResult(executable, precondition=reason)
        accepted = executable.copy()
        accepted[executable] = self._accuracy(table, rows[executable], context)
        return GuardResult(
            accepted, accuracy_failed=executable & ~accepted, precondition=reason
        )

    def _accuracy(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.bool_]:
        source = context.source
        keys = self.prepare_keys(table, rows, context)
        frequencies = np.abs(keys["frequency"])
        period = 1 / np.where(frequencies > 0, frequencies, 1)
        # ADR-0078: use one carrier period as the fixed step for the transfer guard.
        strength, gamma, transfer = drive_bounds(
            table, rows, source, context.work_plan, transfer_step_ns=period
        )
        bounds = envelope_bounds(table, context.work_plan)
        peaks, slopes = bounds.peaks, bounds.slopes
        envelopes = table.tone_envelope[rows, 0]
        gain = np.abs(table.tone_amplitude[rows, 0])
        motion = 2 * np.pi * gain * strength * slopes[envelopes] * period**2
        bandwidth = np.exp2(keys["band"]) * strength * period
        split = (
            table.duration_ns[rows]
            * period**2
            * gamma
            * (gain * peaks[envelopes] * strength) ** 2
        )
        split += table.duration_ns[rows] * period**2 * transfer
        # DC and zero gain use direct integration in apply.
        return (frequencies == 0) | (
            (motion <= 0.05) & (bandwidth <= 0.5) & (split <= 0.01)
        )

    def prepare_keys(
        self, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
    ) -> NDArray[np.void]:
        """Share a port's band table across shape, duration and phase changes."""
        return band_keys(table, rows, context.work_plan)

    def cost(self, table: SegmentTable, rows: NDArray[np.int64]) -> NDArray[np.float64]:
        """Estimate period count, using direct-solver steps for DC rows."""
        frequencies = np.abs(table.tone_frequency_ghz[rows, 0])
        return 1 + table.duration_ns[rows] * np.where(frequencies > 0, frequencies, 20)

    def prepare(
        self,
        keys: NDArray[np.void],
        table: SegmentTable,
        rows: NDArray[np.int64],
        context: KernelContext,
    ) -> Prepared:
        """Build immutable band tables and half-period dissipators, without rho.

        rows are representative table rows aligned with keys; numerical solver
        failure raises RuntimeError. DC entries retain only model data.
        """
        source, budget = context.source, context.budget
        del table, rows
        tail_budget = min(budget, 1e-8)
        entries = []
        for key in keys:
            model = source.shifted_model(
                tuple(int(v) for v in key["level"]), bytes(key["shift"])
            )
            frequency = float(key["frequency"])
            bound = float(2.0 ** int(key["band"]))
            size = len(model.energies_ghz)
            bath_step = None
            coefficients = np.empty((0, 8, 16, size, size), dtype=np.complex128)
            if frequency != 0:
                bath = cached_secular_bath(source, model.level)
                bath_step = bath.lab_step(model, 0.5 / abs(frequency))
                coefficients = _unitary_table(model, int(key["port"]), frequency, bound)
            coefficients.setflags(write=False)
            tail_data = prepare_models([model], include_transfer=True)
            entries.append(
                PeriodEntry(
                    tail_data,
                    tail_budget,
                    frequency,
                    bound,
                    coefficients,
                    bath_step,
                )
            )
        return PeriodPrepared(tuple(entries))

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
        """Advance rows in place with per-period Strang and directly solved tails.

        Negative carriers use period 1/abs(f); DC integrates the whole shape.
        A payload from another kernel raises ValueError. Nonfinite output or
        integration failure raises RuntimeError, never a silent fallback.

        Return an all-False bool mask aligned with rows; no post-apply check.
        """
        context.require_no_plan()
        budget = context.budget
        if not isinstance(prepared, PeriodPrepared):
            raise ValueError("period_table requires its own prepared payload")
        for index, entry in enumerate(prepared.entries):
            mask = key_index == index
            if not np.any(mask):
                continue
            selected = rows[mask]
            chunk = states[mask].copy()
            starts = np.zeros(len(selected))
            step = entry.bath_step
            if step is not None:
                # ADR-0078: bound transfer omission over the whole segment, not per period.
                duration = table.duration_ns[selected]
                period = 1 / abs(entry.frequency)
                cycles = np.floor(duration / period).astype(np.int64)
                elapsed = (np.arange(int(cycles.max()))[None, :] + 0.5) * period
                elapsed = np.asarray(
                    np.broadcast_to(elapsed, (len(selected), elapsed.shape[1])),
                    dtype=np.float64,
                )
                amplitudes = envelopes(table, selected, elapsed)
                periods(
                    chunk,
                    PeriodPlayback(
                        np.zeros(len(selected), dtype=np.int64),
                        amplitudes,
                        table.tone_theta_rad[selected, 0],
                        cycles,
                        step.includes_transfer(duration, budget),
                    ),
                    UnitaryTable(
                        entry.bound,
                        entry.expanded_coefficients(),
                        entry.subdivisions,
                        entry.block_cycles,
                        entry.project_unitary,
                        1 if entry.frequency > 0 else -1,
                        entry.harmonics,
                    ),
                    step,
                )
                starts = np.asarray(cycles * period, dtype=np.float64)
            advance_tail(entry, table, selected, starts, chunk)
            if not np.isfinite(chunk).all():
                raise RuntimeError(f"period table nonfinite density in rows {selected}")
            states[mask] = chunk
        return np.zeros(len(rows), dtype=np.bool_)
