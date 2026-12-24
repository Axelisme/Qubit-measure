"""Estimate the DC energy prefix needed after a rank-one projection."""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from zcu_tools.simulate.evolution import EnvelopeSpec, SecularModel, TimelineBatch
from zcu_tools.simulators.ftf.environment.numeric import EVOLUTION_BUDGET

type _Tone = tuple[float, float, float, str]


def _tones(
    model: SecularModel, batch: TimelineBatch, start: float, stop: float
) -> dict[_Tone, tuple[EnvelopeSpec, NDArray[np.complex128]]]:
    """Group coherent drives; no estimate for cut pulses or IQ calibrations."""
    drives = {drive.name: drive for drive in model.drives}
    operators: dict[_Tone, tuple[EnvelopeSpec, NDArray[np.complex128]]] = {}
    references = {}
    for track in batch.tracks:
        onset = float(track.start_ns[0])
        length = float(track.duration_ns[0])
        if (
            not track.active[0]
            or not track.amplitude[0]
            or onset >= stop
            or onset + length <= start
        ):
            continue
        drive = drives[track.port]
        if onset < start or onset + length > stop or drive.quadrature_ghz.any():
            return {}
        envelope = track.envelopes[track.envelope_index[0]]
        frequency = float(track.frequency_ghz[0])
        key = (onset, frequency, length, envelope.identity)
        # A common reference cancels in the squared modulus. Do not reconstruct
        # absolute carrier phases or infer sidebands from complex envelopes.
        if (
            envelope.samples.imag.any()
            or references.setdefault(key, track.phase_reference_ns)
            != track.phase_reference_ns
        ):
            return {}
        matrix = (
            track.amplitude[0] * np.exp(1j * track.phase_rad[0]) * drive.in_phase_ghz
        )
        if key in operators:
            matrix = operators[key][1] + matrix
        operators[key] = (envelope, matrix)
    return operators


def projected_levels(
    model: SecularModel,
    batch: TimelineBatch,
    start: float,
    stop: float,
    marginal: NDArray[np.float64],
    floor: float,
) -> dict[int, int]:
    """Suggest smaller bases by source state for one point's DC continuation.

    start and stop bound the whole interval in ns. marginal is the population
    at the control handoff. Missing states use the full model. A cut pulse or
    an unsupported drive invalidates the estimate for the entire interval.
    """
    size = len(marginal)
    energies = model.energies_ghz
    gap = energies[:, None] - energies[None, :]
    operators = _tones(model, batch, start, stop)
    if not operators:
        return {}

    # Rows are source projectors. Track reachable populations, not amplitudes.
    reachable = np.eye(size)
    sizes = [k for k in (12, 16, 20) if k < size]
    phases = {k: np.zeros(k) for k in sizes}
    leakage = {k: np.zeros(k) for k in sizes}
    for key, (envelope, operator) in sorted(operators.items()):
        _, frequency, length, _ = key
        flat = envelope.kind == "constant"
        samples = np.abs(envelope.values((np.arange(2000) + 0.5) * length / 2000))
        power = np.abs(operator) ** 2
        peak = power * samples.max() ** 2
        detuning = np.abs(gap) - abs(frequency)
        reach = peak / (peak + detuning**2 + 1e-18)
        np.fill_diagonal(reach, 0)
        # Only a cut through the resonant pair invalidates perturbation theory.
        sizes = [k for k in sizes if not np.any(detuning[k:, :k] == 0)]
        for k in sizes:
            removed = gap[k:, :k]
            shift = (
                -power[k:, :k]
                / 4
                * (1 / (removed - frequency) + 1 / (removed + frequency))
            )
            phases[k] += 2 * np.pi * length * np.mean(samples**2) * shift.sum(axis=0)
            # Abrupt switch-off can leave a first-order amplitude.
            escape = reach[k:, :k].max(axis=0)
            if flat:
                escape = np.sqrt(escape)
            leakage[k] = np.maximum(
                leakage[k], (reachable[:k, :k] * escape).max(axis=1)
            )
        for row in reachable:
            np.maximum(row, (reach * row).max(axis=1), out=row)
        reachable[reachable < 1e-6] = 0

    selected = {}
    for k in sizes:
        phase_error = np.minimum(np.abs(phases[k][:, None] - phases[k]), 2)
        # Leave a safety margin for loss during driven population transfer.
        jump = 2 * model.rates_per_ns[k:, :k].sum(axis=0) * (stop - start)
        for state in range(k):
            weight = marginal[state]
            if weight <= 0 or state in selected:
                continue
            p = reachable[state, :k]
            coherence = np.minimum(np.sqrt(p[:, None] * p), 0.5)
            error = (
                max((coherence * phase_error).max(), leakage[k][state])
                + (p * jump).max()
            )
            if error <= max(EVOLUTION_BUDGET, floor / weight):
                selected[state] = k
    return selected


def needs_full_basis(
    batch: TimelineBatch, size: int, energies: NDArray[np.float64]
) -> bool:
    """Keep all levels for escaped populations or unreliable DC detunings.

    batch is one projected node's next span, including its cavity shift.
    energies holds the full DC spectrum in GHz. Never hide an inversion
    from Evolution or truncate a transition swept into resonance.
    """
    assert batch.initial_densities is not None and batch.start_ns is not None
    if batch.initial_densities[:, size:, :].any():
        return True
    ((shift,),) = batch.segment_shifts
    shifted = energies + shift.energy_shift_ghz
    if np.any(np.diff(shifted) < 0):
        return True
    bare = energies[size:, None] - energies[None, :size]
    actual = shifted[size:, None] - shifted[None, :size]
    for track in batch.tracks:
        start = track.start_ns[0]
        if (
            track.active[0]
            and track.amplitude[0]
            and start < batch.end_ns[0]
            and start + track.duration_ns[0] > batch.start_ns[0]
        ):
            detuning = bare - abs(track.frequency_ghz[0])
            if np.any(np.abs(actual - bare) >= np.abs(detuning) / 2):
                return True
    return False


def prefix_batch(batch: TimelineBatch, size: int) -> TimelineBatch:
    """Restrict a continuation wholly supported in the first size levels."""
    assert batch.initial_densities is not None
    return replace(
        batch,
        initial_densities=batch.initial_densities[:, :size, :size],
        segment_shifts=tuple(
            tuple(
                replace(
                    shift,
                    energy_shift_ghz=shift.energy_shift_ghz[:size],
                    dephasing_per_ns=shift.dephasing_per_ns[:size, :size],
                )
                for shift in row
            )
            for row in batch.segment_shifts
        ),
    )
