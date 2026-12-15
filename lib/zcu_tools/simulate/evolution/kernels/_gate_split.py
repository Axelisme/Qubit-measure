"""Density probes for phase-covariant gate Strang playback."""

import numpy as np
from numba import njit

from ._secular import split_lab_bath_step


@njit(cache=True, nogil=True)
def _probe_difference(probe, fine, coarse, fine_bath, coarse_bath):
    left = right = probe
    for i in range(len(coarse)):
        left = split_lab_bath_step(left, coarse[i], coarse_bath)
        right = split_lab_bath_step(right, fine[2 * i], fine_bath)
        right = split_lab_bath_step(right, fine[2 * i + 1], fine_bath)
    difference = np.max(np.abs(left - right))
    return difference if np.isfinite(difference) else np.inf


@njit(cache=True, nogil=True)
def split_difference(unitaries, angles, charges, coarse_step, fine_step):
    """Return the max lab density difference of n and 2n split sweeps.

    Supply the canonical dressed Hilbert steps at 2n, the into-lab angles
    at their endpoints, integer carrier charges, and matching half-step baths.
    Probe ground-state input and both quadratures of each coupled coherence.
    Use two fixed carrier phases, not the phase or density of a specific row.
    The coarse Hilbert step composes adjacent fine steps: only the positions
    of the baths differ. Inputs are not mutated. This is a sampled estimate.
    """
    count, size, _ = unitaries.shape
    coarse_bath, fine_bath = coarse_step[:3], fine_step[:3]
    error = 0.0
    fine = np.empty_like(unitaries)
    coarse = np.empty((count // 2, size, size), dtype=np.complex128)
    probe = np.zeros((size, size), dtype=np.complex128)
    for theta in (0.0, np.pi / 3):
        phases = np.exp(1j * (angles + theta * charges))
        for i in range(count):
            fine[i] = phases[i + 1, :, None] * unitaries[i] * phases[i].conj()
        for i in range(count // 2):
            coarse[i] = fine[2 * i + 1] @ fine[2 * i]
        probe[0, 0] = 1
        error = max(
            error, _probe_difference(probe, fine, coarse, fine_bath, coarse_bath)
        )
        probe[0, 0] = 0
        for index in range(len(fine_step.blocks.rows)):
            row, col = fine_step.blocks.rows[index], fine_step.blocks.cols[index]
            if row < col:
                # E_rc is the combination of the two Hermitian quadratures.
                # The map preserves adjoints and |rho_rc| <= 1/2.
                probe[row, col] = 1
                error = max(
                    error,
                    _probe_difference(probe, fine, coarse, fine_bath, coarse_bath),
                )
                probe[row, col] = 0
    return error
