"""Transition-wise population bound for unpruned second-order Dyson evolution."""

import numpy as np
from numpy.typing import NDArray

from ..kernel import KernelContext, SegmentTable
from ..secular import SecularModel
from ..state import transform_density
from ._dyson_model import parameters
from ._secular import SecularBathODE


def _transfer_bound(
    model: SecularModel,
    bath: SecularBathODE,
    plus: NDArray[np.complex128],
    params: NDArray[np.float64],
    initial: NDArray[np.complex128],
    known_input: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bound the additional first/second-order population terms from recycling."""
    size = len(initial)
    # The absolute recycling column sum cannot exceed the pair loss: each
    # jump contributes |a_i a_j| <= (|a_i|² + |a_j|²)/2. So each free
    # coherence block is contractive in the flattened 1-norm. The population
    # commutator then costs at most the largest drive strength in that block
    # per unit of coherence 1-norm (the population difference has trace zero).
    sideband_strength = 2 * np.pi * (abs(plus) + abs(plus.T))
    block_drive = np.zeros(size**2)
    for indices in bath.coupled_indices():
        block_drive[indices] = sideband_strength.ravel()[indices].max()
    source_weights = np.bincount(
        bath.transfer_source,
        weights=abs(bath.transfer_coefficient) * block_drive[bath.transfer_target],
        minlength=size**2,
    )
    driven = np.flatnonzero(source_weights)
    i, j = np.divmod(driven, size)
    gain, duration = abs(params[:, 1]), params[:, 2]
    populations = initial.diagonal().real
    q = bath.population_generator
    # For known inputs Q commutes with the stochastic population propagator,
    # so ||Q p(0)||_1 bounds the entire population drift rate, even at equilibrium.
    drift = np.where(
        known_input, np.linalg.norm(q @ populations, 1), np.linalg.norm(q, 1)
    )
    d0 = np.where(known_input, abs(populations[i, None] - populations[j, None]), 1)
    difference = np.minimum(1, d0 + drift * duration)
    omega = 2 * np.pi * params[:, 0]
    decay = -bath.coherence_decay[i, j] - 2j * np.pi * (
        model.energies_ghz[i] - model.energies_ghz[j]
    )
    # Bound the scalar source coherence driven by the freely evolving
    # population difference, by integration by parts or the plain time integral.
    driven_coherence = np.zeros_like(difference)
    for sign, amplitude in ((-1, abs(plus[j, i])), (1, abs(plus[i, j]))):
        gap = abs(sign * 1j * omega - decay[:, None])
        integral = np.full_like(difference, np.inf)
        np.divide(2 * difference + drift * duration, gap, out=integral, where=gap > 0)
        driven_coherence += (
            2
            * np.pi
            * amplitude[:, None]
            * gain
            * np.minimum(duration * difference, integral)
        )
    c0 = np.where(known_input, abs(initial[i, j, None]), 0.5)
    # Duhamel integrates recycling once and the population drive once.
    weights = duration**2 / 2 * gain * source_weights[driven, None]
    return np.sum(weights * c0, axis=0), np.sum(weights * driven_coherence, axis=0)


def population_bound(
    model: SecularModel,
    bath: SecularBathODE,
    port: int,
    params: NDArray[np.float64],
    initial: NDArray[np.complex128],
    known_input: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Return B2 for each (frequency GHz, gain, duration ns, phase rad) row.

    bath must come from the same shifted model and include every transfer.
    initial is the full known density in this model's eigenbasis.
    known_input marks source or engine-certified prefix inputs; they use actual pair magnitudes
    abs(initial[i,j]) and the off-diagonal trace norm, without zeroing small
    coherence. All other rows use the universal density bound (d0=D=1,
    cij=1/2, c=2). Coherence phases are deliberately unused. The model must
    supply Hermitian drives and a valid secular Lindblad dissipator. This bounds
    driven-minus-free populations of the unpruned second-order approximation,
    not the error against exact dynamics. No density evolution is performed.
    """
    populations = np.maximum(np.diag(initial).real, 0.0)
    off_diagonal = initial - np.diag(np.diag(initial))
    coherence = float(np.linalg.norm(off_diagonal, "nuc"))
    omega = 2 * np.pi * params[:, 0]
    gain, duration = abs(params[:, 1]), params[:, 2]
    drive = model.drives[port]
    plus = (drive.in_phase_ghz - 1j * drive.quadrature_ghz) / 2
    minus = plus.conj().T
    coherence_loss = bath.coherence_decay
    q_matrix = bath.population_generator
    q = float(np.linalg.norm(q_matrix, 1))
    q_inf = float(np.linalg.norm(q_matrix, np.inf))
    diagonal = np.zeros(len(params))
    linear = np.zeros(len(params))
    for i in range(len(populations)):
        for j in range(i + 1, len(populations)):
            gamma = coherence_loss[i, j]
            decay = -gamma - 2j * np.pi * (
                model.energies_ghz[i] - model.energies_ghz[j]
            )
            z_minus, z_plus = abs(-1j * omega - decay), abs(1j * omega - decay)
            u_minus = 2 * np.pi * gain * abs(minus[i, j])
            u_plus = 2 * np.pi * gain * abs(plus[i, j])
            d0 = np.where(known_input, abs(populations[j] - populations[i]), 1.0)
            difference = np.minimum(1.0, d0 + q * duration)
            # Near resonance take the finite nonoscillatory S branch. Safe
            # denominators also prevent overflow in the unused refined branch.
            resonant = (z_minus < 1e-12) | (z_plus < 1e-12)
            safe_minus = np.maximum(z_minus, 1e-12)
            safe_plus = np.maximum(z_plus, 1e-12)
            v_minus, v_plus = u_minus / safe_minus, u_plus / safe_plus
            j_minus = np.full(len(params), np.inf)
            j_plus = np.full(len(params), np.inf)
            np.divide(2 + q_inf * duration, z_minus, out=j_minus, where=z_minus > 0)
            np.divide(2 + q_inf * duration, z_plus, out=j_plus, where=z_plus > 0)
            j_minus = np.minimum(duration, j_minus)
            j_plus = np.minimum(duration, j_plus)
            beat = np.full(len(params), np.inf)
            np.divide(
                2 * difference + duration * (q_inf * difference + q),
                abs(2 * omega),
                out=beat,
                where=omega != 0,
            )
            beat = np.minimum(duration * difference, beat)
            refined = (
                2 * gamma * duration * difference * (v_minus**2 + v_plus**2)
                + 2 * u_minus * u_plus * (1 / safe_minus + 1 / safe_plus) * beat
                + 2 * d0 * (v_minus + v_plus) * (u_minus * j_minus + u_plus * j_plus)
                + q * duration**2 * (v_minus + v_plus) * (u_minus + u_plus)
            )
            simple = (u_minus + u_plus) ** 2 * duration**2 * difference
            diagonal += np.where(resonant, simple, np.minimum(simple, refined))
            cij = np.where(known_input, abs(initial[i, j]), 0.5)
            linear += 2 * cij * (u_minus * j_minus + u_plus * j_plus)
    c = np.where(known_input, coherence, 2.0)
    a = (
        4
        * np.pi
        * gain
        * duration
        * (
            np.linalg.norm(drive.in_phase_ghz, 2)
            + np.linalg.norm(drive.quadrature_ghz, 2)
        )
    )
    if bath.transfer_coefficient.size:
        linear_margin, diagonal_margin = _transfer_bound(
            model, bath, plus, params, initial, known_input
        )
        linear += linear_margin
        diagonal += diagonal_margin
    return diagonal + np.minimum(linear, c * a) + c * a**2 / 2


def accepts_population_bound(
    table: SegmentTable,
    rows: NDArray[np.int64],
    context: KernelContext,
    model: SecularModel,
    bath: SecularBathODE,
    port: int,
) -> NDArray[np.bool_]:
    """Test B2 using only source or engine-certified known inputs, never workers.

    bath must come from the same shifted model and include every transfer.
    No-drive shared prefixes retain their B2 exemption. Driven groups without
    a computed input use the arbitrary-input bound until the engine resolves
    their prefix. Basis conversion and scalar bounds do not evolve density.
    """
    source, budget = context.source, context.budget
    params = parameters(table, rows)
    groups = table.prefix_group
    selected: dict[int | None, list[int]] = {}
    for index, row in enumerate(rows):
        group = groups[row] if groups is not None else None
        selected.setdefault(group, []).append(index)
    accepted = np.zeros(len(rows), dtype=bool)
    dc = source.model((0,) * len(model.level))
    for group, indices in selected.items():
        positions = np.array(indices, dtype=np.int64)
        if group is not None and table.prefix_no_drive[group]:
            accepted[positions] = True
            continue
        initial = table.prefix_inputs.get(group) if group is not None else None
        known = np.full(len(positions), initial is not None, dtype=bool)
        known |= table.start_ns[rows[positions]] == 0
        if initial is None:
            initial = source.initial_density
        if not np.array_equal(model.eigenvectors, dc.eigenvectors):
            initial = transform_density(initial, dc.eigenvectors, model.eigenvectors)
        bound = population_bound(model, bath, port, params[positions], initial, known)
        accepted[positions] = bound + budget / 8 <= min(0.02, (1.5 * budget) ** (2 / 3))
    return accepted
