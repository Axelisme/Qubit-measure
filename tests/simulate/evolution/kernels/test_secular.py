"""Check idle common-bath evolution against a dense Lindblad reference."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.linalg import expm
from zcu_tools.simulate import evolution, routing

from .._engine import batch


def _dense_idle_reference(
    model: evolution.SecularModel,
    duration: float,
    initial: NDArray[np.complex128],
    *,
    sectors: tuple[NDArray[np.int64], ...] = (),
) -> NDArray[np.complex128]:
    # Form the density-space generator from Lindblad jumps. Unless the fixture
    # gives invariant sectors, exponentiate the full generator, which is not
    # triangular in the near-degenerate case.
    energies = model.energies_ghz
    phase = -2j * np.pi * (energies[:, None] - energies[None, :])
    generator = np.diag((phase - model.dephasing_per_ns).ravel())
    residual = model.rates_per_ns.copy()
    jumps = []
    for group in model.coherence_groups:
        jump = np.zeros(model.rates_per_ns.shape, dtype=complex)
        for target, source, amplitude in group:
            jump[target, source] = amplitude
            residual[target, source] -= abs(amplitude) ** 2
        jumps.append(jump)
    for target, source in zip(*np.nonzero(residual > 0), strict=True):
        jump = np.zeros(model.rates_per_ns.shape, dtype=complex)
        jump[target, source] = np.sqrt(residual[target, source])
        jumps.append(jump)
    identity = np.eye(len(energies))
    for jump in jumps:
        damping = jump.conj().T @ jump
        generator += np.kron(jump, jump.conj()) - 0.5 * (
            np.kron(damping, identity) + np.kron(identity, damping.T)
        )
    states = initial.reshape(len(initial), -1)
    if not sectors:
        return (states @ expm(duration * generator).T).reshape(initial.shape)
    result = np.zeros_like(states)
    for sector in sectors:
        restricted = generator[np.ix_(sector, sector)]
        result[:, sector] = states[:, sector] @ expm(duration * restricted).T
    return result.reshape(initial.shape)


def _coherent_inputs(size: int, pairs: list[tuple[int, int]]) -> NDArray[np.complex128]:
    states = np.zeros((len(pairs), size), dtype=complex)
    for state, (first, second) in zip(states, pairs, strict=True):
        state[first], state[second] = 1 / np.sqrt(2), 1j / np.sqrt(2)
    return states[:, :, None] * states[:, None, :].conj()


@pytest.mark.sim
@pytest.mark.parametrize("reverse_transfer", [False, True], ids=["triangle", "cycle"])
def test_t4_evolves_independent_common_bath_blocks(reverse_transfer: bool) -> None:
    duration = 2000.0
    rates = np.zeros((12, 12))
    energies = np.arange(12, dtype=float)
    pure = np.zeros(12)
    groups = []
    pairs = []
    cases = [
        (0, (0.5, 0.5 + 1e-13), (0.25, 0.25)),
        (4, (12_000.0, 11_920.0), (0.25, 0.25)),
        (8, (0.5, 0.5), (0.25, 1_600.0)),
    ]
    for start, phases, decays in cases:
        s0, s1, t0, t1 = range(start, start + 4)
        a, b = 0.004 + 0.003j, 0.006 - 0.002j
        groups.append(((t0, s0, a), (t1, s1, b)))
        rates[t0, s0], rates[t1, s1] = abs(a) ** 2, abs(b) ** 2
        if reverse_transfer:
            groups.append(((s0, t0, b), (s1, t1, a)))
            rates[s0, t0], rates[s1, t1] = abs(b) ** 2, abs(a) ** 2
        for (i, j), angle, loss in zip(
            ((s0, s1), (t0, t1)), phases, decays, strict=True
        ):
            pairs.append((i, j))
            energies[j] = energies[i] + angle / (2 * np.pi * duration)
            pure[i] = 2 * loss / duration - rates[:, i].sum() - rates[:, j].sum()
    dephasing = (pure[:, None] + pure[None, :]) / 2
    np.fill_diagonal(dephasing, 0)
    model = evolution.SecularModel(
        (0,),
        "independent coherence blocks",
        energies,
        np.eye(12, dtype=complex),
        (),
        rates,
        dephasing,
        coherence_groups=tuple(groups),
    )
    initial = _coherent_inputs(12, pairs)
    timeline = replace(
        batch(len(initial), duration=duration),
        start_ns=np.zeros(len(initial)),
        initial_densities=initial,
    )
    with (
        closing(evolution.ModelSource(initial[0], lambda _: model)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        actual = routing.evolve(
            engine, source, (timeline,), budget=1e-10, families=("t4",)
        ).densities
    # These inputs populate only the diagonal and the indicated coherence
    # pairs and their conjugates. The jumps never connect different quartets.
    # Exclude unoccupied sectors so their fast phases do not condition expm.
    rows, cols = np.asarray(pairs).T
    sectors = (
        13 * np.arange(12),
        *((12 * rows + cols).reshape(-1, 2)),
        *((12 * cols + rows).reshape(-1, 2)),
    )
    expected = _dense_idle_reference(model, duration, initial, sectors=sectors)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.sim
def test_t4_resolves_nearly_equal_diagonals_without_reusing_another_levels_bath() -> (
    None
):
    # At level zero the last two time-scaled block diagonals differ by one
    # complex128 ulp. A triangular divided difference loses digits there.
    indices = np.arange(6)
    energies = np.array([0.0, 0.13, 0.24, 0.35, 0.48, 0.59]) - np.linspace(0, 0.033, 6)
    gamma = (indices[:, None] - indices[None, :]) ** 2 * 0.001
    rates = np.full((6, 6), 0.018)
    rates[indices, indices] = 0
    rates[1, 0] = 0.035
    model = evolution.SecularModel(
        (0,),
        "near-degenerate coherence chain",
        energies,
        np.eye(6, dtype=complex),
        (),
        rates,
        gamma + gamma * 0.8,
        coherence_groups=(
            ((1, 0, 0.10 + 0.02j), (4, 3, 0.12 - 0.02j)),
            ((2, 1, 0.08 - 0.08j), (5, 4, 0.10 + 0.08j)),
        ),
    )
    split = replace(
        model, level=(1,), identity="independent jumps", coherence_groups=()
    )
    initial = _coherent_inputs(6, [(0, 3), (1, 4), (2, 5), (0, 3)])
    duration = 6.2
    idle = batch(len(initial), duration=duration)
    timeline = replace(
        idle,
        flux=replace(idle.flux, level=np.array([[0], [0], [0], [1]])),
        start_ns=np.zeros(len(initial)),
        initial_densities=initial,
    )
    models = {model.level: model, split.level: split}
    with (
        closing(evolution.ModelSource(initial[0], models.__getitem__)) as source,
        closing(evolution.Engine(1, backend="cpu")) as engine,
    ):
        actual = routing.evolve(
            engine, source, (timeline,), budget=1e-10, families=("t4",)
        ).densities
    expected = np.concatenate(
        (
            _dense_idle_reference(model, duration, initial[:3]),
            _dense_idle_reference(split, duration, initial[3:]),
        )
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
