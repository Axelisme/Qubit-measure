"""Check the prepared coherence map against independent dense exponentials."""

import numpy as np
import pytest
from scipy.linalg import expm
from zcu_tools.simulate.evolution import SecularModel
from zcu_tools.simulate.evolution.kernels._secular import (
    CoupledCoherences,
    secular_bath_map,
)


def _map_by_density_entry(coupling: CoupledCoherences):
    entries = [
        (int(row), int(col))
        for row, col in zip(coupling.rows, coupling.cols, strict=True)
    ]
    prepared = {}
    for positions, matrices in coupling.batches:
        for indices, matrix in zip(positions, matrices, strict=True):
            for row, i in enumerate(indices):
                for col, j in enumerate(indices):
                    prepared[entries[i], entries[j]] = matrix[row, col]
    return prepared


@pytest.mark.sim
@pytest.mark.parametrize("reverse_transfer", [False, True], ids=["triangle", "cycle"])
def test_coherence_step_exponentiates_different_blocks_in_one_batch(
    reverse_transfer: bool,
) -> None:
    duration = 2000.0
    rates = np.zeros((12, 12))
    decay = np.zeros_like(rates)
    phase = np.zeros_like(rates)
    groups = []
    expected = {}
    cases = [
        (0, (0.5, 0.5 + 1e-13), (0.25, 0.25)),
        (4, (12_000.0, 11_920.0), (0.25, 0.25)),
        (8, (0.5, 0.5), (0.25, 1_600.0)),
    ]
    for start, phases, decays in cases:
        s0, s1, t0, t1 = range(start, start + 4)
        source, target = (s0, s1), (t0, t1)
        a, b = 0.004 + 0.003j, 0.006 - 0.002j
        groups.append(((t0, s0, a), (t1, s1, b)))
        rates[t0, s0], rates[t1, s1] = abs(a) ** 2, abs(b) ** 2
        if reverse_transfer:
            groups.append(((s0, t0, b), (s1, t1, a)))
            rates[s0, t0], rates[s1, t1] = abs(b) ** 2, abs(a) ** 2
        for pair, angle, loss in zip((source, target), phases, decays, strict=True):
            phase[pair], phase[pair[::-1]] = angle / duration, -angle / duration
            decay[pair] = decay[pair[::-1]] = loss / duration
        generator = np.array(
            [
                [
                    1j * phase[source] - decay[source],
                    b * a.conjugate() if reverse_transfer else 0,
                ],
                [a * b.conjugate(), 1j * phase[target] - decay[target]],
            ]
        )
        mapping = expm(duration * generator)
        for row, to_entry in enumerate((source, target)):
            for col, from_entry in enumerate((source, target)):
                coefficient = mapping[row, col]
                expected[to_entry, from_entry] = coefficient
                expected[to_entry[::-1], from_entry[::-1]] = coefficient.conjugate()

    model = SecularModel(
        (0,),
        "prepared coherence blocks",
        np.arange(12, dtype=float),
        np.eye(12, dtype=np.complex128),
        (),
        rates,
        np.zeros_like(rates),
        coherence_groups=tuple(groups),
    )
    _, coupling = secular_bath_map(model).coherence_step(duration, phase, decay)
    assert coupling is not None
    prepared = _map_by_density_entry(coupling)
    assert prepared.keys() == expected.keys()
    differences = np.array(
        [prepared[key] - reference for key, reference in expected.items()]
    )
    assert np.max(np.abs(differences)) <= 1e-12


@pytest.mark.sim
def test_three_coherence_chain_with_nearly_equal_diagonal() -> None:
    # The last two diagonal entries of the time-scaled block differ by one
    # complex128 ulp. SciPy 1.17.1 loses digits in the triangular divided
    # difference (exp(d2) - exp(d1)) / (d2 - d1) after squaring.
    indices = np.arange(6)
    energies = np.array([0.0, 0.13, 0.24, 0.35, 0.48, 0.59]) - np.linspace(0, 0.033, 6)
    gamma = (indices[:, None] - indices[None, :]) ** 2 * 0.001
    rates = np.full((6, 6), 0.018)
    rates[indices, indices] = 0
    rates[1, 0] = 0.035
    model = SecularModel(
        (0,),
        "near-degenerate coherence chain",
        energies,
        np.eye(6, dtype=np.complex128),
        (),
        rates,
        gamma + gamma * 0.8,
        coherence_groups=(
            ((1, 0, 0.10 + 0.02j), (4, 3, 0.12 - 0.02j)),
            ((2, 1, 0.08 - 0.08j), (5, 4, 0.10 + 0.08j)),
        ),
    )
    bath = secular_bath_map(model)
    phase = -2 * np.pi * (energies[:, None] - energies[None, :])
    _, coupling = bath.coherence_step(6.2, phase, bath.coherence_decay)
    assert coupling is not None
    prepared = _map_by_density_entry(coupling)
    entries = [(0, 3), (1, 4), (2, 5)]
    actual = np.array([[prepared[row, col] for col in entries] for row in entries])
    # 80-digit mpmath.expm of the lower bidiagonal generator, rounded to
    # complex128. The first subdiagonal is also checked by the two-mode
    # divided difference evaluated continuously at equal diagonals.
    expected = np.array(
        [
            [0.46960996448170134 + 0.14363153547835925j, 0, 0],
            [
                0.03065679191969264 + 0.023761557769704678j,
                0.4950221392729478 + 0.15140392099223904j,
                0,
            ],
            [
                0.0012234253287450355 - 0.001261646336361831j,
                0.018427961687774705 - 0.04269364969804579j,
                0.4950221392729481 + 0.15140392099223815j,
            ],
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
