"""Dressed resonator eigensystem against analytic two-state blocks."""

import numpy as np
from numpy.testing import assert_allclose
from zcu_tools.simulate.resonator_mode import diagonalize_resonator


def test_coupled_blocks_match_analytic_energies_and_lowering():
    # The two 2x2 parity blocks have gaps 5 GHz and 1 GHz and coupling .4 GHz.
    ce, se = np.cos(0.5 * np.arctan(0.8 / 5)), np.sin(0.5 * np.arctan(0.8 / 5))
    co, so = np.cos(0.5 * np.arctan(0.8)), np.sin(0.5 * np.arctan(0.8))
    # Rows: |00>, |01>, |10>, |11>. Columns: ascending dressed states.
    dressed = np.array(
        [[ce, 0, 0, se], [0, -so, co, 0], [0, co, so, 0], [-se, 0, 0, ce]]
    )
    native_rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    hamiltonian = native_rotation @ np.diag([0, 2]) @ native_rotation.conj().T
    coupling = (
        native_rotation @ np.array([[0, 0.4], [0.4, 0]]) @ native_rotation.conj().T
    )

    result = diagonalize_resonator(hamiltonian, coupling, 3.0, 2)

    assert_allclose(
        result.energies_ghz,
        [
            (5 - np.hypot(5, 0.8)) / 2,
            (5 - np.hypot(1, 0.8)) / 2,
            (5 + np.hypot(1, 0.8)) / 2,
            (5 + np.hypot(5, 0.8)) / 2,
        ],
    )
    bare_lowering = np.array([[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
    expected = np.abs(dressed.T @ bare_lowering @ dressed)
    assert_allclose(np.abs(result.project_lowering(range(4))), expected, atol=1e-14)
    # The matrix follows the requested state order.
    assert_allclose(
        np.abs(result.project_lowering([3, 1])),
        expected[np.ix_([3, 1], [3, 1])],
        atol=1e-14,
    )


def test_two_photon_lowering_is_sqrt_two_stronger_than_one_photon():
    result = diagonalize_resonator(np.zeros((1, 1)), np.zeros((1, 1), complex), 3.0, 3)
    assert_allclose(result.energies_ghz, [0, 3, 6])
    assert_allclose(
        np.abs(result.project_lowering(range(3))),
        [[0, 1, 0], [0, 0, np.sqrt(2)], [0, 0, 0]],
        atol=1e-14,
    )
