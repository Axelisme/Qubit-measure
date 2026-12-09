"""Analytic ladder checks with synthetic inputs, not circuit defaults."""

from inspect import signature
from math import sqrt

import numpy as np
import pytest

from tools._readout_fock_branch import dressed_ladders


def test_windowed_ladders_keep_absolute_photon_labels_and_matrix_elements():
    # A diagonal charge term displaces the oscillator. Away from the cutoff,
    # E(n) = E_parent + n*f - g**2/f and |<n|a|n+1>| = sqrt(n+1).
    energies = np.array([0.0, 2.3, 4.7, 8.1])
    coupling = np.diag(np.array([0, 0.025, 0, 0], dtype=np.complex128))

    assert "window_photons" in signature(dressed_ladders).parameters, (
        "dressed ladders cannot yet use overlapping photon windows"
    )
    ladders = dressed_ladders(energies, coupling, 1.0, 32, window_photons=12)

    assert ladders.energies_ghz[1, 17:19] == pytest.approx(
        [19.299375, 20.299375], abs=1e-8
    )
    assert ladders.transitions[1, 17:19] == pytest.approx([sqrt(18), sqrt(19)])
    assert 0.97 < ladders.overlap[1, 17] < 0.99


def test_partial_photon_span_matches_whole_windowed_ladder():
    energies = np.array([0.0, 2.3, 4.7, 8.1])
    coupling = np.diag(np.array([0, 0.025, 0, 0], dtype=np.complex128))
    whole = dressed_ladders(energies, coupling, 1.0, 32, window_photons=12)

    segment = dressed_ladders(
        energies, coupling, 1.0, 32, window_photons=12, photon_span=(9, 21)
    )

    np.testing.assert_allclose(segment.energies_ghz, whole.energies_ghz[:, 9:21])
    np.testing.assert_allclose(segment.overlap, whole.overlap[:, 9:21])
    np.testing.assert_allclose(segment.transitions, whole.transitions[:, 9:21])
