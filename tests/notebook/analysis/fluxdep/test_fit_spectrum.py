import numpy as np
from zcu_tools.analysis.fluxdep.models import (
    TransitionDict,
    energy2transition,
    fit_model_energies,
)
from zcu_tools.analysis.fluxdep.search import SpectrumPoints
from zcu_tools.notebook.analysis.fluxdep import fit_spectrum


def test_fit_spectrum_recovers_parameters_despite_unmodeled_curves():
    expected = (3.6, 0.95, 0.57)
    start = (3.672, 0.931, 0.5757)
    transitions: TransitionDict = {"transitions": [(0, 1), (0, 2), (1, 2)]}
    fluxs = np.linspace(0.1, 0.5, 101)
    energies = fit_model_energies(expected, fluxs, [transitions])
    predicted, _ = energy2transition(energies, transitions)
    unmodeled = np.stack([5.4 + 0.8 * fluxs, 7.3 - 0.6 * fluxs], axis=1)
    observations = np.column_stack((predicted, unmodeled))
    all_fluxs = np.repeat(fluxs, observations.shape[1])
    all_freqs = observations.ravel()
    bounds = ((3.0, 4.0), (0.8, 1.2), (0.5, 0.7))

    points = SpectrumPoints(all_fluxs, all_freqs, 0.004, (0.0, 8.0))
    result = fit_spectrum([points], start, transitions, bounds)

    np.testing.assert_allclose(result, expected, rtol=0.002, atol=0)
