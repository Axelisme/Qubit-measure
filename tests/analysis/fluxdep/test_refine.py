import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.fluxdep import search
from zcu_tools.analysis.fluxdep.models import (
    TransitionDict,
    energy2transition,
    fit_model_energies,
)

_PARAMS = (3.6, 0.95, 0.57)
_BOUNDS = search.ParamBounds((3.0, 4.0), (0.8, 1.2), (0.5, 0.7))
_TRANSITIONS: TransitionDict = {"transitions": [(0, 1)]}


def _model_points(fluxs: NDArray[np.float64]) -> NDArray[np.float64]:
    energies = fit_model_energies(_PARAMS, fluxs, [_TRANSITIONS])
    lines, _ = energy2transition(energies, _TRANSITIONS)
    return lines[:, 0]


def test_fewer_than_ten_explained_points_leave_initial_params_unchanged():
    fluxs = np.linspace(0.18, 0.3, 9)
    points = search.SpectrumPoints(
        fluxs, _model_points(fluxs) + 0.012, 0.015, (0.0, 8.0)
    )

    fit = search.refine_params([points], _PARAMS, _TRANSITIONS, _BOUNDS)

    assert fit.score > 0.0
    assert fit.params == _PARAMS


def test_a_lone_coincidence_gives_no_net_score():
    fluxs = np.linspace(0.18, 0.3, 24)
    observed = _model_points(fluxs)
    observed[1:] += 0.7
    points = search.SpectrumPoints(
        fluxs, observed, float(fluxs[1] - fluxs[0]), (0.0, 8.0)
    )

    fit = search.refine_params([points], _PARAMS, _TRANSITIONS, _BOUNDS)

    assert fit.score == 0.0
    assert fit.params == _PARAMS


def test_crossing_in_the_wrong_direction_gives_no_net_score():
    fluxs = np.linspace(0.248, 0.252, 41)
    observed = 2 * _model_points(np.array([0.25]))[0] - _model_points(fluxs)
    points = search.SpectrumPoints(fluxs, observed, 0.0001, (0.0, 8.0))

    fit = search.refine_params([points], _PARAMS, _TRANSITIONS, _BOUNDS)

    assert fit.score == 0.0
    assert fit.params == _PARAMS


def test_dense_and_sparse_traces_cover_nearly_the_same_flux():
    scores = []
    for traces in (51, 201):
        fluxs = np.linspace(0.18, 0.3, traces)
        points = search.SpectrumPoints(
            fluxs, _model_points(fluxs), float(fluxs[1] - fluxs[0]), (0.0, 8.0)
        )
        scores.append(
            search.refine_params([points], _PARAMS, _TRANSITIONS, _BOUNDS).score
        )
    assert scores[0] > 0.1
    assert scores[0] == pytest.approx(scores[1], rel=0.05)


def test_cancellation_during_refinement_does_not_return_a_partial_fit():
    fluxs = np.linspace(0.18, 0.3, 31)
    points = search.SpectrumPoints(
        fluxs, _model_points(fluxs) + 0.01, 0.004, (0.0, 8.0)
    )
    checks = 0

    def cancel_requested() -> bool:
        nonlocal checks
        checks += 1
        return checks > 2

    with pytest.raises(search.SearchCancelled):
        search.refine_params(
            [points], _PARAMS, _TRANSITIONS, _BOUNDS, cancel_requested=cancel_requested
        )


def test_keyboard_interrupt_propagates_from_refinement():
    fluxs = np.linspace(0.18, 0.3, 11)
    points = search.SpectrumPoints(fluxs, _model_points(fluxs), 0.012, (0.0, 8.0))

    def interrupt() -> bool:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        search.refine_params(
            [points], _PARAMS, _TRANSITIONS, _BOUNDS, cancel_requested=interrupt
        )
