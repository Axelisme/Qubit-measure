import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.readout_search import (
    CoarseLook,
    ReadoutSearch,
    ReadoutSearchResult,
    ReadoutSearchSpace,
    RoundOutcome,
    SearchRound,
)

SPACE = ReadoutSearchSpace((6998.0, 7002.0), (-0.05, -0.141), (0.5, 2.0), 2.0)
CURRENT = (7000.0, -0.1, 1.0)


def scores_at(
    points: NDArray[np.float64], peak: tuple[float, float, float] = CURRENT
) -> NDArray[np.float64]:
    freq, gain, length = points.T
    freq0, gain0, length0 = peak
    return (
        -(((freq - freq0) / 0.56) ** 2)
        - (np.log(gain / gain0) / 0.28) ** 2
        - np.log(length / length0) ** 2
    )


def make_search(*, max_iterations: int = 8) -> ReadoutSearch:
    return ReadoutSearch(
        SPACE, current=CURRENT, sigma=0.055, max_iterations=max_iterations
    )


def ask(search: ReadoutSearch) -> NDArray[np.float64]:
    points = search.next_points()
    assert points is not None
    return points


@pytest.mark.parametrize(
    ("mode", "layers"), [("current", 7), ("none", 9), ("wide", 34)]
)
def test_coarse_grid_has_gain_layers_in_length_frequency_gain_order(
    mode: str, layers: int
):
    space = (
        SPACE
        if mode != "wide"
        else ReadoutSearchSpace(SPACE.freq, (-0.01, -1.0), SPACE.length, SPACE.kappa)
    )
    search = ReadoutSearch(
        space,
        current=CURRENT if mode == "current" else None,
        sigma=0.055,
        max_iterations=8,
    )
    points = ask(search)

    assert points.shape == (9 * layers, 3)
    np.testing.assert_array_equal(ask(search), points)
    grid = points.reshape(3, 3, layers, 3)
    assert np.all(np.diff(grid[:, 0, 0, 2]) > 0.0)
    assert np.all(np.diff(grid[0, :, 0, 0]) > 0.0)
    for lengths in grid:
        assert np.ptp(lengths[..., 2]) == 0.0
        for frequencies in lengths:
            assert np.ptp(frequencies[:, 0]) == 0.0
            np.testing.assert_array_equal(frequencies[:, 1], grid[0, 0, :, 1])
            assert np.all(np.diff(np.abs(frequencies[:, 1])) > 0.0)
        np.testing.assert_array_equal(lengths[:, 0, 0], grid[0, :, 0, 0])
    np.testing.assert_allclose(grid[[0, 2], 0, 0, 2], space.length)
    np.testing.assert_allclose(grid[0, [0, 2], 0, 0], space.freq)
    if mode == "current":
        assert np.count_nonzero(np.all(np.isclose(grid[1, 1], CURRENT), axis=1)) == 1
    else:
        np.testing.assert_allclose(grid[0, 0, [0, -1], 1], space.gain)


def test_coarse_points_at_range_edges_use_the_supplied_physical_bounds():
    space = ReadoutSearchSpace(SPACE.freq, (0.01, 0.1), (0.01, 0.1), SPACE.kappa)
    search = ReadoutSearch(space, current=None, sigma=0.055, max_iterations=8)
    points = ask(search)
    np.testing.assert_array_equal(points[0], (6998.0, 0.01, 0.01))
    np.testing.assert_array_equal(points[-1], (7002.0, 0.1, 0.1))


@pytest.mark.parametrize("valid_window", [True, False])
def test_invalid_current_requires_a_valid_coarse_window(valid_window: bool):
    search = make_search()
    points = ask(search)
    scores = scores_at(points, peak=(7002.0, -0.1, 1.0))
    scores[np.all(np.isclose(points, CURRENT), axis=1)] = np.nan
    if not valid_window:
        scores[:] = -np.inf
    search.tell(scores)

    state = search.result
    assert state.coarse is not None and state.coarse.switched
    assert np.isnan(state.coarse.current_score)
    if valid_window:
        assert state.coarse.best_window is not None
        np.testing.assert_allclose(state.coarse.best_window, (7002.0, -0.1, 1.0))
        assert state.position == state.coarse.best_window
        assert not state.finished
    else:
        assert state.coarse.best_window is None
        assert np.isnan(state.coarse.best_window_mean)
        assert state.finished and state.endpoint is None and state.position is None
        assert search.next_points() is None


def finish(
    search: ReadoutSearch, peak: tuple[float, float, float]
) -> ReadoutSearchResult:
    while (points := search.next_points()) is not None:
        search.tell(scores_at(points, peak))
    return search.result


def test_quadratic_peak_in_range_finishes_at_a_local_model_maximum():
    peak = (7000.18, -0.103, 1.1)
    state = finish(make_search(), peak)

    assert state.endpoint is not None and state.endpoint == state.position
    assert state.finished and not state.iteration_capped
    assert len(state.rounds) >= 3
    final = state.rounds[-1]
    assert final.outcome == RoundOutcome.STOP
    error = np.abs(
        np.array(
            [
                state.endpoint[0] - peak[0],
                *np.log(np.array(state.endpoint[1:]) / peak[1:]),
            ]
        )
    )
    np.testing.assert_array_less(
        error, final.scale * np.array([0.28, 0.14, np.log(2.0)])
    )


def test_out_of_range_quadratic_peak_stops_at_frequency_upper_bound():
    state = finish(make_search(), (7002.4, -0.1, 1.0))

    assert state.endpoint is not None
    assert state.endpoint[0] == pytest.approx(SPACE.freq[1], rel=0, abs=1e-11)
    assert state.rounds[-1].outcome == RoundOutcome.STOP


def test_rejected_trial_restarts_from_old_point_at_half_the_trial_scale():
    search = make_search()
    peak = (7000.196, -0.1, 1.0)
    for _ in range(3):
        points = ask(search)
        # An unresolved narrow notch depresses the second model at the first model's trial point.
        search.tell(
            scores_at(points, peak) - np.exp(-(((points[:, 0] - peak[0]) / 0.02) ** 2))
        )

    trial, rejected = search.result.rounds
    assert trial.outcome == RoundOutcome.TRIAL
    assert rejected.outcome == RoundOutcome.REJECTED
    assert rejected.start == trial.model_max
    assert rejected.trial_ratio < 0.25
    assert search.result.position == trial.start
    assert not search.result.finished
    points = ask(search)
    assert np.ptp(points[:, 0]) == pytest.approx(0.28)


def test_iteration_cap_returns_the_last_model_maximum():
    state = finish(make_search(max_iterations=3), (7000.7, -0.1, 1.0))

    assert state.finished and state.iteration_capped
    assert len(state.rounds) == 3
    assert state.endpoint == state.rounds[-1].model_max


@pytest.mark.parametrize("rank_deficient", [False, True])
def test_first_failed_fit_restarts_from_best_window_then_stops_at_last_accepted_point(
    rank_deficient: bool,
):
    search = make_search()
    peak = (7000.0, -0.1 * np.exp(0.14), 1.0)
    search.tell(scores_at(ask(search), peak))
    coarse = search.result.coarse
    assert coarse is not None and coarse.best_window is not None and not coarse.switched

    scores = scores_at(ask(search), peak)
    # Ten points on just two length planes cannot identify the pure length curvature.
    scores[10 if rank_deficient else 9 :] = np.nan
    search.tell(scores)
    state = search.result
    assert not state.finished and state.position == coarse.best_window
    assert state.coarse == coarse
    assert state.rounds[0].outcome == RoundOutcome.TOO_FEW

    search.tell(scores_at(ask(search), peak))
    accepted = search.result.rounds[1]
    assert (
        accepted.start == coarse.best_window and accepted.outcome == RoundOutcome.REFINE
    )
    search.tell(np.full(len(ask(search)), np.nan))
    state = search.result
    assert state.rounds[-1].outcome == RoundOutcome.TOO_FEW
    assert state.finished and not state.iteration_capped
    assert state.endpoint == accepted.model_max


def test_unfit_round_after_trial_keeps_the_last_accepted_point():
    search = make_search()
    peak = (7000.7, -0.1, 1.0)
    search.tell(scores_at(ask(search), peak))
    search.tell(scores_at(ask(search), peak))
    trial = search.result.rounds[0]
    assert trial.outcome == RoundOutcome.TRIAL
    search.tell(np.full(len(ask(search)), np.nan))

    state = search.result
    assert state.finished
    assert state.rounds[1].outcome == RoundOutcome.TOO_FEW
    assert state.endpoint == trial.start


def test_coarse_rows_encode_the_window_and_the_no_window_case():
    coarse = CoarseLook((7000.5, -0.1, 1.2), -1.2, -2.0, True)
    expected = np.array([7000.5, -0.1, 1.2, -1.2, -2.0, 1.0])
    np.testing.assert_array_equal(coarse.as_row(), expected)
    assert CoarseLook.from_row(expected) == coarse
    unavailable = np.array([np.nan, np.nan, np.nan, np.nan, np.nan, 1.0])
    missing = CoarseLook.from_row(unavailable)
    assert missing.best_window is None
    np.testing.assert_array_equal(missing.as_row(), unavailable)


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        (RoundOutcome.TRIAL, 0),
        (RoundOutcome.SLOPE, 1),
        (RoundOutcome.REFINE, 2),
        (RoundOutcome.STOP, 3),
        (RoundOutcome.REJECTED, 4),
        (RoundOutcome.TOO_FEW, 5),
    ],
)
def test_round_rows_use_the_persisted_column_order_and_outcome_code(
    outcome: RoundOutcome, code: int
):
    coefficients = (
        np.full(10, np.nan)
        if outcome == RoundOutcome.TOO_FEW
        else np.arange(10, dtype=np.float64)
    )
    maximum = (
        (np.nan, np.nan, np.nan)
        if outcome in (RoundOutcome.REJECTED, RoundOutcome.TOO_FEW)
        else CURRENT
    )
    rise = np.nan if np.isnan(maximum[0]) else 0.25
    ratio = 0.1 if outcome == RoundOutcome.REJECTED else np.nan
    record = SearchRound(
        3,
        outcome,
        (7000.1, -0.12, 1.3),
        (7000.2, -0.11, 1.4),
        0.5,
        tuple(coefficients.tolist()),
        maximum,
        rise,
        ratio,
    )
    expected = np.array(
        [
            3,
            code,
            7000.1,
            -0.12,
            1.3,
            7000.2,
            -0.11,
            1.4,
            0.5,
            *coefficients,
            *maximum,
            rise,
            ratio,
        ]
    )
    np.testing.assert_array_equal(record.as_row(), expected)
    decoded = SearchRound.from_row(expected)
    assert decoded.outcome == outcome
    np.testing.assert_array_equal(decoded.as_row(), expected)


def test_predict_recovers_a_quadratic_with_cross_terms_at_physical_points():
    search = make_search()

    def model(points: NDArray[np.float64]) -> NDArray[np.float64]:
        freq, gain, length = points.T
        return (
            scores_at(points)
            + 0.7 * (freq - 7000.0) * np.log(length)
            + 0.5 * np.log(gain / -0.1) * np.log(length)
        )

    for _ in range(2):
        points = ask(search)
        search.tell(model(points))
    points = np.array([[7000.13, -0.104, 0.9], [6999.94, -0.12, 1.2]])
    np.testing.assert_allclose(
        search.result.rounds[0].predict(SPACE, points), model(points), atol=1e-10
    )


@pytest.mark.parametrize(
    ("freq", "gain", "length", "kappa", "message"),
    [
        ((7000.0, 7000.0), SPACE.gain, SPACE.length, 2.0, "Frequency"),
        ((0.0, np.inf), SPACE.gain, SPACE.length, 2.0, "Frequency"),
        (SPACE.freq, (0.0, 0.1), SPACE.length, 2.0, "Gain"),
        (SPACE.freq, (-0.05, 0.1), SPACE.length, 2.0, "Gain"),
        (SPACE.freq, (-0.2, -0.1), SPACE.length, 2.0, "Gain"),
        (SPACE.freq, (-0.2, -1.1), SPACE.length, 2.0, "Gain"),
        (SPACE.freq, SPACE.gain, (0.0, 1.0), 2.0, "Length"),
        (SPACE.freq, SPACE.gain, (1.0, 0.5), 2.0, "Length"),
        (SPACE.freq, SPACE.gain, SPACE.length, 0.0, "Kappa"),
    ],
)
def test_search_space_rejects_invalid_bounds(
    freq: tuple[float, float],
    gain: tuple[float, float],
    length: tuple[float, float],
    kappa: float,
    message: str,
):
    with pytest.raises(ValueError, match=message):
        ReadoutSearchSpace(freq, gain, length, kappa)


@pytest.mark.parametrize(
    ("sigma", "iterations", "message"),
    [(0.0, 8, "Sigma"), (np.inf, 8, "Sigma"), (0.055, 0, "Max iterations")],
)
def test_search_rejects_invalid_noise_or_iteration_budget(
    sigma: float, iterations: int, message: str
):
    with pytest.raises(ValueError, match=message):
        ReadoutSearch(SPACE, current=CURRENT, sigma=sigma, max_iterations=iterations)


def test_tell_requires_a_pending_batch_and_one_score_per_point():
    search = make_search()
    assert search.result.position is None
    with pytest.raises(RuntimeError, match="No batch"):
        search.tell(np.empty(0))
    points = ask(search)
    with pytest.raises(ValueError, match="one ln score per point"):
        search.tell(np.zeros(len(points) - 1))
    search.tell(np.full(len(points), np.nan))
    assert search.result.finished and search.next_points() is None
    with pytest.raises(RuntimeError, match="No batch"):
        search.tell(np.empty(0))


def test_predict_rejects_a_round_without_a_fit():
    search = make_search()
    search.tell(scores_at(ask(search)))
    points = ask(search)
    search.tell(np.full(len(points), np.nan))
    with pytest.raises(ValueError, match="no fitted model"):
        search.result.rounds[0].predict(SPACE, points)


def test_row_decoders_and_predict_reject_malformed_shape_or_outcome_code():
    with pytest.raises(ValueError, match="6 columns"):
        CoarseLook.from_row(np.zeros(5))
    with pytest.raises(ValueError, match="24 columns"):
        SearchRound.from_row(np.zeros(23))
    bad_code = np.zeros(24)
    bad_code[1] = 1.5
    with pytest.raises(ValueError, match="outcome code"):
        SearchRound.from_row(bad_code)
    fitted = finish(make_search(), CURRENT).rounds[0]
    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        fitted.predict(SPACE, np.zeros(3))
