"""Populations estimated from classified shot counts."""

import logging
from typing import Any

import numpy as np
import pytest
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.experiment.v2.utils.populations import (
    can_correct_readout,
    estimate_covariance,
    estimate_population,
)
from zcu_tools.program.v2.read_axes import Classify, ProductSums

LINEAR = ReadoutClasses(("g", "e"), np.array([[0.95, 0.05], [0.1, 0.9]]))
CIRCLE = ReadoutClasses(
    ("g", "e", "other"),
    np.array([[0.9, 0.03, 0.07], [0.05, 0.86, 0.09], [0.1, 0.1, 0.8]]),
)
CENTROID3 = ReadoutClasses(
    ("g", "e", "f"),
    np.array([[0.92, 0.05, 0.03], [0.06, 0.88, 0.06], [0.05, 0.1, 0.85]]),
)


class Single(ProductSums):
    state = Classify("readout")


class Pair(ProductSums):
    q1 = Classify("terminal", 0)
    q2 = Classify("terminal", 1)


def table(classes: ReadoutClasses) -> np.ndarray:
    assert classes.confusion is not None
    return classes.confusion


@pytest.mark.parametrize("classes", [LINEAR, CIRCLE, CENTROID3])
def test_correction_recovers_true_fractions_of_every_class(
    classes: ReadoutClasses,
) -> None:
    true = np.array([[0.7, 0.3, 0.0], [0.25, 0.6, 0.15]])[:, : len(classes.labels)]
    true = true / true.sum(axis=-1, keepdims=True)
    s = Single(4000 * true @ table(classes), classes=[classes])

    fractions, sem = estimate_population(s.state)
    np.testing.assert_allclose(fractions, true, atol=1e-12)
    assert sem.shape == true.shape
    excited, excited_sem = estimate_population(s.state.e)
    np.testing.assert_allclose(excited, true[:, 1], atol=1e-12)
    np.testing.assert_allclose(excited_sem, sem[:, 1], rtol=1e-12)
    measured, _ = estimate_population(s.state, correct=False)
    np.testing.assert_allclose(measured, true @ table(classes), atol=1e-12)


def test_class_fraction_and_error_without_scan_axes() -> None:
    s = Single(np.array([75.0, 25.0]), classes=[ReadoutClasses(("g", "e"), None)])
    value, sem = estimate_population(s.state.e)
    assert value.shape == sem.shape == ()
    np.testing.assert_allclose(value, 0.25)
    np.testing.assert_allclose(sem, np.sqrt(0.25 * 0.75 / 99))


def test_conditions_on_two_readouts_give_their_joint_fraction() -> None:
    true = np.array([[0.5, 0.1, 0.02], [0.08, 0.27, 0.03]])
    counts = 2000 * np.einsum("ab,ai,bj->ij", true, table(LINEAR), table(CIRCLE))
    s = Pair(counts[None], classes=[LINEAR, CIRCLE])
    np.testing.assert_allclose(estimate_population(s.q1.g, s.q2.e)[0], [0.1])
    np.testing.assert_allclose(estimate_population(s.q2.other)[0], [0.05])
    np.testing.assert_allclose(estimate_population(s.q1, s.q2)[0], true[None])
    np.testing.assert_allclose(estimate_population(s.q2, s.q1)[0], true.T[None])
    np.testing.assert_allclose(estimate_population(s.q1.e, s.q2)[0], true[None, 1])


@pytest.mark.parametrize("correct", [True, False])
def test_standard_error_matches_the_scatter_of_repeated_measurements(
    correct: bool,
) -> None:
    rng = np.random.default_rng(20261227)
    true = np.array([[0.5, 0.1, 0.02], [0.08, 0.27, 0.03]])
    chances = np.einsum("ab,ai,bj->ij", true, table(LINEAR), table(CIRCLE))
    draws = rng.multinomial(2000, chances.ravel(), size=20_000).reshape(-1, 2, 3)
    s = Pair(draws.astype(np.float64), classes=[LINEAR, CIRCLE])
    for where in ((s.q1.e,), (s.q1.g, s.q2.e), (s.q2.other,)):
        value, sem = estimate_population(*where, correct=correct)
        np.testing.assert_allclose(sem.mean(), value.std(), rtol=0.03)


@pytest.mark.parametrize("correct", [True, False])
def test_covariance_predicts_spread_of_a_population_difference(correct: bool) -> None:
    rng = np.random.default_rng(20261228)
    true = np.array([[0.5, 0.1, 0.02], [0.08, 0.27, 0.03]])
    measured = np.einsum("ab,ai,bj->ij", true, table(LINEAR), table(CIRCLE))
    draws = rng.multinomial(2000, measured.ravel(), size=10_000).reshape(-1, 2, 3)
    s = Pair(draws.astype(np.float64), classes=[LINEAR, CIRCLE])

    excited, excited_sem = estimate_population(s.q2.e, correct=correct)
    ground, ground_sem = estimate_population(s.q2.g, correct=correct)
    cov = estimate_covariance(s.q2.e, s.q2.g, correct=correct)
    sem = np.sqrt(excited_sem**2 + ground_sem**2 - 2 * cov)
    np.testing.assert_allclose(sem.mean(), (excited - ground).std(), rtol=0.03)


def test_covariance_with_whole_readouts_adds_a_labeled_axis_for_each() -> None:
    s = Pair(
        np.array([[[3.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]),
        classes=[LINEAR, CIRCLE],
    )
    expected = np.array([[[1, -1], [-1, 1], [0, 0]]]) / 16
    np.testing.assert_allclose(estimate_covariance(s.q2, s.q1, correct=False), expected)
    other = Pair(s.sums, classes=s.classes)
    with pytest.raises(ValueError, match="same data"):
        estimate_covariance(s.q2.e, other.q1.g)


def test_population_and_standard_error_include_three_different_readouts() -> None:
    class Triple(Pair):
        q3 = Classify("terminal", 2)

    true = np.zeros((2, 3, 3))
    true[0, 1, 2], true[1, 0, 1], true[1, 1, 2] = 0.2, 0.3, 0.5
    chances = np.einsum(
        "abc,ai,bj,ck->ijk", true, table(LINEAR), table(CIRCLE), table(CENTROID3)
    )
    rng = np.random.default_rng(20261229)
    draws = rng.multinomial(2000, chances.ravel(), size=10_000).reshape(-1, 2, 3, 3)
    s = Triple(draws.astype(np.float64), classes=[LINEAR, CIRCLE, CENTROID3])

    fraction, sem = estimate_population(s.q1.e, s.q2.e, s.q3.f)
    assert fraction.mean() == pytest.approx(0.5, abs=0.001)
    assert sem.mean() == pytest.approx(fraction.std(), rel=0.03)


def test_points_without_shots_are_nan() -> None:
    counts = np.array([[3.0, 1.0], [0.0, 0.0], [np.nan, np.nan]])
    s = Single(counts, classes=[ReadoutClasses(("g", "e"), None)])
    value, sem = estimate_population(s.state.e)
    np.testing.assert_array_equal(value, [0.25, np.nan, np.nan])
    np.testing.assert_array_equal(np.isfinite(sem), [True, False, False])


@pytest.mark.parametrize(
    ("confusion", "warnings"),
    [
        (None, 0),
        (np.array([[0.5, 0.5], [0.5, 0.5]]), 1),
        (np.array([[1e-320, 0.0], [0.0, 1.0]]), 1),
    ],
    ids=["missing", "singular", "nonfinite result"],
)
def test_unusable_table_keeps_the_measured_fractions(
    confusion: np.ndarray | None, warnings: int, caplog: pytest.LogCaptureFixture
) -> None:
    s = Pair(
        np.array([[[30.0, 10.0], [20.0, 40.0]]]),
        classes=[LINEAR, ReadoutClasses(("g", "e"), confusion)],
    )
    assert not can_correct_readout(s)
    with caplog.at_level(logging.WARNING):
        value, _ = estimate_population(s.q1.e)
    np.testing.assert_allclose(value, [0.6])
    assert len(caplog.records) == warnings
    with caplog.at_level(logging.WARNING):
        cov = estimate_covariance(s.q1.e, s.q1.g)
    np.testing.assert_allclose(cov, [-0.6 * 0.4 / 99])
    assert len(caplog.records) == 2 * warnings
    assert can_correct_readout(Pair(s.sums, classes=[LINEAR, LINEAR]))


def test_warns_for_a_singular_table_even_when_the_other_is_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    s = Pair(
        np.array([[30.0, 10.0], [20.0, 40.0]]),
        classes=[
            ReadoutClasses(("g", "e"), None),
            ReadoutClasses(("g", "e"), np.full((2, 2), 0.5)),
        ],
    )
    value, _ = estimate_population(s.q1.e)
    np.testing.assert_allclose(value, 0.6)
    assert len(caplog.records) == 1
    caplog.clear()
    estimate_covariance(s.q1.g, s.q1.e, correct=False)
    assert not caplog.records


def test_estimate_rejects_conditions_that_do_not_describe_one_data_set() -> None:
    counts = np.ones((1, 2, 3))
    s, other = (Pair(counts, classes=[LINEAR, CIRCLE]) for _ in range(2))
    with pytest.raises(ValueError, match="same data"):
        estimate_population(s.q1.e, other.q2.e)
    with pytest.raises(ValueError, match="more than once"):
        estimate_population(s.q1.e, s.q1.g)
    with pytest.raises(TypeError, match="at least one"):
        estimate_population()


@pytest.mark.parametrize("numbers", [0.7, np.array([0.7, 0.3])])
def test_estimate_rejects_numbers_in_place_of_conditions(numbers: Any) -> None:
    with pytest.raises(TypeError, match="s.q1.e"):
        estimate_population(numbers)


class Heralded(ProductSums):
    herald = Classify("first")
    final = Classify("last")


def test_one_qubit_groups_corrected_counts_before_normalizing() -> None:
    # I has 3 times as many shots as X. Start g collects I/g and X/e.
    truth = np.array([[[72, 18], [6, 24]], [[3, 7], [12, 18]]])
    measured = np.einsum("mht,hi,tj->mij", truth, table(LINEAR), table(LINEAR))
    s = Heralded(measured, classes=[LINEAR, LINEAR])
    values, sem = estimate_population(s.final, start=[(s.herald, s.final)])
    np.testing.assert_allclose(values, [[0.7, 0.3], [0.225, 0.775]])
    assert np.all(sem > 0)


class HeraldedPair(ProductSums):
    h1 = Classify("first", 0)
    h2 = Classify("first", 1)
    q1 = Classify("last", 0)
    q2 = Classify("last", 1)


def test_mixed_heralds_recover_contrast_and_its_sampling_error() -> None:
    rng = np.random.default_rng(42)
    classes = [LINEAR, CENTROID3] * 2
    excited = np.array([0.2, 0.35, 0.6, 0.75])
    draws = []
    for mask in range(4):
        truth = np.zeros((2, 3, 2, 3))
        for state, probability in enumerate(excited):
            # Terminal f counts in the total but contributes zero to e - g.
            i, j = divmod(state ^ mask, 2)
            truth[i, j, 0] = [0.9 - probability, probability, 0.1]
        truth[:, 2, 1, 0] = 1  # Herald f must not enter any state.
        measured = np.einsum(
            "abcd,ai,bj,ck,dl->ijkl", truth / 6, *(table(c) for c in classes)
        )
        draws.append(rng.multinomial(6000, measured.ravel(), size=2000))
    counts = np.stack(draws, axis=1).reshape(-1, 4, 2, 3, 2, 3)
    s = HeraldedPair(counts.astype(np.float64), classes=classes)
    start = [(s.h1, s.q1), (s.h2, s.q2)]
    values, sem = estimate_population(s.q2, start=start)
    cov = estimate_covariance(s.q2, s.q2, start=start)
    contrast = values[..., 1] - values[..., 0]
    error = np.sqrt(sem[..., 1] ** 2 + sem[..., 0] ** 2 - 2 * cov[..., 1, 0])
    np.testing.assert_allclose(contrast.mean(axis=0), 2 * excited - 0.9, atol=0.003)
    np.testing.assert_allclose(contrast.std(axis=0), error.mean(axis=0), rtol=0.06)


def test_start_needs_every_pair_and_only_terminal_conditions() -> None:
    s = HeraldedPair(np.ones((4, 2, 2, 2, 2)), classes=[LINEAR] * 4)
    pairs = [(s.h1, s.q1), (s.h2, s.q2)]
    with pytest.raises(ValueError, match="herald"):
        estimate_population(s.h1.g, start=pairs)
    with pytest.raises(ValueError, match="every"):
        estimate_covariance(s.q1.e, s.q2.e, start=pairs[:1])
    with pytest.raises(ValueError, match="order"):
        estimate_population(s.q2.g, start=pairs[::-1])
    one = Heralded(np.ones((3, 2, 2)), classes=[LINEAR] * 2)
    with pytest.raises(ValueError, match="mask"):
        estimate_population(one.final.e, start=[(one.herald, one.final)])
