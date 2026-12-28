"""Public IQ classification and population probability contracts."""

import json

import numpy as np
import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError
from zcu_tools.analysis import singleshot
from zcu_tools.analysis.fitting.singleshot import transition_state_circle_probabilities
from zcu_tools.analysis.singleshot import (
    Centroid3Summary,
    GECalibration,
    analyze_centroid3_iq,
    analyze_centroid3_populations,
    analyze_reference_iq,
    calc_confusion_matrix,
    classify_rabi_iq,
    classify_reference_iq,
    classify_result,
    correct_joint_counts,
    correct_populations,
    measured_count_weights,
    raw_population_signal,
    summarize_centroid3,
)
from zcu_tools.cfg_model import Centroid3Classifier
from zcu_tools.gui.app.measure.summary import summarize_analysis
from zcu_tools.program.v2.modules.readout import classification_processor
from zcu_tools.utils.shot_classification import gaussian_region_probability


@pytest.mark.parametrize("theta", [0.0, np.pi, 0.7, 0.7 + np.pi])
def test_linear_calibration_replays_g_e_shots_and_corrects_preparation_mixing(
    theta: float,
) -> None:
    # The origin is exactly on the boundary in every frame and must remain g.
    axis = np.exp(-0.7j) if theta not in (0.0, np.pi) else 1 + 0j
    shots = np.array([[-1, 0, -1, 1, -1, -1, 1, -1], [1, 1, -1, 1, -1, 1, 1, -1]])
    signals = shots * axis
    calibration = GECalibration(
        g_center=-axis,
        e_center=axis,
        init_pops=np.array([[0.875, 0.125], [0.25, 0.75]]),
        sigma=0.1,
        theta=theta,
        threshold=0.0,
    )

    saved = singleshot.calibrate_linear((signals[0], signals[1]), calibration)
    restored = type(saved).model_validate_json(saved.model_dump_json())
    replay = classification_processor(restored)(
        np.stack([signals.real, signals.imag], axis=-1)
    )
    np.testing.assert_array_equal(replay[..., 1], shots == 1)
    assert saved.confusion_matrix is not None
    np.testing.assert_allclose(saved.confusion_matrix, [[0.825, 0.175], [0.225, 0.775]])


def test_ge_confusion_corrects_preparation_mixing_at_explicit_radius() -> None:
    calibration = GECalibration(
        g_center=-1 + 0j,
        e_center=1 + 0j,
        init_pops=np.array([[0.75, 0.25], [0.25, 0.75]]),
        sigma=0.1,
    )
    # Prepared rows have exactly the fitted mixing. Each physical state has
    # three accepted shots and one outside the selected radius.
    ground = np.array([-1, -1, -1, -2] * 3 + [1, 1, 1, 2], dtype=np.complex128)
    excited = np.array([-1, -1, -1, -2] + [1, 1, 1, 2] * 3, dtype=np.complex128)
    result = calc_confusion_matrix(
        (ground, excited), calibration, radius=0.25, consider_other=False
    )
    assert result.radius == 0.25
    np.testing.assert_allclose(
        result.matrix, [[0.75, 0, 0.25], [0, 0.75, 0.25], [0, 0, 1]], atol=1e-15
    )
    np.testing.assert_array_equal(
        result.init_matrix, [[0.75, 0.25, 0], [0.25, 0.75, 0], [0, 0, 1]]
    )
    assert result.g_classification == (0.5625, 0.1875, 0.25)
    assert result.e_classification == (0.1875, 0.5625, 0.25)
    assert np.isfinite(result.condition_number)


@pytest.mark.parametrize("consider_other", [False, True])
def test_ge_confusion_automatic_radius_retains_separated_clouds(
    consider_other: bool,
) -> None:
    calibration = GECalibration(
        g_center=-1 + 0j,
        e_center=1 + 0j,
        init_pops=np.eye(2),
        sigma=0.1,
    )
    ground = np.array([-1.5, -1, -0.5], dtype=np.complex128)
    excited = np.array([0.5, 1, 1.5], dtype=np.complex128)
    result = calc_confusion_matrix(
        (ground, excited), calibration, radius=None, consider_other=consider_other
    )
    assert 0.5 <= result.radius <= 2
    np.testing.assert_allclose(result.matrix, np.eye(3))
    assert result.g_classification == (1, 0, 0)
    assert result.e_classification == (0, 1, 0)
    assert result.condition_number == pytest.approx(1)


def test_circle_calibration_defaults_to_the_existing_ge_calibration() -> None:
    calibration = GECalibration(
        g_center=-1 + 0j, e_center=1 + 0j, init_pops=np.eye(2), sigma=0.1
    )
    shots = (
        np.array([-1.5, -1, -0.5], dtype=complex),
        np.array([0.5, 1, 1.5], dtype=complex),
    )
    existing = calc_confusion_matrix(
        shots, calibration, radius=None, consider_other=False
    )

    saved = singleshot.calibrate_circle(shots, calibration)
    assert saved.g_center == -1 and saved.e_center == 1
    assert saved.radius == existing.radius
    np.testing.assert_array_equal(saved.confusion_matrix, existing.matrix)


def test_centroid3_iq_analysis_preserves_scan_axes_and_unclipped_estimates() -> None:
    from zcu_tools.cfg_model import Centroid3Classifier

    calibration = Centroid3Classifier(
        g_center=0j,
        e_center=2 + 0j,
        f_center=4 + 0j,
        confusion_matrix=[[0.75, 0.25, 0], [0.25, 0.75, 0], [0, 0, 1]],
    )
    shots = np.array([[[0, 0, 0, 0], [0, 2, 4, 1]]], dtype=np.complex128)
    result = analyze_centroid3_iq(shots, calibration)
    np.testing.assert_allclose(result.raw_populations, [[[1, 0, 0], [0.5, 0.25, 0.25]]])
    np.testing.assert_allclose(
        result.corrected_populations, [[[1.5, -0.5, 0], [0.625, 0.125, 0.25]]]
    )
    np.testing.assert_allclose(result.confusion_matrix, calibration.confusion_matrix)
    assert result.condition_number == pytest.approx(2)
    assert result.minimum_singular_value == pytest.approx(0.5)


@pytest.mark.parametrize("scan_shape", [(), (2,), (2, 3)])
def test_centroid3_population_analysis_uses_saved_matrix_orientation(
    scan_shape: tuple[int, ...],
) -> None:
    calibration = Centroid3Classifier(
        g_center=0j,
        e_center=2 + 0j,
        f_center=4 + 0j,
        confusion_matrix=[[0.5, 0.5, 0], [0, 1, 0], [0, 0, 1]],
    )
    raw = np.broadcast_to([1.0, 0, 0], (*scan_shape, 3)).copy()
    result = analyze_centroid3_populations(raw, calibration)
    np.testing.assert_array_equal(result.raw_populations, raw)
    np.testing.assert_allclose(
        result.corrected_populations, np.broadcast_to([2, -1, 0], (*scan_shape, 3))
    )
    # Singular values of this triangular matrix are 1.144123, 1, 0.437016.
    assert result.condition_number == pytest.approx(2.618033988749895)
    assert result.minimum_singular_value == pytest.approx(0.43701602444882104)
    np.testing.assert_array_equal(result.confusion_matrix, calibration.confusion_matrix)
    np.testing.assert_array_equal(raw, np.broadcast_to([1, 0, 0], (*scan_shape, 3)))
    result.confusion_matrix[0, 0] = 99
    assert calibration.confusion_matrix[0][0] == 0.5


@pytest.mark.parametrize("iq_input", [False, True])
def test_centroid3_analysis_rejects_singular_saved_confusion(iq_input: bool) -> None:
    calibration = Centroid3Classifier(
        g_center=0j,
        e_center=2 + 0j,
        f_center=4 + 0j,
        confusion_matrix=[[1, 0, 0], [1, 0, 0], [0, 0, 1]],
    )
    if iq_input:
        with pytest.raises(np.linalg.LinAlgError):
            analyze_centroid3_iq(np.zeros((2, 4), dtype=np.complex128), calibration)
    else:
        with pytest.raises(np.linalg.LinAlgError):
            analyze_centroid3_populations(np.array([[1.0, 0, 0]]), calibration)


@pytest.mark.parametrize("raw", [np.array([1.0, 0]), np.array([np.nan, 0, 0])])
def test_centroid3_population_analysis_rejects_incomplete_fractions(raw) -> None:
    calibration = Centroid3Classifier(
        g_center=0j,
        e_center=2 + 0j,
        f_center=4 + 0j,
        confusion_matrix=np.eye(3).tolist(),
    )
    with pytest.raises(ValueError, match="Population"):
        analyze_centroid3_populations(raw, calibration)


@pytest.mark.parametrize("scan_shape", [(), (2,), (65, 3)])
def test_centroid3_analysis_summary_decodes_to_owner_arrays(
    scan_shape: tuple[int, ...],
) -> None:
    calibration = Centroid3Classifier(
        g_center=0j,
        e_center=2 + 0j,
        f_center=4 + 0j,
        confusion_matrix=[[0.75, 0.25, 0], [0.25, 0.75, 0], [0, 0, 1]],
    )
    result = analyze_centroid3_iq(
        np.zeros((*scan_shape, 4), dtype=np.complex128), calibration
    )
    compact = summarize_centroid3(result)
    summary = summarize_analysis(compact)
    decoded = TypeAdapter(Centroid3Summary).validate_python(summary.summary)

    assert isinstance(decoded.confusion_matrix, np.ndarray)
    assert decoded.confusion_matrix.dtype == np.float64
    np.testing.assert_array_equal(
        decoded.confusion_matrix, calibration.confusion_matrix
    )
    assert decoded.condition_number == pytest.approx(2)
    assert decoded.minimum_singular_value == pytest.approx(0.5)
    np.testing.assert_array_equal(compact.confusion_matrix, result.confusion_matrix)
    assert compact.condition_number == result.condition_number
    assert compact.minimum_singular_value == result.minimum_singular_value


def test_centroid3_summary_encodes_out_of_range_condition_as_json_null() -> None:
    calibration = Centroid3Classifier(
        g_center=0j,
        e_center=2 + 0j,
        f_center=4 + 0j,
        confusion_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1e-310]],
    )
    result = analyze_centroid3_populations(np.array([[1.0, 0.0, 0.0]]), calibration)
    compact = summarize_centroid3(result)
    payload = json.loads(
        json.dumps(
            {
                "condition_number": compact.condition_number,
                "minimum_singular_value": compact.minimum_singular_value,
            },
            allow_nan=False,
        )
    )

    assert payload == {"condition_number": None, "minimum_singular_value": 1e-310}
    np.testing.assert_array_equal(
        compact.confusion_matrix, calibration.confusion_matrix
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("confusion_matrix", [1, 0, 0]),
        ("confusion_matrix", [[1, 0, 0], [0, 1, 0]]),
        ("confusion_matrix", [[1, 0, 0], [0, "bad", 0], [0, 0, 1]]),
        ("confusion_matrix", [[1, 0, 0], [0, None, 0], [0, 0, 1]]),
    ],
)
def test_centroid3_summary_rejects_invalid_array_fields(
    field: str, value: JsonValue
) -> None:
    result = Centroid3Summary(
        confusion_matrix=np.eye(3),
        condition_number=1,
        minimum_singular_value=1,
    )
    summary = summarize_analysis(result).summary
    summary[field] = value
    with pytest.raises(ValidationError, match=field):
        TypeAdapter(Centroid3Summary).validate_python(summary)


def test_population_signal_and_readout_correction() -> None:
    populations = np.array([[0.3, 0.5, 0.2], [0.4, 0.4, 0.2]], dtype=np.float64)
    matrix = np.array([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 1.0]])
    measured = populations @ matrix
    np.testing.assert_allclose(correct_populations(measured, matrix), populations)
    assert correct_populations(populations, None) is populations
    other_adc = np.array([[[0.8, 0.1], [0.9, 0.0]]], dtype=np.float64)
    np.testing.assert_array_equal(
        raw_population_signal([populations[None, ...], other_adc]), populations
    )
    with pytest.raises(np.linalg.LinAlgError):
        correct_populations(populations, np.zeros((3, 3)))


def test_correction_can_preserve_unphysical_estimates_without_changing_default() -> (
    None
):
    matrix = np.array([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 1.0]])
    measured = np.array([[0.0, 1.0, 0.0]])
    np.testing.assert_allclose(
        correct_populations(measured, matrix, clip=False), [[-1 / 7, 8 / 7, 0]]
    )
    np.testing.assert_allclose(correct_populations(measured, matrix), [[0, 1, 0]])
    assert correct_populations(measured, None, clip=False) is measured


@pytest.mark.parametrize("clip", [True, False])
def test_saved_correction_falls_back_for_whole_batch_before_clipping(
    clip: bool, caplog: pytest.LogCaptureFixture
) -> None:
    classified = np.array([[0.5, 0.0, 0.5], [0.25, 0.75, 0.0]])
    matrix = np.diag([1.0, 1.0, 1e-310])

    corrected = correct_populations(
        classified, matrix, clip=clip, fallback_on_nonfinite=True
    )

    assert corrected is classified
    (warning,) = caplog.records
    assert "nonfinite" in warning.getMessage()
    assert "skipping correction" in warning.getMessage()


def test_saved_correction_keeps_finite_solutions_with_missing_points(
    caplog: pytest.LogCaptureFixture,
) -> None:
    classified = np.array([[0.25, 0.5, 0.25], [np.nan, np.nan, np.nan]])
    matrix = np.diag([1.0, 1.0, 1e-16])

    corrected = correct_populations(
        classified, matrix, clip=False, fallback_on_nonfinite=True
    )

    assert corrected is not classified
    np.testing.assert_allclose(corrected, [[0.25, 0.5, 2.5e15], [np.nan] * 3])
    assert not caplog.records


def test_joint_correction_undoes_each_axis_and_keeps_out_of_range_counts() -> None:
    first = np.array([[0.9, 0.1, 0], [0.2, 0.8, 0], [0, 0, 1.0]])
    second = np.array([[0.7, 0.2, 0.1], [0.1, 0.9, 0], [0, 0, 1.0]])
    true = np.array([[[50.0, 3, 1], [4, 20, 2], [1, 0, 5]], np.full((3, 3), np.nan)])
    measured = first.T @ true @ second

    corrected = correct_joint_counts(measured, (first, second))

    np.testing.assert_allclose(corrected, true, atol=1e-12)
    assert corrected[0].sum() == pytest.approx(measured[0].sum())
    # Shots can land in fewer wrong cells than the calibration expects.
    only_gg = np.zeros((3, 3))
    only_gg[0, 0] = 10
    estimate = correct_joint_counts(only_gg, (first, second))
    assert estimate[0, 0] > 10
    assert estimate[1, 0] < 0


@pytest.mark.parametrize("transform", [correct_joint_counts, measured_count_weights])
def test_joint_correction_rejects_more_reads_than_class_axes(transform) -> None:
    with pytest.raises(ValueError, match="class axes"):
        transform(np.ones((3, 3)), (np.eye(3),) * 3)


def test_measured_weights_read_a_corrected_sum_from_the_measured_counts() -> None:
    first = np.array([[0.9, 0.1, 0], [0.2, 0.8, 0], [0, 0, 1.0]])
    second = np.array([[0.7, 0.2, 0.1], [0.1, 0.9, 0], [0, 0, 1.0]])
    rng = np.random.default_rng(4)
    counts = rng.uniform(0, 20, (3, 3))
    weights = rng.uniform(-1, 1, (2, 3, 3))

    measured = measured_count_weights(weights, (first, second))

    np.testing.assert_allclose(
        (measured * counts).sum(axis=(-2, -1)),
        (weights * correct_joint_counts(counts, (first, second))).sum(axis=(-2, -1)),
    )


def test_reference_iq_uses_training_only_and_reports_heldout_label_fractions() -> None:
    training = np.array([0, 10, 10j])[:, None] + np.array([1, -1, 1j, -1j])
    evaluation = np.array([[0, 0, 0, 0], [10, 10, 10, 10], [10j, 10j, 10j, 0]])
    signals = np.concatenate((training, evaluation), axis=1)
    result = analyze_reference_iq(signals, np.array([0, 1, 2]))
    np.testing.assert_allclose(result.centroids, [0, 10, 10j])
    np.testing.assert_allclose(result.confusion_matrix, np.eye(3))
    np.testing.assert_allclose(
        result.raw_populations, [[1, 0, 0], [0, 1, 0], [0.25, 0, 0.75]]
    )
    np.testing.assert_allclose(result.corrected_populations, result.raw_populations)
    np.testing.assert_allclose(result.label_errors, [0, 0, 0.25])
    assert result.macro_error == pytest.approx(1 / 12)
    assert result.minimum_separation == pytest.approx(np.sqrt(150))
    assert result.condition_number == pytest.approx(1)
    assert result.minimum_singular_value == pytest.approx(1)
    assert result.training_shots == result.evaluation_shots == 4


@pytest.mark.parametrize(
    ("signals", "labels"),
    [
        (np.ones((2, 8), dtype=complex), np.array([0, 1])),
        (np.ones((3, 5), dtype=complex), np.array([0, 1, 2])),
        (np.ones((3, 8), dtype=complex), np.array([0, 0, 2])),
        (np.ones((3, 8), dtype=complex), np.array([0.0, 1.5, 2.0])),
        (np.full((3, 8), complex(np.nan, 0)), np.array([0, 1, 2])),
        (np.ones((3, 8), dtype=complex), np.array([0, 1, 2])),
        (np.repeat([[0j], [6 + 0j], [12j]], 8, axis=1), np.array([0, 1, 2])),
    ],
)
def test_reference_iq_rejects_invalid_or_unidentifiable_references(
    signals, labels
) -> None:
    with pytest.raises(ValueError, match="reference|Reference"):
        analyze_reference_iq(signals, labels)


def test_reference_iq_sorts_labels_and_keeps_odd_remainder_for_evaluation() -> None:
    signals = np.array([0, 10, 10j])[:, None] + np.array(
        [1, -1, 1j, -1j, 0, 0, 0, 0, 0]
    )
    result = analyze_reference_iq(signals[[2, 0, 1]], np.array([2, 0, 1]))
    np.testing.assert_allclose(result.centroids, [0, 10, 10j])
    np.testing.assert_allclose(result.raw_populations, np.eye(3))
    assert result.training_shots == 4
    assert result.evaluation_shots == 5


def test_reference_correction_uses_training_rows_without_clipping() -> None:
    offsets = np.array([1, -1, 1j, -1j, 1, -1, 1j, -1j])
    training = np.array([0, 10, 10j])[:, None] + offsets
    training[2, :2] = [1, -1]
    evaluation = np.repeat(np.array([0, 10, 10j])[:, None], 8, axis=1)
    result = analyze_reference_iq(
        np.concatenate((training, evaluation), axis=1), np.array([0, 1, 2])
    )
    np.testing.assert_allclose(
        result.confusion_matrix, [[1, 0, 0], [0, 1, 0], [0.25, 0, 0.75]]
    )
    np.testing.assert_allclose(
        result.corrected_populations, [[1, 0, 0], [0, 1, 0], [-1 / 3, 0, 4 / 3]]
    )


@pytest.mark.parametrize("f_axis", [1, 1j], ids=["rank-one", "anisotropic"])
def test_reference_separation_uses_shared_isotropic_sigma(f_axis: complex) -> None:
    centers = np.array([0, 6, 12j])
    offsets = np.array([1, 2, 2 * f_axis])[:, None] * np.array([-1, 1, -1, 1])
    training = centers[:, None] + offsets
    evaluation = np.repeat(centers[:, None], 4, axis=1)

    result = analyze_reference_iq(
        np.concatenate((training, evaluation), axis=1), np.array([0, 1, 2])
    )

    # Training residual sums of squares are 4, 16 and 16, each with 3 degrees
    # of freedom. The shared per-quadrature variance is 2; the closest pair is 6 apart.
    assert result.minimum_separation == pytest.approx(np.sqrt(18))
    np.testing.assert_array_equal(result.confusion_matrix, np.eye(3))
    np.testing.assert_array_equal(result.corrected_populations, np.eye(3))


def test_reference_diagnostics_do_not_depend_on_adc_unit_scale() -> None:
    signals = 1e-9 * (
        np.array([0, 10, 10j], dtype=np.complex128)[:, None]
        + np.array([1, -1, 1j, -1j, 0, 0, 0, 0], dtype=np.complex128)
    )
    result = analyze_reference_iq(signals, np.array([0, 1, 2]))
    assert result.minimum_separation == pytest.approx(np.sqrt(150))
    np.testing.assert_allclose(result.confusion_matrix, np.eye(3))


def test_reference_classifier_applies_fixed_centers_over_scan_axes() -> None:
    centers = np.array([0, 10, 10j], dtype=np.complex128)
    shots = np.array([[[0, 10, 10j, 5], [10j, 10j, 10j, 0]]], dtype=np.complex128)
    np.testing.assert_allclose(
        classify_reference_iq(shots, centers),
        [[[0.5, 0.25, 0.25], [0.25, 0, 0.75]]],
    )
    np.testing.assert_allclose(
        classify_reference_iq(shots[0, 0], centers), [0.5, 0.25, 0.25]
    )


@pytest.mark.parametrize(
    ("shots", "centers"),
    [
        (np.array(0j), np.array([0, 10, 10j])),
        (np.empty((2, 0), dtype=complex), np.array([0, 10, 10j])),
        (np.array([np.nan + 0j]), np.array([0, 10, 10j])),
        (np.array([0j]), np.array([0, 10])),
        (np.array([0j]), np.array([0, 0, 10j])),
        (np.array([0j]), np.array([0, np.inf, 10j])),
        (np.array([0j]), np.array([[0, 10, 10j]])),
    ],
)
def test_reference_classifier_rejects_incomplete_iq_or_invalid_centers(
    shots, centers
) -> None:
    with pytest.raises(ValueError, match="IQ|centroids"):
        classify_reference_iq(shots, centers)


def test_rabi_classification_reports_per_coordinate_fractions() -> None:
    signals = np.array([[-1, 1, 0], [-1, -1, 1]], dtype=np.complex128)
    np.testing.assert_allclose(
        classify_rabi_iq(signals, -1, 1, 0.5), [[1 / 3, 1 / 3], [2 / 3, 1 / 3]]
    )
    with pytest.raises(ValueError, match="shape"):
        classify_rabi_iq(signals[0], -1, 1, 0.5)


def test_boundaries_and_degenerate_centers() -> None:
    g, e, other = classify_result(np.array([-2, 0, 2], dtype=np.complex128), -1, 1, 1)
    assert other.all() and not g.any() and not e.any()
    with pytest.raises(ValueError, match="distinct"):
        classify_result(np.array([0j]), 0j, 0j, 1)


@pytest.mark.parametrize("radius", [0.7, 1.5, 2.0, 3.0])
def test_gaussian_regions_match_raw_shots(radius: float) -> None:
    rng = np.random.default_rng(42)
    sigma = 0.8
    shots = -1 + sigma * (rng.normal(size=250000) + 1j * rng.normal(size=250000))
    measured = [mask.mean() for mask in classify_result(shots, -1, 1, radius)]
    ground, excited = transition_state_circle_probabilities(
        -1, 1, sigma, 0.3, 0, radius
    )
    np.testing.assert_allclose(ground, measured, atol=0.004)
    np.testing.assert_allclose(excited, ground[[1, 0, 2]], atol=1e-10)
    assert np.all(ground >= 0)
    assert ground.sum() == pytest.approx(1)


def test_midpoint_other_mass_and_large_radius_limit() -> None:
    mass = gaussian_region_probability(np.array([1.0]), 0.5, 20, 2)
    assert mass[0] == pytest.approx(0.5, abs=1e-9)
    ground, _ = transition_state_circle_probabilities(-1, 1, 0.3, 0.2, 0.8, 2)
    assert ground.sum() == pytest.approx(1)
    assert np.all(ground >= 0)


def test_transition_regions_match_sampled_transition_distribution() -> None:
    from scipy.integrate import cumulative_trapezoid
    from zcu_tools.analysis.fitting.singleshot import calc_fc

    rng = np.random.default_rng(13)
    p_avg, length_ratio, sigma, radius = 0.3, 1.2, 0.6, 2.0
    grid = np.linspace(0, 1, 10001)
    rows = transition_state_circle_probabilities(
        -1, 1, sigma, p_avg, length_ratio, radius
    )
    for index, (start, direction, rate, back) in enumerate(
        [
            (-1, 2, p_avg * length_ratio, (1 - p_avg) * length_ratio),
            (1, -2, (1 - p_avg) * length_ratio, p_avg * length_ratio),
        ]
    ):
        density = calc_fc(grid, rate, back)
        cdf = cumulative_trapezoid(density, grid, initial=0)
        cdf /= cdf[-1]
        fractions = np.interp(rng.random(250000), cdf, grid)
        fractions[rng.random(250000) < np.exp(-rate)] = 0
        shots = (
            start
            + direction * fractions
            + sigma * (rng.normal(size=250000) + 1j * rng.normal(size=250000))
        )
        empirical = [mask.mean() for mask in classify_result(shots, -1, 1, radius)]
        np.testing.assert_allclose(rows[index], empirical, atol=0.004)
