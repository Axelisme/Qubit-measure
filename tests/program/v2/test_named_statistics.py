"""Same-shot product sums and their named array views."""

import numpy as np
import pytest
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.cfg_model import (
    Centroid3Classifier,
    CircleClassifier,
    LinearClassifier,
    ReadoutClassifier,
)
from zcu_tools.program.v2 import TimelineBuilder, read_axes
from zcu_tools.program.v2.modules import ConstWaveformCfg, PulseReadout

from tests.program._profiles import load_soccfg
from tests.program._shot_reduction import reduce_round

LINEAR = ReadoutClasses(("g", "e"), None)
CIRCLE = ReadoutClasses(("g", "e", "other"), None)


def build_reads(
    *labels: str, offset: float = 0.0, classifier: ReadoutClassifier | None = None
):
    soccfg = load_soccfg()
    soccfg["readouts"][0]["iq_offset"] = offset
    readout = PulseReadout.Cfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=100.0,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.1),
        ro_length=1.0,
        classifier=classifier,
    ).build("readout")
    builder = TimelineBuilder(soccfg)
    for label in labels:
        builder.emit(readout, tag=label)
        builder.timeline_inc(2.0)
    return builder.build()


@pytest.mark.parametrize(("order", "width"), [(2, 6), (3, 10)])
def test_single_iq_reducer_reports_feature_shape_and_column_order(order, width) -> None:
    prog = build_reads("main")
    reducer = read_axes.product_sums(prog, [read_axes.IQ("main", order=order)])
    shots = {0: np.array([[[[2.0, -3.0]], [[-1.0, 4.0]]]])}
    expected = [2, 1, 1, 5, -10, 25, 7, -8, 2, 37]
    assert reducer.feature_shape == (width,)
    np.testing.assert_array_equal(reduce_round(reducer, shots), [expected[:width]])


def test_dual_iq_axes_preserve_same_shot_cross_sum_across_rounds() -> None:
    iq = read_axes.IQ
    assert type(iq.I) is int and type(iq.Q) is int
    prog = build_reads("pre", "post")
    reducer = read_axes.product_sums(prog, [iq("pre", order=3), iq("post")])
    assert reducer.feature_shape == (10, 6)
    state = reducer.start(1)
    state = reducer.add(
        state, {0: np.array([[[[2.0, 3.0], [7.0, 4.0]]]])}, np.ones((1, 1), dtype=bool)
    )
    state = reducer.add(
        state,
        {0: np.array([[[[-4.0, 5.0], [2.0, -3.0]]]])},
        np.ones((1, 1), dtype=bool),
    )
    matrix = reducer.output(state)
    np.testing.assert_array_equal(matrix[..., iq.I, iq.Q], [20])
    np.testing.assert_array_equal(matrix[..., iq.I3, iq.ONE], [-56])
    np.testing.assert_array_equal(matrix[..., iq.ONE, iq.ONE], [2])


def test_product_sums_corrects_iq_and_keeps_existing_mask_restriction() -> None:
    class Corrected(read_axes.ProductSums):
        iq = read_axes.IQ("main", offset_corrected=True)

    prog = build_reads("main", offset=4.0)
    reducer = read_axes.product_sums(prog, Corrected.axes)
    raw = {0: np.array([[[[5.0, 6.0]], [[7.0, 2.0]]]])}
    data = reduce_round(reducer, raw)
    assert reducer.feature_shape == (6,)
    np.testing.assert_array_equal(data, [[2, 4, 0, 10, -4, 8]])
    np.testing.assert_array_equal(Corrected(data).iq.mean, [2 + 0j])
    with pytest.raises(ValueError, match="shot masks"):
        reducer.add(reducer.start(1), raw, np.array([[True, False]]))


def test_standalone_iq_moments_keep_zero_and_missing_counts_distinct() -> None:
    data = np.array(
        [
            [2, 1, 1, 5, -10, 25, 7, -8, 2, 37],
            [0] * 10,
            [np.nan] * 10,
        ],
        dtype=np.float64,
    ).reshape(1, 3, 10)
    iq = read_axes.IQStats(data)
    assert iq.sums is data
    assert iq.shape == (1, 3)
    assert iq.order == 3
    np.testing.assert_array_equal(iq.count, [[2, 0, np.nan]])
    np.testing.assert_array_equal(iq.mean, [[0.5 + 0.5j, np.nan, np.nan]])
    for actual, expected in (
        (iq.sum_i, 1),
        (iq.sum_q, 1),
        (iq.sum_i2, 5),
        (iq.sum_iq, -10),
        (iq.sum_q2, 25),
        (iq.sum_i3, 7),
        (iq.sum_i2q, -8),
        (iq.sum_iq2, 2),
        (iq.sum_q3, 37),
        (iq.moment1, [0.5, 0.5]),
        (iq.moment2, [[2.5, -5], [-5, 12.5]]),
        (iq.moment3, [[[3.5, -4], [-4, 1]], [[-4, 1], [1, 18.5]]]),
    ):
        np.testing.assert_array_equal(actual[0, 0], expected)
    for moment in (iq.moment1, iq.moment2, iq.moment3):
        assert np.isnan(moment[0, 1:]).all()


def test_iq_stats_rejects_invalid_width_and_unavailable_cubic_fields() -> None:
    with pytest.raises(ValueError, match="6 or 10"):
        read_axes.IQStats(np.zeros(7))
    iq = read_axes.IQStats(np.array([1, 2, -3, 4, -6, 9], dtype=np.float64))
    assert iq.order == 2
    assert iq.shape == ()
    np.testing.assert_array_equal(iq.mean, 2 - 3j)
    with pytest.raises(ValueError, match="third-order"):
        _ = iq.moment3
    with pytest.raises(ValueError, match="third-order"):
        _ = iq.sum_i3


def test_joint_read_views_use_same_shot_products_and_class_counts() -> None:
    class Heralded(read_axes.ProductSums):
        herald = read_axes.Classify("herald")
        pre = read_axes.IQ("pre", offset_corrected=False)
        post = read_axes.IQ("post", offset_corrected=False)

    prog = build_reads(
        "herald", "pre", "post", classifier=LinearClassifier(angle=0.0, threshold=0.0)
    )
    reducer = read_axes.product_sums(prog, Heralded.axes)
    assert reducer.feature_shape == (2, 6, 6)
    rounds = (
        np.array([[[[-1, 0], [2, 3], [7, 4]], [[1, 0], [9, 4], [8, 6]]]], dtype=float),
        np.array(
            [[[[-1, 0], [-4, 5], [2, -3]], [[-1, 0], [99, 99], [99, 99]]]], dtype=float
        ),
    )
    state = reducer.start(1)
    for shots, keep in zip(rounds, ([[True, True]], [[True, False]]), strict=True):
        state = reducer.add(state, {0: shots}, np.array(keep))
    data = reducer.output(state)

    def outer(pre: tuple[int, int], post: tuple[int, int]):
        i, q = pre
        j, r = post
        return np.outer((1, i, q, i * i, i * q, q * q), (1, j, r, j * j, j * r, r * r))

    np.testing.assert_array_equal(
        data, [[outer((2, 3), (7, 4)) + outer((-4, 5), (2, -3)), outer((9, 4), (8, 6))]]
    )
    stats = Heralded(data, classes=reducer.classes)
    ground, excited = stats.herald.g, stats.herald.e
    iq = read_axes.IQ
    assert stats.sums is data
    assert stats.shape == stats.pre.shape == stats.post.shape == (1, 2)
    assert stats.pre.sums.shape == (1, 2, 6)
    assert stats[ground].sums.shape == (1, 6, 6)
    assert (
        stats[ground].shape
        == stats.pre[ground].shape
        == stats.post[ground].shape
        == (1,)
    )
    np.testing.assert_array_equal(ground.count, [2])
    np.testing.assert_array_equal(excited.count, [1])
    np.testing.assert_array_equal(stats.pre.mean, [[-1 + 4j, 9 + 4j]])
    np.testing.assert_array_equal(stats.pre[ground].mean, [-1 + 4j])
    np.testing.assert_array_equal(stats.post[ground].mean, [4.5 + 0.5j])
    np.testing.assert_array_equal(stats.pre[excited].moment2, [[[81, 36], [36, 16]]])
    np.testing.assert_array_equal(stats.pre[ground].sum_iq, [-14])
    np.testing.assert_array_equal(stats[ground].sums[..., iq.I, iq.Q], [20])
    np.testing.assert_array_equal(stats[ground].pre.sums, stats.pre[ground].sums)
    with pytest.raises(ValueError, match="classification axis"):
        _ = stats[ground][ground]


def test_interleaved_class_axes_keep_their_order_until_selected() -> None:
    class Interleaved(read_axes.ProductSums):
        early = read_axes.Classify("early")
        iq = read_axes.IQ("main")
        late = read_axes.Classify("late")

    data = np.zeros((2, 6, 2))
    data[:, 0, :] = [[1, 2], [3, 0]]
    data[:, 1, :] = [[4, 10], [-6, 0]]
    stats = Interleaved(data, classes=[LINEAR, LINEAR])
    np.testing.assert_array_equal(stats.iq.sums.shape, (2, 2, 6))
    np.testing.assert_array_equal(stats.late.e.count, [2, 0])
    np.testing.assert_array_equal(stats.iq[stats.late.e].mean, [5 + 0j, np.nan])
    np.testing.assert_array_equal(stats[stats.early.e].iq.count, [3, 0])
    np.testing.assert_array_equal(stats.iq[stats.early.e][stats.late.g].mean, -2 + 0j)


class Pair(read_axes.ProductSums):
    """Two classified readouts of the same shot."""

    q1 = read_axes.Classify("first")
    q2 = read_axes.Classify("second")


PAIR_COUNTS = np.array(
    [[[400.0, 90.0, 10.0], [50.0, 440.0, 10.0]], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]
)


def test_reducer_reports_the_classes_of_each_classified_readout() -> None:
    matrix = [[0.95, 0.05], [0.1, 0.9]]

    class Mixed(read_axes.ProductSums):
        early = read_axes.Classify(
            "early",
            classifier=LinearClassifier(
                angle=0.0, threshold=0.0, confusion_matrix=matrix
            ),
        )
        iq = read_axes.IQ("main")
        late = read_axes.Classify(
            "late",
            classifier=CircleClassifier(g_center=0j, e_center=2 + 0j, radius=1.0),
        )

    reducer = read_axes.product_sums(build_reads("early", "main", "late"), Mixed.axes)
    assert reducer.feature_shape == (2, 6, 3)
    assert reducer.classes == (ReadoutClasses(("g", "e"), np.array(matrix)), CIRCLE)
    stats = Mixed(np.ones((4, 2, 6, 3)), classes=reducer.classes)
    assert stats.classes == reducer.classes
    assert stats[stats.early.e].classes == (CIRCLE,)


def test_third_class_is_named_by_the_readout_not_by_its_column() -> None:
    class Single(read_axes.ProductSums):
        state = read_axes.Classify("readout")

    classifier = Centroid3Classifier(
        g_center=-1 + 0j,
        e_center=0j,
        f_center=1 + 0j,
        confusion_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    reducer = read_axes.product_sums(
        build_reads("readout", classifier=classifier), Single.axes
    )
    shots = {0: np.array([[[[-1.0, 0.0]], [[1.0, 0.0]], [[1.1, 0.0]]]])}
    stats = Single(reduce_round(reducer, shots), classes=reducer.classes)
    np.testing.assert_array_equal(stats.state.g.count, [1])
    np.testing.assert_array_equal(stats.state.f.count, [2])
    with pytest.raises(ValueError, match=r"readout.*'other'.*g, e, f"):
        _ = stats.state.other


def test_conditions_on_several_readouts_are_given_together_in_any_order() -> None:
    stats = Pair(PAIR_COUNTS, classes=[LINEAR, CIRCLE])
    np.testing.assert_array_equal(stats[stats.q1.e, stats.q2.g].count, [50, 4])
    np.testing.assert_array_equal(stats[stats.q2.g, stats.q1.e].count, [50, 4])
    np.testing.assert_array_equal(stats[stats.q1.g].count, PAIR_COUNTS[:, 0])
    np.testing.assert_array_equal(stats.q2.other.count, [[10, 10], [3, 6]])
    np.testing.assert_array_equal(stats.count, PAIR_COUNTS)
    with pytest.raises(ValueError, match="already selected"):
        _ = stats[stats.q1.e, stats.q1.g]


def test_condition_from_other_data_selects_the_same_class_name() -> None:
    circle = Pair(PAIR_COUNTS, classes=[LINEAR, CIRCLE])
    three = ReadoutClasses(("g", "e", "f"), None)
    centroid = Pair(PAIR_COUNTS, classes=[LINEAR, three])
    np.testing.assert_array_equal(circle[centroid.q2.e].count, [[90, 440], [2, 5]])
    with pytest.raises(ValueError, match=r"second.*'other'.*g, e, f"):
        _ = centroid[circle.q2.other]


def test_statistics_reject_classes_that_do_not_describe_the_data() -> None:
    class Known(read_axes.ProductSums):
        herald = read_axes.Classify("herald")
        terminal = read_axes.IQ("terminal", order=3)

    with pytest.raises(ValueError, match="1 classified readout"):
        Known(np.zeros((2, 10)))
    with pytest.raises(ValueError, match=r"\(2, 10\).*\(3, 10\)"):
        Known(np.zeros((3, 10)), classes=[LINEAR])
    with pytest.raises(ValueError, match="10"):
        Known(np.zeros((2, 6)), classes=[LINEAR])
    with pytest.raises(ValueError, match="distinct"):
        ReadoutClasses(("g", "g"), None)
    with pytest.raises(ValueError, match=r"\(2, 2\)"):
        ReadoutClasses(("g", "e"), np.eye(3))
