from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Self

import numpy as np
import pytest
import zcu_tools.experiment as experiment
from numpy.testing import assert_array_equal
from numpy.typing import NDArray
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.datafile import DataArray
from zcu_tools.program.v2.read_axes import IQ, Classify, ProductSums


class SingleIQ(ProductSums):
    iq = IQ("pulse", tone=0, order=3)


class DualIQ(ProductSums):
    first = IQ("r1")
    second = IQ("r2")


class JointCounts(ProductSums):
    first = Classify("r1")
    second = Classify("r2")


class Mixed(ProductSums):
    pre = IQ("pre")
    state = Classify("herald")
    post = IQ("post", order=3)


def test_partial_custom_result_uses_the_same_save_and_load() -> None:
    meta = experiment.DataMeta("Totals", dims=("Time",))

    @dataclass
    class Result(experiment.BaseResult):
        times: Annotated[NDArray[np.float64], experiment.DataMeta("Time", unit="us")]
        stats: SingleIQ

        def save(self) -> dict[str, DataArray]:
            return {
                **super().save(),
                **experiment.encode_product_sums(self.stats, meta),
            }

        @classmethod
        def load(
            cls, data: Mapping[str, DataArray], /, **custom_fields: object
        ) -> Self:
            stats = experiment.decode_product_sums(data, SingleIQ, meta)
            return super().load(data, stats=stats, **custom_fields)

    totals = np.array([[2, 6, 8, 18, 24, 32, 54, 72, 96, 128]], dtype=float)
    data = Result(np.array([1.0]), SingleIQ(totals)).save()
    assert data["Time"].unit == "s"
    assert data["Totals"].attrs["readouts"] == ("pulse (tone 0)",)
    assert tuple(data["Totals.Moment"].values.tolist()) == (
        "1",
        "I",
        "Q",
        "I²",
        "IQ",
        "Q²",
        "I³",
        "I²Q",
        "IQ²",
        "Q³",
    )
    restored = Result.load(data)
    assert_array_equal(restored.times, [1.0])
    assert_array_equal(restored.stats.iq.mean, [3.0 + 4.0j])


def test_validate_checks_the_full_stats_view_and_shared_scan_length() -> None:
    @dataclass
    class Result(experiment.BaseResult):
        times: Annotated[NDArray[np.float64], experiment.DataMeta("Time")]
        stats: Annotated[Mixed, experiment.DataMeta("Totals", dims=("Time", "Class"))]

    stats = Mixed(np.zeros((3, 6, 2, 10)), classes=(ReadoutClasses(("g", "e"), None),))
    Result(np.zeros(3), stats).validate()
    with pytest.raises(ValueError, match="dimension 'Time'"):
        Result(np.zeros(2), stats).validate()
    with pytest.raises(ValueError, match="conditioned"):
        Result(np.zeros(3), stats[stats.state.g]).validate()


def test_fixed_branch_count_applies_to_logical_axes_not_iq_columns() -> None:
    meta = experiment.DataMeta("Sums", dims=("Gain", experiment.Dim("Branch", size=8)))

    @dataclass
    class Result(experiment.BaseResult):
        stats: Annotated[DualIQ, meta]

    good = Result(DualIQ(np.full((1, 8, 6, 6), np.nan)))
    saved = good.save()
    assert saved["Sums"].dims == ("Gain", "Branch", "Sums.Moment", "Sums.Moment")
    assert "labels.Branch" not in saved["Sums"].attrs
    assert Result.load(saved).stats.shape == (1, 8)

    short = DualIQ(np.zeros((1, 7, 6, 6)))
    invalid = Result(short)
    with pytest.raises(ValueError, match="Branch"):
        invalid.validate()
    with pytest.raises(ValueError, match="Branch"):
        invalid.save()
    with pytest.raises(ValueError, match="Branch"):
        experiment.encode_product_sums(short, meta)
    saved["Sums"] = DataArray(short.sums, dims=saved["Sums"].dims)
    with pytest.raises(ValueError, match="Branch"):
        experiment.decode_product_sums(saved, DualIQ, meta)
    with pytest.raises(ValueError, match="Branch"):
        Result.load(saved)


def test_automatic_dual_iq_load_uses_dims_not_readout_description() -> None:
    @dataclass
    class Result(experiment.BaseResult):
        stats: Annotated[
            DualIQ, experiment.DataMeta("IQ sums", dims=("Gain", "Branch"))
        ]

    totals = np.zeros((1, 2, 6, 6))
    totals[0, 1, IQ.I, IQ.Q] = 12
    totals[0, 1, IQ.Q, IQ.I] = 21
    data = Result(DualIQ(totals)).save()
    assert data["IQ sums"].dims == (
        "Gain",
        "Branch",
        "IQ sums.Moment",
        "IQ sums.Moment",
    )
    assert tuple(data["IQ sums.Moment"].values.tolist()) == (
        "1",
        "I",
        "Q",
        "I²",
        "IQ",
        "Q²",
    )
    assert data["IQ sums"].attrs["readouts"] == ("r1", "r2")
    data["IQ sums"] = DataArray(
        totals, dims=data["IQ sums"].dims, attrs={"readouts": ("r2", "r1")}
    )
    restored = Result.load(data)
    assert restored.stats.sums[0, 1, IQ.I, IQ.Q] == 12
    assert restored.stats.sums[0, 1, IQ.Q, IQ.I] == 21
    data["IQ sums.Moment"] = DataArray(["1", "Q", "I", "I²", "IQ", "Q²"])
    with pytest.raises(ValueError, match="/vars/IQ sums.Moment.*feature"):
        Result.load(data)


def test_optional_stats_share_fixed_labels_with_the_main_field() -> None:
    meta = experiment.DataMeta(
        "Totals", dims=("Time", experiment.Dim("Prepared", labels=("g", "e")))
    )

    @dataclass
    class Result(experiment.BaseResult):
        confirm: Annotated[
            DualIQ | None, experiment.DataMeta("Check", dims=("Prepared",))
        ]
        main: Annotated[DualIQ, meta]

    stats = DualIQ(np.zeros((3, 2, 6, 6)))
    confirm = DualIQ(stats.sums[0])
    data = Result(confirm, stats).save()
    for key in ("Totals", "Check"):
        assert data[key].attrs["labels.Prepared"] == ("g", "e")
        assert data[key].attrs["readouts"] == ("r1", "r2")
    assert Result.load(Result(None, stats).save()).confirm is None
    for key in ("Totals", "Check"):
        bad = DataArray(
            data[key].values, dims=data[key].dims, attrs={"labels.Prepared": ("e", "g")}
        )
        with pytest.raises(ValueError, match="Prepared"):
            Result.load({**data, key: bad})
    assert (
        experiment.encode_product_sums(stats, meta)["Totals"].attrs
        == data["Totals"].attrs
    )


def test_run_classes_do_not_inherit_fixed_labels_for_a_local_name() -> None:
    @dataclass
    class Result(experiment.BaseResult):
        prepared: Annotated[
            NDArray[np.float64],
            experiment.DataMeta(
                "Pulse", dims=(experiment.Dim("State", labels=("g", "e")),)
            ),
        ]
        counts: Annotated[Mixed, experiment.DataMeta("Counts", dims=("State",))]

    classes = ReadoutClasses(("g", "e", "Other"), None)
    counts = Mixed(np.zeros((6, 3, 10)), classes=(classes,))
    data = Result(np.zeros(2), counts).save()
    assert "labels.State" not in data["Counts"].attrs
    assert Result.load(data).counts.classes == (classes,)


def test_joint_counts_store_ordered_labels_and_read_errors() -> None:
    @dataclass
    class Result(experiment.BaseResult):
        stats: Annotated[
            JointCounts,
            experiment.DataMeta(
                "Counts", dims=("Time", "First class", "Second class"), unit="count"
            ),
        ]

    errors = np.array([[0.9, 0.1], [0.2, 0.8]])
    totals = np.array([[[0.0, 0.0, 3.0], [1.0, 2.0, 4.0]], np.full((2, 3), np.nan)])
    classes = (
        ReadoutClasses(("e", "g"), errors),
        ReadoutClasses(("g", "e", "other"), None),
    )
    data = Result(JointCounts(totals, classes=classes)).save()
    assert data["Counts"].dims == ("Time", "Counts.First class", "Counts.Second class")
    assert data["Counts"].unit == "count"
    assert data["Counts.First class"].values.tolist() == ["e", "g"]
    table = "Counts.First class.Confusion matrix"
    assert data[table].dims == ("Counts.First class", "Counts.First class")
    assert data[table].attrs["axis_roles"] == ("True class", "Predicted class")
    data[table] = DataArray(errors, dims=("Counts.First class", "Counts.First class"))
    restored = Result.load(data)
    assert restored.stats.classes == classes
    assert_array_equal(
        restored.stats[restored.stats.first.e, restored.stats.second.g].count,
        [0.0, np.nan],
    )
    data[table] = DataArray(
        errors, dims=("Counts.First class", "Counts.First class"), unit="count"
    )
    with pytest.raises(ValueError, match=f"/vars/{table}.*unit"):
        Result.load(data)


def test_optional_stats_rejects_orphaned_feature_coordinates() -> None:
    @dataclass
    class Result(experiment.BaseResult):
        stats: Annotated[DualIQ | None, experiment.DataMeta("IQ sums", dims=())]

    assert Result.load(Result(None).save()).stats is None
    data = Result(DualIQ(np.zeros((6, 6)))).save()
    del data["IQ sums"]
    with pytest.raises(ValueError, match="/vars/IQ sums.*missing"):
        Result.load(data)


def test_mixed_axes_keep_declaration_order_and_distinct_feature_designs() -> None:
    meta = experiment.DataMeta("Totals", dims=("Time", "Readout class"))
    stats = Mixed(np.zeros((3, 6, 2, 10)), classes=(ReadoutClasses(("g", "e"), None),))
    data = experiment.encode_product_sums(stats, meta)
    dims = data["Totals"].dims
    assert dims is not None
    assert dims[:3] == ("Time", "Totals.Moment", "Totals.Readout class")
    assert dims[3] != dims[1]
    assert data[dims[3]].values.tolist()[-1] == "Q³"
    assert experiment.decode_product_sums(data, Mixed, meta).shape == (3, 2)
