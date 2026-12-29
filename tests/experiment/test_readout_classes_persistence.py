"""Classified statistics keep their classes and misread tables in data.h5."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import load_v4, save_v4
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    RunRecord,
    RunSpec,
    load_run,
    save_run,
)
from zcu_tools.experiment.probe import compare_roundtrip
from zcu_tools.program.v2.read_axes import Classify, ProductSums

from tests._native_support import native_metadata


class SyntheticCfg(ConfigBase):
    """No experiment settings are needed to describe the counts."""


class PairStats(ProductSums):
    q1 = Classify("terminal", 0)
    q2 = Classify("terminal", 1)


@dataclass(frozen=True)
class PairResult(BaseResult):
    delays: Annotated[NDArray[np.float64], DataMeta("Delay", unit="us")]
    stats: Annotated[
        PairStats,
        DataMeta("Counts", dims=("Delay", "First class", "Second class"), unit="count"),
    ]


SPEC = RunSpec(
    result_type=PairResult,
    cfg_type=SyntheticCfg,
    tag="test/readout-classes",
)
LINEAR = ReadoutClasses(("g", "e"), np.array([[0.95, 0.05], [0.1, 0.9]]))
CIRCLE = ReadoutClasses(("g", "e", "other"), None)
CENTROID3 = ReadoutClasses(("g", "e", "f"), np.eye(3))


def record(*classes: ReadoutClasses) -> RunRecord[SyntheticCfg, PairResult]:
    shape = (4, *(len(item.labels) for item in classes))
    counts = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    counts[-1] = np.nan
    result = PairResult(np.arange(4.0), PairStats(counts, classes=classes))
    metadata = native_metadata(SPEC.tag).model_dump(mode="json")
    return RunRecord(SyntheticCfg(), result, metadata)


@pytest.mark.parametrize(
    "classes", [(LINEAR, CIRCLE), (CIRCLE, CENTROID3), (LINEAR, LINEAR)]
)
def test_counts_and_classes_survive_save_and_load(
    tmp_path: Path, classes: tuple[ReadoutClasses, ReadoutClasses]
) -> None:
    saved = record(*classes)
    path = tmp_path / "data.h5"
    save_run(saved, path, spec=SPEC)
    loaded = load_run(path, spec=SPEC)[0].result
    np.testing.assert_array_equal(loaded.stats.sums, saved.result.stats.sums)
    np.testing.assert_array_equal(loaded.delays, saved.result.delays)
    assert loaded.stats.classes == classes
    assert compare_roundtrip(saved.result, loaded, spec=SPEC)


def test_roundtrip_comparison_sees_changed_counts_and_classes() -> None:
    original = record(LINEAR, CIRCLE).result
    counts = original.stats.sums.copy()
    counts[0, 0, 0] += 1
    changed = PairStats(counts, classes=original.stats.classes)
    unlabeled = PairStats(
        original.stats.sums, classes=[ReadoutClasses(("g", "e"), None), CIRCLE]
    )
    assert not compare_roundtrip(original, replace(original, stats=changed), spec=SPEC)
    assert not compare_roundtrip(
        original, replace(original, stats=unlabeled), spec=SPEC
    )


@pytest.mark.parametrize("defect", ["missing", "duplicate"])
def test_load_rejects_counts_without_valid_class_labels(
    tmp_path: Path, defect: str
) -> None:
    path = tmp_path / "data.h5"
    save_run(record(LINEAR, CIRCLE), path, spec=SPEC)
    stored = load_v4(path)
    arrays = dict(stored.vars)
    name = "Counts.First class"
    if defect == "missing":
        del arrays[name]
    else:
        arrays[name] = replace(arrays[name], values=np.array(["g", "g"]))
    save_v4(path, replace(stored, vars=arrays), replace=True)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Counts.First class"):
        load_run(path, spec=SPEC)
    assert path.read_bytes() == before
