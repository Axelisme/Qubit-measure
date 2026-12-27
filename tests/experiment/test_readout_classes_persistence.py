"""Classified statistics keep their classes and misread tables in data.h5."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import JsonValue
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import load, save
from zcu_tools.experiment import (
    GroupedAxesSpec,
    GroupedLoadData,
    ReadoutClassesSpec,
    RunRecord,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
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
class PairResult:
    delays: NDArray[np.float64]
    stats: PairStats


def restore_pair(data: GroupedLoadData[SyntheticCfg]) -> PairResult:
    counts = data.variable("counts")
    classes = data.run_values.readout_classes("stats.classes")
    return PairResult(counts.axes[-1], PairStats(counts.z, classes=classes))


SPEC = GroupedAxesSpec(
    variables=(
        VariableSpec(
            variable="counts",
            axes=(
                VariableAxisSpec.generated_arange(label="Qubit2 class", unit=""),
                VariableAxisSpec.generated_arange(label="Qubit1 class", unit=""),
                VariableAxisSpec(
                    field_name="delays", label="Delay", unit="s", scale=1e-6
                ),
            ),
            z=VariableZSpec("stats.sums", label="Counts", unit="count"),
        ),
    ),
    run_values=(ReadoutClassesSpec(field_name="stats.classes"),),
    result_type=PairResult,
    cfg_type=SyntheticCfg,
    tag="test/readout-classes",
    result_builder=restore_pair,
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


def test_load_rejects_counts_without_their_classes(tmp_path: Path) -> None:
    path = tmp_path / "data.h5"
    save_run(record(LINEAR, CIRCLE), path, spec=replace(SPEC, run_values=()))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="readout_classes.*missing"):
        load_run(path, spec=SPEC)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"labels": ["g", "g"], "confusion": None}, "distinct"),
        ({"labels": ["g", "e"], "confusion": [[1.0, 0.0]]}, "shape"),
        ({"labels": ["g", "e"]}, "confusion"),
        ({"labels": ["g", 1], "confusion": None}, "labels"),
    ],
)
def test_load_rejects_malformed_classes(
    tmp_path: Path, entry: dict[str, JsonValue], message: str
) -> None:
    path = tmp_path / "data.h5"
    save_run(record(LINEAR, CIRCLE), path, spec=SPEC)
    stored = load(path)
    document = {"version": 1, "values": {"readout_classes": {"value": [entry, entry]}}}
    docs = {**stored.docs, "run_values": document}
    save(path, replace(stored, docs=docs), replace=True)
    with pytest.raises(ValueError, match=rf"(?s)readout_classes/value.*{message}"):
        load_run(path, spec=SPEC)
