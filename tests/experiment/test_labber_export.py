from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import (
    Axis,
    DataVariable,
    Variable,
    load_grouped_labber_data,
    load_labber_data,
)
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    RunSpec,
    prepare_run_data,
    save_labber,
)
from zcu_tools.experiment.records import RunRecord

from tests.experiment._grouped_layout_support import (
    assert_mixed_disk_values,
    mixed_record,
    mixed_spec,
)
from tests.experiment._optional_variables_support import (
    DiagnosticResult,
    diagnostic_record,
    diagnostic_spec,
)


class _GroupedCfg(ConfigBase):
    name: str = "grouped"


@dataclass(frozen=True)
class _GroupedResult(BaseResult):
    frequency: Annotated[
        NDArray[np.float64], DataMeta("freq", dims=("Iteration",), unit="MHz")
    ]
    gain: Annotated[
        NDArray[np.float64], DataMeta("gain", dims=("Iteration",), unit="a.u.")
    ]
    scores: Annotated[
        NDArray[np.float64], DataMeta("score", dims=("Iteration",), unit="a.u.")
    ]


@pytest.fixture
def grouped_spec() -> RunSpec[_GroupedResult, _GroupedCfg]:
    return RunSpec(result_type=_GroupedResult, cfg_type=_GroupedCfg, tag="test/grouped")


def test_labber_exports_typed_result(
    tmp_path: Path, grouped_spec: RunSpec[_GroupedResult, _GroupedCfg]
) -> None:
    params = np.array(
        [
            [6123.0, 0.1],
            [6124.0, 0.2],
            [6125.0, 0.3],
        ],
        dtype=np.float64,
    )
    scores = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    source = RunRecord(
        cfg=_GroupedCfg(name="roundtrip"),
        result=_GroupedResult(params[:, 0], params[:, 1], scores),
    )
    written = tmp_path / "grouped.hdf5"
    save_labber(source, written, comment="note", spec=grouped_spec)

    grouped = load_grouped_labber_data(
        str(written), required_variables=("freq", "gain", "score")
    )
    assert list(grouped.variables) == [
        DataVariable("freq"),
        DataVariable("gain"),
        DataVariable("score"),
    ]
    np.testing.assert_allclose(
        grouped.variables[DataVariable("freq")].z, params[:, 0] * 1e6
    )
    np.testing.assert_allclose(grouped.variables[DataVariable("gain")].z, params[:, 1])
    np.testing.assert_allclose(grouped.variables[DataVariable("score")].z, scores)


def test_grouped_save_keeps_explicit_source_and_refuses_overwrite(
    tmp_path: Path,
    grouped_spec: RunSpec[_GroupedResult, _GroupedCfg],
) -> None:
    first = RunRecord(
        cfg=_GroupedCfg(name="first"),
        result=_GroupedResult(
            frequency=np.array([6100.0]),
            gain=np.array([0.2]),
            scores=np.array([1.0]),
        ),
    )
    second = RunRecord(
        cfg=_GroupedCfg(name="second"),
        result=_GroupedResult(
            frequency=np.array([6200.0]),
            gain=np.array([0.3]),
            scores=np.array([2.0]),
        ),
    )
    second_path = tmp_path / "second.hdf5"
    first_path = tmp_path / "first.hdf5"
    save_labber(second, second_path, spec=grouped_spec)
    save_labber(first, first_path, spec=grouped_spec)

    with pytest.raises(FileExistsError):
        save_labber(second, first_path, spec=grouped_spec)

    grouped = load_grouped_labber_data(str(first_path))
    np.testing.assert_array_equal(
        grouped.variables[DataVariable("freq")].z, first.result.frequency * 1e6
    )
    np.testing.assert_array_equal(
        grouped.variables[DataVariable("gain")].z, first.result.gain
    )
    np.testing.assert_array_equal(
        grouped.variables[DataVariable("score")].z, first.result.scores
    )


@pytest.mark.parametrize(
    "independent", [True, False], ids=["independent", "default-common"]
)
def test_grouped_save_obeys_declared_layout_for_mixed_rank_variables(
    tmp_path: Path, independent: bool
) -> None:
    spec = mixed_spec(independent=independent)
    destination = tmp_path / "mixed.hdf5"
    source = mixed_record()
    if not independent:
        with pytest.raises(ValueError, match="common grid"):
            save_labber(source, destination, spec=spec)
        assert not destination.exists()
        return

    save_labber(source, destination, comment="mixed rank export", spec=spec)
    loaded = load_grouped_labber_data(
        str(destination), required_variables=("signals", "detunes")
    )
    assert_mixed_disk_values(loaded.variables)
    with pytest.raises(FileExistsError):
        save_labber(source, destination, spec=spec)


def test_labber_projection_cannot_also_select_declared_variables() -> None:
    with pytest.raises(ValueError, match="labber_variables.*labber_builder"):
        replace(
            diagnostic_spec(), labber_variables=("data",), labber_builder=lambda _: {}
        )


@pytest.mark.parametrize(
    "projection",
    [
        {},
        {"bad/name": Variable(np.ones(2), (Axis("X", "", np.arange(2)),), "")},
        {"curve": Variable(np.ones(2), (Axis("X", "", np.arange(3)),), "")},
        {"curve": Variable(np.ones(2), (), "")},
    ],
)
def test_invalid_derived_variables_fail_only_on_labber_export(
    projection: dict[str, Variable],
) -> None:
    spec = replace(diagnostic_spec(), labber_builder=lambda _: projection)
    source = diagnostic_record(present=True)
    prepared = prepare_run_data(source, spec=spec, comment="")
    with pytest.raises(ValueError, match="labber_builder|DataVariable|shape"):
        prepared.to_labber_container()
    assert set(prepared.container.vars) == {"Time", "data", "diagnostics"}


def test_derived_labber_curve_uses_memory_units_only_on_export(tmp_path: Path) -> None:
    source = diagnostic_record(present=True)

    def power(result: DiagnosticResult) -> dict[str, Variable]:
        time = Axis("Time", "s", result.points * 1e-6)
        return {"power": Variable(np.abs(result.signal) ** 2, (time,), "W")}

    spec = replace(diagnostic_spec(), labber_builder=power)
    prepared = prepare_run_data(source, spec=spec, comment="")
    curve = prepared.to_labber_container().vars["power"]
    np.testing.assert_allclose(curve.values, [5, 25])
    assert set(prepared.container.vars) == {"Time", "data", "diagnostics"}

    path = tmp_path / "power.hdf5"
    save_labber(source, path, spec=spec)
    saved = load_labber_data(str(path))
    assert saved.data.name == "power"
    np.testing.assert_allclose(saved.axes[0].values, [1e-6, 2e-6])
    np.testing.assert_allclose(saved.z, [5, 25])


def test_grouped_labber_projection_keeps_single_log_and_checks_all_variables(
    tmp_path: Path,
) -> None:
    source = diagnostic_record(present=True)
    spec = replace(diagnostic_spec(), labber_variables=("data",))

    path = tmp_path / "projection.hdf5"
    save_labber(source, path, spec=spec)
    exported = load_labber_data(str(path))
    assert exported.data.name == "data"
    assert [(axis.name, axis.unit) for axis in exported.axes] == [("Time", "s")]
    np.testing.assert_allclose(exported.axes[0].values, [1e-6, 2e-6])
    np.testing.assert_array_equal(exported.z, [1 + 2j, 3 - 4j])

    malformed = replace(
        source, result=replace(source.result, diagnostics=np.ones((3, 2)))
    )
    invalid_path = tmp_path / "malformed.hdf5"
    with pytest.raises(ValueError, match=r"dimension .Time.*diagnostics"):
        save_labber(malformed, invalid_path, spec=spec)
    assert not invalid_path.exists()


@pytest.mark.parametrize("present", [False, True])
def test_grouped_labber_defaults_to_every_present_variable(
    tmp_path: Path, *, present: bool
) -> None:
    spec = replace(diagnostic_spec(), labber_layout="independent")
    path = tmp_path / "default.hdf5"
    save_labber(diagnostic_record(present=present), path, spec=spec)
    saved = load_grouped_labber_data(str(path))
    names = ("data", "diagnostics") if present else ("data",)
    assert tuple(saved.variables) == names


def test_grouped_labber_selection_can_export_an_optional_variable_only(
    tmp_path: Path,
) -> None:
    spec = replace(diagnostic_spec(), labber_variables=("diagnostics",))
    path = tmp_path / "diagnostics.hdf5"
    save_labber(diagnostic_record(present=True), path, spec=spec)
    exported = load_labber_data(str(path))
    assert exported.data.name == "diagnostics"
    np.testing.assert_array_equal(exported.z, [[2.0, 10.0], [3.0, 16.0]])


def test_grouped_save_requires_cfg(
    tmp_path: Path, grouped_spec: RunSpec[_GroupedResult, _GroupedCfg]
) -> None:
    source: RunRecord[_GroupedCfg, _GroupedResult] = RunRecord(
        cfg=None,
        result=_GroupedResult(
            frequency=np.array([6100.0]),
            gain=np.array([0.2]),
            scores=np.array([1.0]),
        ),
    )
    destination = tmp_path / "missing-cfg.hdf5"
    with pytest.raises(ValueError, match="without configuration"):
        save_labber(source, destination, spec=grouped_spec)
    assert not destination.exists()
