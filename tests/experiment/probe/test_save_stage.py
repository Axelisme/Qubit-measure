"""Save-stage contracts from independently constructed typed records."""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import Field
from zcu_tools.analysis.readout_classes import ReadoutClasses
from zcu_tools.experiment import (
    AxesSpec,
    Axis,
    BaseResult,
    DataMeta,
    RunSpec,
    RunValueSpec,
    ZSpec,
    native_persistence,
    probe,
)
from zcu_tools.experiment.native_persistence import load_run_with_metadata
from zcu_tools.experiment.records import RunRecord
from zcu_tools.program.v2.read_axes import Classify, ProductSums

from tests._native_support import native_metadata
from tests.experiment._optional_variables_support import (
    diagnostic_record,
    diagnostic_spec,
)
from tests.experiment._saving_support import SavingCfg, SavingCore, SavingResult


def test_named_save_compares_totals_and_their_class_order(tmp_path: Path) -> None:
    class Counts(ProductSums):
        state = Classify("readout")

    @dataclass
    class Result(BaseResult):
        times: Annotated[NDArray[np.float64], DataMeta("Time", unit="us")]
        stats: Annotated[Counts, DataMeta("Counts", dims=("Time", "Class"))]

    spec = RunSpec(tag="counts", result_type=Result, cfg_type=SavingCfg)
    totals = np.array([[1.0, 3.0], [np.nan, np.nan]])
    stats = Counts(totals, classes=(ReadoutClasses(("e", "g"), None),))
    source = RunRecord(
        SavingCfg(),
        Result(np.array([0.1, 123.4]), stats),
        native_metadata(spec.tag).model_dump(mode="json"),
    )
    saved = probe.save_stage(source, spec, tmp_path)
    assert saved.roundtrip_equal
    swapped = Counts(totals, classes=(ReadoutClasses(("g", "e"), None),))
    assert not probe.compare_roundtrip(
        source.result, replace(saved.record.result, stats=swapped), spec=spec
    )


def test_save_returns_restored_record_and_native_roundtrip_without_run(tmp_path: Path):
    result = SavingResult(
        frequency=np.array([1000.123456789, 1001.987654321]),
        signal=np.array([2 + 4j, 6 - 8j]),
    )
    spec = SavingCore.AXES_SPEC
    record = RunRecord(
        SavingCfg(gain=2), result, native_metadata(spec.tag).model_dump(mode="json")
    )
    destination = tmp_path / "nested"
    outcome = probe.save_stage(record, spec, destination)
    assert outcome.native_path == destination / "data.h5"
    assert outcome.roundtrip_equal is True
    assert outcome.cfg_issue is None
    assert outcome.record is not record
    assert outcome.record.cfg == record.cfg
    assert outcome.record.metadata == record.metadata
    np.testing.assert_allclose(
        outcome.record.result.frequency,
        [1000.123456789, 1001.987654321],
        rtol=1e-15,
        atol=0,
    )
    np.testing.assert_array_equal(outcome.record.result.signal, [2 + 4j, 6 - 8j])
    loaded = load_run_with_metadata(outcome.native_path, spec=spec)
    np.testing.assert_array_equal(loaded.result.signal, outcome.record.result.signal)


def test_save_reports_a_differing_result_field_through_public_comparison(
    tmp_path: Path,
):
    @dataclass
    class AuxiliaryResult(SavingResult):
        auxiliary: NDArray[np.float64] = field(default_factory=lambda: np.array([0.0]))

    original = SavingCore.AXES_SPEC
    spec = AxesSpec(
        axes=original.axes,
        z=original.z,
        result_type=AuxiliaryResult,
        cfg_type=SavingCfg,
        tag=original.tag,
    )
    record = RunRecord(
        SavingCfg(),
        AuxiliaryResult(np.array([1.0]), np.array([2 + 3j]), np.array([7.0])),
        native_metadata(spec.tag).model_dump(mode="json"),
    )
    outcome = probe.save_stage(record, spec, tmp_path)
    assert outcome.roundtrip_equal is False
    np.testing.assert_array_equal(outcome.record.result.auxiliary, [0.0])
    assert (
        probe.compare_roundtrip(record.result, outcome.record.result, spec=spec)
        is False
    )
    # A correctly supplied field must compare equal through the same public seam.
    outcome.record.result.auxiliary[:] = 7.0
    assert (
        probe.compare_roundtrip(record.result, outcome.record.result, spec=spec) is True
    )


def test_save_stage_accepts_unit_rounding_for_a_fixed_scalar(tmp_path: Path) -> None:
    spec = AxesSpec(
        axes=(Axis("coordinate", "Coordinate", "s"),),
        z=ZSpec("signal", "Signal", "V"),
        result_type=_RunOnlyScalarResult,
        cfg_type=SavingCfg,
        tag="test/scaled_run_value",
        run_values=(
            RunValueSpec(
                field_name="estimate",
                wire_name="estimate",
                unit="Hz",
                scale=1e6,
                allow_unknown=True,
            ),
        ),
    )
    result = _RunOnlyScalarResult(np.array([1.0]), 1 / 37, np.array([1 + 2j]))
    record = RunRecord(
        SavingCfg(), result, native_metadata(spec.tag).model_dump(mode="json")
    )

    saved = probe.save_stage(record, spec, tmp_path)

    assert saved.roundtrip_equal is True
    different = replace(saved.record.result, estimate=0.03)
    assert probe.compare_roundtrip(result, different, spec=spec) is False


def test_save_preserves_native_cfg_diagnostic(tmp_path: Path):
    class PositiveCfg(SavingCfg):
        gain: float = Field(default=1.0, gt=0)

    original = SavingCore.AXES_SPEC
    spec = AxesSpec(
        axes=original.axes,
        z=original.z,
        result_type=SavingResult,
        cfg_type=PositiveCfg,
        tag=original.tag,
    )
    record = RunRecord(
        PositiveCfg.model_construct(gain=-1.0),
        SavingResult(np.array([1.0]), np.array([2 + 3j])),
        native_metadata(spec.tag).model_dump(mode="json"),
    )
    with pytest.warns(UserWarning, match="gain"):
        outcome = probe.save_stage(record, spec, tmp_path)
    assert outcome.record.cfg is None
    assert outcome.cfg_issue is not None and "gain" in outcome.cfg_issue
    assert outcome.roundtrip_equal is True


def test_save_propagates_native_io_failure(tmp_path: Path):
    spec = SavingCore.AXES_SPEC
    record = RunRecord(
        SavingCfg(),
        SavingResult(np.array([1.0]), np.array([2 + 3j])),
        native_metadata(spec.tag).model_dump(mode="json"),
    )
    (tmp_path / "data.h5").mkdir()
    with pytest.raises(IsADirectoryError):
        probe.save_stage(record, spec, tmp_path)


def test_save_propagates_original_native_restore_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    spec = SavingCore.AXES_SPEC
    record = RunRecord(
        SavingCfg(),
        SavingResult(np.array([1.0]), np.array([2 + 3j])),
        native_metadata(spec.tag).model_dump(mode="json"),
    )
    error = ValueError("native restore failed")

    def failing_restore(_stored, *, spec):
        raise error

    monkeypatch.setattr(native_persistence, "restore_run", failing_restore)
    with pytest.raises(ValueError, match="native restore failed") as caught:
        probe.save_stage(record, spec, tmp_path)
    assert caught.value is error


@dataclass
class _RunOnlyScalarResult:
    """Coordinate and signal arrays plus a scalar estimate only run produces."""

    coordinate: NDArray[np.float64]
    estimate: float | None
    signal: NDArray[np.complex128]


@pytest.fixture
def run_only_scalar_spec() -> AxesSpec[_RunOnlyScalarResult, SavingCfg]:
    return AxesSpec(
        axes=(Axis("coordinate", "coordinate", "s"),),
        z=ZSpec("signal", "signal", "V"),
        result_type=_RunOnlyScalarResult,
        cfg_type=SavingCfg,
        tag="test/run_only_scalar",
    )


def test_scalar_field_restored_as_none_reports_dtype_and_keeps_comparing(
    run_only_scalar_spec: AxesSpec[_RunOnlyScalarResult, SavingCfg],
    caplog: pytest.LogCaptureFixture,
):
    original = _RunOnlyScalarResult(
        coordinate=np.array([1.0, 2.0]),
        estimate=0.5,
        signal=np.array([1 + 2j, 3 - 4j]),
    )
    restored = replace(original, estimate=None, signal=np.array([1 + 2j, 5 - 4j]))
    assert (
        probe.compare_roundtrip(original, restored, spec=run_only_scalar_spec) is False
    )
    warnings = [
        record.message
        for record in caplog.records
        if record.name == "zcu_tools.experiment.probe" and record.levelname == "WARNING"
    ]
    assert len(warnings) == 2
    estimate_warning, signal_warning = warnings
    assert "field=estimate" in estimate_warning
    assert "dtype float64 != object" in estimate_warning
    assert "field=signal" in signal_warning
    assert "value" in signal_warning.lower()


def test_optional_array_does_not_compare_equal_to_none() -> None:
    source = diagnostic_record(present=False).result
    spec = diagnostic_spec()
    assert probe.compare_roundtrip(source, replace(source), spec=spec) is True
    for array in (np.ones((2, 2)), np.array(None, dtype=object)):
        present = replace(source, diagnostics=array)
        assert probe.compare_roundtrip(source, present, spec=spec) is False
        assert probe.compare_roundtrip(present, source, spec=spec) is False


def test_scalar_field_none_on_both_sides_is_equal(
    run_only_scalar_spec: AxesSpec[_RunOnlyScalarResult, SavingCfg],
    caplog: pytest.LogCaptureFixture,
):
    original = _RunOnlyScalarResult(
        coordinate=np.array([1.0, 2.0]),
        estimate=None,
        signal=np.array([1 + 2j, 3 - 4j]),
    )
    restored = replace(original, signal=original.signal.copy())
    assert (
        probe.compare_roundtrip(original, restored, spec=run_only_scalar_spec) is True
    )
    assert not [
        record
        for record in caplog.records
        if record.name == "zcu_tools.experiment.probe"
    ]
