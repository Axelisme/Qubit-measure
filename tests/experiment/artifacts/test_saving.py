"""Shared saving through typed artifacts, real writers and a real entry ledger."""

import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import (
    Axis,
    DataVariable,
    Variable,
    load,
    load_grouped_labber_data,
    load_labber_data,
)
from zcu_tools.experiment import (
    AnalysisDocument,
    Artifact,
    BaseResult,
    DataMeta,
    RunMetadata,
    RunRecord,
    RunSpec,
    prepare_run_data,
    save_artifacts,
)
from zcu_tools.experiment.artifacts import (
    SaveReport,
    data_files,
    json_file,
    png_file,
    record_save,
)
from zcu_tools.experiment.metadata import validate_run_metadata
from zcu_tools.resources.entry import (
    RecordsLedger,
    ResultEntry,
    SavedPayload,
    SaveLayout,
)

from tests._native_support import native_metadata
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
from tests.experiment._saving_support import (
    SavingCfg,
    SavingCore,
    saving_figure,
)


def storage(tmp_path: Path) -> tuple[RunMetadata, SaveLayout, RecordsLedger]:
    entry = ResultEntry.create(
        "entry",
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    )
    entry.new_point("sweet")
    original = native_metadata("test/saving")
    metadata = original.model_copy(
        update={
            "snapshot": replace(
                original.snapshot,
                entry_name=entry.result_path.name,
            )
        }
    )
    layout = SaveLayout.for_run(
        entry.database_path,
        stem="Synthetic_Experiment",
        run_id=metadata.run_id,
        measured_at=datetime.now(UTC),
    )
    return metadata, layout, entry.ledger


def data(source, spec, comment, *, layout, record) -> Artifact:
    prepared = partial(prepare_run_data, source, spec=spec, comment=comment)
    return Artifact("data", data_files(layout, prepared, record.metadata))


def artifacts[C: ConfigBase, R](
    layout: SaveLayout,
    record: RunRecord[C, R],
    document: AnalysisDocument | None = None,
) -> tuple[Artifact, ...]:
    cfg = SavingCfg(gain=2.0)
    core = SavingCore()
    source = RunRecord(cfg=cfg, result=core.run(cfg, context=None))
    if document is None:
        document = AnalysisDocument(
            pane="analysis", parameters={"skip": 1}, summary={"value": 3.0}
        )
    return (
        data(source, core.RUN_SPEC, "raw", layout=layout, record=record),
        Artifact(
            "analysis",
            (
                png_file(layout.figure("analysis", "fit"), saving_figure()),
                json_file(layout.analysis("analysis"), lambda: document),
            ),
        ),
    )


def save[C: ConfigBase, R](
    selected: tuple[Artifact, ...],
    *,
    record: RunRecord[C, R],
    ledger: RecordsLedger,
    origin: Literal["gui", "notebook", "mcp"] = "notebook",
) -> SaveReport:
    """Write the files, then one ledger event, as the GUI and Notebook do."""
    metadata = validate_run_metadata(record.metadata)
    outputs = save_artifacts(selected)
    record_save(ledger, metadata, outputs, origin=origin)
    return SaveReport(metadata.run_id, outputs)


@pytest.mark.parametrize("origin", ["gui", "notebook", "mcp"])
def test_all_outputs_share_content_context_and_one_saved_event(
    tmp_path: Path,
    origin: Literal["gui", "notebook", "mcp"],
) -> None:
    metadata, layout, ledger = storage(tmp_path)
    record = RunRecord(None, None, metadata=metadata.model_dump(mode="json"))
    report = save(
        artifacts(layout, record), record=record, ledger=ledger, origin=origin
    )
    assert ledger.events()[-1].origin == origin
    assert report.run_id == metadata.run_id
    assert len(report.outputs) == 4
    assert all(item.status == "saved" and item.error is None for item in report.outputs)
    png_paths = [item.path for item in report.outputs if item.path.suffix == ".png"]
    native = next(item.path for item in report.outputs if item.path.name == "data.h5")
    labber = next(item.path for item in report.outputs if item.path.suffix == ".hdf5")
    run = tmp_path / "Database/entry/runs" / f"Synthetic_Experiment_{metadata.run_id}"
    assert native == run / "data.h5"
    assert png_paths == [run / "figures/analysis_results_fit.png"]
    analysis = next(item.path for item in report.outputs if item.path.suffix == ".json")
    assert analysis == run / "analysis/analysis.json"
    assert analysis.is_file()
    with h5py.File(labber, "r") as file:
        comment = json.loads(str(file.attrs["comment"]))
    assert comment["snapshot"] == {
        "point": metadata.snapshot.point,
        "roles": dict(metadata.snapshot.roles),
    }
    loaded = load(native)
    assert loaded.docs["metadata"] == metadata.model_dump(mode="json")
    assert loaded.docs["cfg"]["values"] == {"dev": None, "gain": 2.0}
    events = ledger.events()
    assert len(events) == 1
    assert isinstance(events[0].payload, SavedPayload)
    assert len(events[0].payload.outputs) == len(report.outputs)
    assert ledger.get(events[0].id).record is not None


@pytest.mark.parametrize(
    "independent", [True, False], ids=["independent", "default-common"]
)
def test_grouped_artifacts_obey_declared_layout_and_preserve_native_ledger_semantics(
    tmp_path: Path, independent: bool
) -> None:
    spec = mixed_spec(independent=independent)
    source = mixed_record()
    metadata, layout, ledger = storage(tmp_path)
    metadata = metadata.model_copy(update={"experiment": spec.tag})
    record = RunRecord(None, None, metadata=metadata.model_dump(mode="json"))
    selected = (data(source, spec, "mixed rank export", layout=layout, record=record),)
    labber_paths: list[Path] = []
    native_paths: list[Path] = []
    for _ in range(2):
        report = save(selected, record=record, ledger=ledger)
        (native,) = (item for item in report.outputs if item.path.name == "data.h5")
        (labber,) = (item for item in report.outputs if item.path.suffix == ".hdf5")
        assert native.status == "saved" and native.error is None
        assert labber.status == ("saved" if independent else "failed")
        if independent:
            assert labber.error is None
            loaded = load_grouped_labber_data(
                str(labber.path), required_variables=("signals", "detunes")
            )
            assert_mixed_disk_values(loaded.variables)
        else:
            assert labber.error and "common grid" in labber.error
            assert not labber.path.exists()
        stored = load(native.path)
        assert set(stored.vars) == {"Delay", "Tone", "signals", "detunes"}
        np.testing.assert_array_equal(
            stored.vars["signals"].values, source.result.signals
        )
        np.testing.assert_array_equal(stored.vars["Tone"].values, [2, 5])
        np.testing.assert_array_equal(stored.vars["Delay"].values, [1e-6, 2e-6, 4e-6])
        np.testing.assert_array_equal(
            stored.vars["detunes"].values, [250_000.0, -500_000.0]
        )
        assert stored.docs["metadata"] == metadata.model_dump(mode="json")
        assert stored.docs["cfg"]["values"] == {"name": "mixed grids"}
        event = ledger.events()[-1]
        assert isinstance(event.payload, SavedPayload)
        assert [(item.status, item.path) for item in event.payload.outputs] == [
            (item.status, str(item.path)) for item in report.outputs
        ]
        labber_paths.append(labber.path)
        native_paths.append(native.path)
    assert native_paths[0] == native_paths[1]
    assert labber_paths[0] == labber_paths[1]
    assert len(ledger.events()) == 2


def test_artifact_data_projects_labber_without_losing_native_diagnostic(
    tmp_path: Path,
) -> None:
    spec = replace(diagnostic_spec(), labber_variables=("data",))
    source = diagnostic_record(present=True)
    metadata, layout, ledger = storage(tmp_path)
    metadata = metadata.model_copy(update={"experiment": spec.tag})
    record = replace(source, metadata=metadata.model_dump(mode="json"))
    selected = data(source, spec, "diagnostic projection", layout=layout, record=record)
    report = save((selected,), record=record, ledger=ledger)
    (native,) = (item for item in report.outputs if item.path.name == "data.h5")
    (labber,) = (item for item in report.outputs if item.path.suffix == ".hdf5")
    assert native.status == "saved", native.error
    assert labber.status == "saved", labber.error
    stored = load(native.path)
    assert set(stored.vars) == {"Time", "data", "diagnostics"}
    np.testing.assert_array_equal(stored.vars["diagnostics"].values, [[2, 10], [3, 16]])
    exported = load_labber_data(str(labber.path))
    assert exported.data.name == "data"
    np.testing.assert_array_equal(exported.z, [1 + 2j, 3 - 4j])
    np.testing.assert_allclose(exported.axes[0].values, [1e-6, 2e-6])


@dataclass
class NamedResult(BaseResult):
    values: Annotated[NDArray[np.float64], DataMeta("Voltage", unit="V")]


@pytest.mark.parametrize("layout_name", ["common", "independent"])
def test_named_run_preserves_native_across_derived_grids(
    tmp_path: Path, layout_name: Literal["common", "independent"]
) -> None:
    def curves(result: NamedResult) -> dict[str, Variable]:
        return {
            "power": Variable(result.values**2, (Axis("X", "", np.arange(2)),), "W"),
            "first": Variable(result.values[:1], (Axis("X", "", np.arange(1)),), "V"),
        }

    metadata, layout, ledger = storage(tmp_path)
    spec = RunSpec(
        tag=metadata.experiment,
        result_type=NamedResult,
        cfg_type=SavingCfg,
        labber_builder=curves,
        labber_layout=layout_name,
    )
    source = RunRecord(
        SavingCfg(), NamedResult(np.array([2.0, 3.0])), metadata.model_dump(mode="json")
    )
    selected = data(source, spec, "", layout=layout, record=source)
    report = save((selected,), record=source, ledger=ledger)
    native, labber = report.outputs
    assert native.status == "saved", native.error
    stored = load(native.path)
    np.testing.assert_array_equal(stored.vars["Voltage"].values, [2.0, 3.0])
    assert stored.docs["metadata"] == source.metadata
    if layout_name == "common":
        assert labber.status == "failed"
        assert labber.error and "grid" in labber.error.lower()
    else:
        assert labber.status == "saved", labber.error
        logs = load_grouped_labber_data(str(labber.path))
        np.testing.assert_array_equal(
            logs.variables[DataVariable("power")].z, [4.0, 9.0]
        )


def test_derived_grid_failure_does_not_block_native_save(tmp_path: Path) -> None:
    def incompatible(result: DiagnosticResult) -> dict[str, Variable]:
        return {
            "full": Variable(result.signal, (Axis("X", "", result.points),), ""),
            "first": Variable(
                result.signal[:1], (Axis("X", "", result.points[:1]),), ""
            ),
        }

    spec = replace(diagnostic_spec(), labber_builder=incompatible)
    metadata, layout, ledger = storage(tmp_path)
    metadata = metadata.model_copy(update={"experiment": spec.tag})
    source = replace(
        diagnostic_record(present=True), metadata=metadata.model_dump(mode="json")
    )
    selected = data(source, spec, "", layout=layout, record=source)
    report = save((selected,), record=source, ledger=ledger)
    outcomes = {entry.path.suffix: entry for entry in report.outputs}
    native = outcomes[".h5"]
    assert native.status == "saved", native.error
    assert set(load(native.path).vars) == {"Time", "data", "diagnostics"}
    labber = outcomes[".hdf5"]
    assert labber.status == "failed"
    assert labber.error and "grid" in labber.error.lower()


def test_artifact_save_isolates_invalid_unselected_variable(tmp_path: Path) -> None:
    spec = replace(diagnostic_spec(), labber_variables=("data",))
    metadata, layout, ledger = storage(tmp_path)
    metadata = metadata.model_copy(update={"experiment": spec.tag})
    valid = diagnostic_record(present=True)
    source = replace(
        valid,
        result=replace(valid.result, diagnostics=np.ones((3, 2))),
        metadata=metadata.model_dump(mode="json"),
    )
    figure = png_file(layout.figure("data", "fit"), saving_figure())
    selected = (
        data(source, spec, "invalid diagnostic", layout=layout, record=source),
        Artifact("figures", (figure,)),
    )
    report = save(selected, record=source, ledger=ledger)

    failed = [item for item in report.outputs if item.status == "failed"]
    assert {item.path.suffix for item in failed} == {".h5", ".hdf5"}
    for item in failed:
        assert item.error is not None
        assert "/vars/diagnostics" in item.error and "Time" in item.error
        assert not item.path.exists()
    figures = [item for item in report.outputs if item.path.suffix == ".png"]
    assert figures
    for item in figures:
        assert item.status == "saved", item.error
        assert item.path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("analysis_only", [False, True])
def test_nonfinite_author_metadata_rejects_before_any_output_or_ledger(
    tmp_path: Path, value: float, analysis_only: bool
) -> None:
    metadata, layout, ledger = storage(tmp_path)
    document = metadata.model_dump(mode="json")
    document["author_notes"] = {"nested": [{"value": value}]}
    record = RunRecord(None, None, metadata=document)
    before = set(tmp_path.rglob("*"))

    with pytest.raises(ValueError, match="metadata"):
        save(
            artifacts(layout, record)[1 if analysis_only else 0 :],
            record=record,
            ledger=ledger,
        )

    assert set(tmp_path.rglob("*")) == before
    assert ledger.events() == ()


def test_one_failed_destination_does_not_block_other_outputs(tmp_path: Path) -> None:
    metadata, layout, ledger = storage(tmp_path)
    record = RunRecord(None, None, metadata=metadata.model_dump(mode="json"))
    figure = layout.figure("analysis", "fit")
    figure.parent.parent.mkdir(parents=True)
    figure.parent.write_text("block this PNG directory")
    report = save(artifacts(layout, record), record=record, ledger=ledger)
    failed = [item for item in report.outputs if item.status == "failed"]
    assert len(failed) == 1
    assert failed[0].path == figure
    assert failed[0].error
    assert all(item.path.is_file() for item in report.outputs if item.status == "saved")
    event = ledger.events()[0]
    assert isinstance(event.payload, SavedPayload)
    assert len([item for item in event.payload.outputs if item.status == "failed"]) == 1


def test_nonfinite_analysis_isolates_the_member_and_records_other_outputs(
    tmp_path: Path,
) -> None:
    metadata, layout, ledger = storage(tmp_path)
    record = RunRecord(None, None, metadata=metadata.model_dump(mode="json"))
    document = AnalysisDocument(pane="analysis", parameters={}, summary={"value": 1.0})
    document.summary["value"] = float("nan")
    selected = artifacts(layout, record, document)
    report = save(selected, record=record, ledger=ledger)
    failed = [item for item in report.outputs if item.status == "failed"]
    assert len(failed) == 1
    assert all(item.path.suffix == ".json" and item.error for item in failed)
    successful = [item for item in report.outputs if item.status == "saved"]
    assert all(item.path.is_file() for item in successful)
    assert {".h5", ".hdf5"} <= {item.path.suffix for item in successful}
    event = ledger.events()[0]
    assert isinstance(event.payload, SavedPayload)
    assert len(
        [item for item in event.payload.outputs if item.status == "failed"]
    ) == len(failed)
