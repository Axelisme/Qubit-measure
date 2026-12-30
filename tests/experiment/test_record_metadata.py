"""Run-owned metadata across the records and native Container seams."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Annotated

import numpy as np
import pytest
import zcu_tools.experiment as experiment
from numpy.typing import NDArray
from pydantic import JsonValue, TypeAdapter
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import JsonObject, load, save
from zcu_tools.experiment import metadata as metadata_owner
from zcu_tools.experiment.native_persistence import read_run_metadata


def historical_metadata(
    run_id: str = "20261006T010000Z-a1b2c3",
) -> experiment.RunMetadata:
    """Return fixed historical facts for run_id without accessing live state."""
    return experiment.RunMetadata(
        run_id=run_id,
        experiment="test/metadata",
        started_at=None,
        finished_at="2026-10-06T01:00:02Z",
        completion="unknown",
        snapshot=experiment.RunSnapshot(
            entry_name="entry",
            point="sweet",
            roles={"qubit": "Q1"},
        ),
        provenance=experiment.SoftwareProvenance(
            software_versions={"zcu-tools": "0.1.0"},
            git_commit=None,
            git_dirty=None,
            qick_version=None,
            soc_fingerprint=None,
            hostname=None,
        ),
        device_snapshot={"bias": {"value": 0.25, "unit": "A"}},
    )


@pytest.mark.parametrize("field", ["snapshot", "run_id", "completion", "provenance"])
def test_metadata_field_error_identifies_failed_read(field: str) -> None:
    document = historical_metadata().model_dump(mode="json")
    document[field] = "malformed"
    content = metadata_owner.RunMetadataContent(document)
    with pytest.raises(ValueError, match=f"/docs/metadata/{field}") as caught:
        getattr(content, field)
    error = caught.value
    assert isinstance(error, metadata_owner.MetadataFieldError)
    assert error.field == field
    assert error.document_path == f"/docs/metadata/{field}"
    assert error.__cause__ is not None
    assert str(error.__cause__) in str(error)
    assert error.document_path in str(error)


@dataclass
class Signal(experiment.BaseResult):
    frequency: Annotated[
        NDArray[np.float64], experiment.DataMeta("Frequency", unit="MHz")
    ]
    values: Annotated[
        NDArray[np.complex128],
        experiment.DataMeta("Signal", dims=("Frequency",), unit="V"),
    ]


def declaration() -> experiment.RunSpec[Signal, ConfigBase]:
    """Declare a frequency sweep with a complex voltage signal."""
    return experiment.RunSpec(
        result_type=Signal,
        cfg_type=ConfigBase,
        tag="test/metadata",
    )


@pytest.mark.parametrize("entry", ["model", "validator"])
@pytest.mark.parametrize(
    "run_id",
    [
        "20261022T120000Z-ab12cd",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-3",
        "00000000000000000000000000000000-000000-1",
        "ffffffffffffffffffffffffffffffff-999999-1234567890",
    ],
)
def test_run_identity_accepts_exact_experiment_or_workflow_id(
    entry: str, run_id: str
) -> None:
    if entry == "model":
        metadata = historical_metadata(run_id)
        assert metadata.run_id == run_id
        assert metadata.model_dump(mode="json")["run_id"] == run_id
    else:
        assert experiment.validate_run_id(run_id) is None


@pytest.mark.parametrize("entry", ["model", "validator"])
@pytest.mark.parametrize(
    "run_id",
    [
        "",
        "arbitrary-token",
        "20261022T120000Z-ab12c",
        "20261022T120000Z-ab12cde",
        "20261022T120000Z-AB12CD",
        "20261022T120000Z-ab12cd-000001-3",
        "21ed5156dc9b441a8b5cda3cf26633f7",
        "21ed5156dc9b441a8b5cda3cf26633f7-1-3",
        "21ed5156dc9b441a8b5cda3cf26633f7-0000001-3",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-0",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-03",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001--1",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-+3",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-3.0",
        "21ED5156DC9B441A8B5CDA3CF26633F7-000001-3",
        "g1ed5156dc9b441a8b5cda3cf26633f7-000001-3",
        "21ed5156dc9b441a8b5cda3cf26633f-000001-3",
        "021ed5156dc9b441a8b5cda3cf26633f7-000001-3",
        "21ed5156dc9b441a8b5cda3cf26633f7-０００００１-3",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-３",
        " 20261022T120000Z-ab12cd",
        "20261022T120000Z-ab12cd\n",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-3\n",
        "prefix-21ed5156dc9b441a8b5cda3cf26633f7-000001-3",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-3-extra",
    ],
)
def test_run_identity_rejects_other_strings(entry: str, run_id: str) -> None:
    validate = historical_metadata if entry == "model" else experiment.validate_run_id
    with pytest.raises(ValueError, match="run_id"):
        validate(run_id)


@pytest.mark.parametrize("legacy", [None, "not-a-uuid", {"malformed": [1]}])
def test_historical_snapshot_uses_only_recorded_names(legacy: JsonValue) -> None:
    document: JsonObject = {
        "entry_name": "recorded",
        "point": "sweet",
        "roles": {"qubit": "Q1"},
    }
    historical = dict(document)
    if legacy is not None:
        historical["entry_id"] = legacy
    adapter = TypeAdapter(experiment.RunSnapshot)
    restored = adapter.validate_python(historical)
    assert restored.entry_name == "recorded"
    assert adapter.dump_python(restored, mode="json") == document


@pytest.mark.parametrize("point_fields", [{}, {"point": None}], ids=["omitted", "null"])
def test_recorded_global_selection_does_not_validate_unreadable_roles(
    point_fields: JsonObject,
) -> None:
    content = metadata_owner.RunMetadataContent(
        {"snapshot": {"entry_id": "retired", "roles": "malformed", **point_fields}}
    )
    assert content.recorded_selection == metadata_owner.RecordedRunSelection(
        entry_name=None, point_name=None, point_is_global=True
    )
    with pytest.raises(
        metadata_owner.MetadataFieldError, match="/docs/metadata/snapshot"
    ):
        _ = content.snapshot


@pytest.mark.parametrize(
    ("snapshot", "entry", "point", "is_global"),
    [
        ({"entry_name": "original", "point": "p"}, "original", "p", False),
        ({"entry_name": "original", "point": 19}, "original", None, False),
        ({"entry_name": 19, "point": "p"}, None, "p", False),
    ],
    ids=["without-roles", "bad-point", "bad-entry"],
)
def test_recorded_selection_keeps_each_part_it_can_read(
    snapshot: dict[str, object], entry: str | None, point: str | None, is_global: bool
) -> None:
    content = metadata_owner.RunMetadataContent({"snapshot": snapshot})
    assert content.recorded_selection == metadata_owner.RecordedRunSelection(
        entry_name=entry, point_name=point, point_is_global=is_global
    )


def test_readonly_snapshot_roles_serialize_without_warnings() -> None:
    snapshot = experiment.RunSnapshot(
        entry_name="entry",
        point="sweet",
        roles=MappingProxyType({"qubit": "Q1"}),
    )
    adapter = TypeAdapter(experiment.RunSnapshot)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        python_doc = adapter.dump_python(snapshot, mode="python")
        json_doc = adapter.dump_python(snapshot, mode="json")
        json_bytes = adapter.dump_json(snapshot)

    assert not caught, [str(warning.message) for warning in caught]
    expected_json = {
        "entry_name": "entry",
        "point": "sweet",
        "roles": {"qubit": "Q1"},
    }
    assert python_doc == expected_json
    assert json_doc == expected_json
    assert json.loads(json_bytes) == expected_json
    python_doc["roles"]["qubit"] = "renamed in Python output"
    json_doc["roles"]["qubit"] = "renamed in JSON output"
    assert snapshot.roles == {"qubit": "Q1"}
    assert json.loads(adapter.dump_json(snapshot)) == expected_json


def test_record_detaches_cfg_and_metadata_but_shares_result() -> None:
    metadata = historical_metadata().model_dump(mode="json")
    cfg = ConfigBase()
    result = Signal(np.array([4000.0, 5000.0]), np.array([1j, 2j]))
    record = experiment.RunRecord(cfg, result, metadata=metadata)
    assert record.metadata == metadata
    assert record.metadata is not metadata
    assert record.cfg is not cfg
    assert record.result is result
    assert record.metadata["snapshot"] == metadata["snapshot"]
    assert record.metadata["snapshot"] is not metadata["snapshot"]


@pytest.mark.parametrize(
    "run_id",
    [
        "20261022T120000Z-ab12cd",
        "21ed5156dc9b441a8b5cda3cf26633f7-000001-3",
    ],
)
def test_native_round_trip_keeps_record_metadata_and_container_docs(
    tmp_path: Path, run_id: str
) -> None:
    metadata = historical_metadata(run_id)
    record = experiment.RunRecord(
        ConfigBase(),
        Signal(np.array([4000.0, 5000.0]), np.array([1j, 2j])),
        metadata=metadata.model_dump(mode="json"),
    )
    path = tmp_path / "run.h5"
    experiment.save_run(record, path, spec=declaration())
    container = load(path)
    assert container.docs["cfg"] == {
        "values": {},
        "cfg_type": "ConfigBase",
        "schema_version": "1.0",
    }
    assert container.docs["metadata"] == metadata.model_dump(mode="json")
    np.testing.assert_array_equal(container.vars["Frequency"].values, [4e9, 5e9])
    np.testing.assert_array_equal(container.vars["Signal"].values, [1j, 2j])
    restored = experiment.load_run_with_metadata(path, spec=declaration())
    assert experiment.RunMetadata.model_validate(restored.metadata) == metadata
    assert restored.cfg == record.cfg
    np.testing.assert_allclose(restored.result.values, record.result.values)
    restored_metadata = experiment.restore_run(
        container, spec=declaration()
    ).record.metadata
    assert restored_metadata is not None
    assert experiment.RunMetadata.model_validate(restored_metadata) == metadata


@pytest.mark.parametrize("legacy_value", [[], [{"requested_rounds": 10}], "legacy"])
def test_native_load_ignores_retired_metadata_without_rewriting(
    tmp_path: Path, legacy_value: object
) -> None:
    metadata = historical_metadata()
    record = experiment.RunRecord(
        ConfigBase(),
        Signal(np.array([4000.0]), np.array([1j])),
        metadata=metadata.model_dump(mode="json"),
    )
    path = tmp_path / "shot-time.h5"
    experiment.save_run(record, path, spec=declaration())
    container = load(path)
    document = container.docs["metadata"]
    document["acquisitions"] = TypeAdapter(JsonObject).validate_python(
        {"value": legacy_value}
    )["value"]
    save(
        path,
        replace(container, docs={**container.docs, "metadata": document}),
        replace=True,
    )
    before = path.read_bytes()
    restored = experiment.load_run_with_metadata(path, spec=declaration())
    assert experiment.RunMetadata.model_validate(restored.metadata) == metadata
    assert read_run_metadata(path) == metadata
    assert path.read_bytes() == before
    resaved = tmp_path / "resaved.h5"
    experiment.save_run(restored, resaved, spec=declaration())
    assert load(resaved).docs["metadata"]["acquisitions"] == legacy_value


def test_native_round_trip_preserves_author_metadata(tmp_path: Path) -> None:
    document = historical_metadata().model_dump(mode="json")
    document["author_notes"] = {"sequence": [1, None, "calibration"], "enabled": True}
    source = experiment.RunRecord(
        ConfigBase(), Signal(np.array([4000.0]), np.array([1j])), metadata=document
    )
    first = tmp_path / "first.h5"
    second = tmp_path / "second.h5"
    experiment.save_run(source, first, spec=declaration())
    restored = experiment.load_run_with_metadata(first, spec=declaration())
    experiment.save_run(restored, second, spec=declaration())
    assert restored.metadata == document
    assert load(first).docs["metadata"] == document
    assert load(second).docs["metadata"] == document


@pytest.mark.parametrize("initial", ["empty", "device_only", "missing_completion"])
def test_native_save_requires_complete_metadata_before_io(
    tmp_path: Path, initial: str
) -> None:
    complete = historical_metadata().model_dump(mode="json")
    document: JsonObject = {}
    if initial == "device_only":
        document["device_snapshot"] = complete["device_snapshot"]
    elif initial == "missing_completion":
        document = {
            key: value for key, value in complete.items() if key != "completion"
        }
    record = experiment.RunRecord(
        ConfigBase(), Signal(np.array([4000.0]), np.array([1j])), metadata=document
    )
    with pytest.raises(ValueError, match="metadata"):
        experiment.save_run(
            record, tmp_path / "not-created" / "run.h5", spec=declaration()
        )
    assert list(tmp_path.iterdir()) == []
    record.metadata.update(complete)
    experiment.save_run(record, tmp_path / "complete.h5", spec=declaration())
    assert load(tmp_path / "complete.h5").docs["metadata"] == complete


def test_native_save_requires_record_metadata(tmp_path: Path) -> None:
    record = experiment.RunRecord(
        ConfigBase(),
        Signal(np.array([4000.0]), np.array([1j])),
    )
    assert record.metadata == {}
    with pytest.raises(ValueError, match="metadata"):
        experiment.save_run(record, tmp_path / "missing.h5", spec=declaration())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "defect", ["completion", "snapshot", "run_id", "started_at", "provenance"]
)
def test_native_load_defers_unused_metadata_but_use_projection_and_save_reject(
    tmp_path: Path, defect: str
) -> None:
    metadata = historical_metadata()
    record = experiment.RunRecord(
        ConfigBase(),
        Signal(np.array([4000.0]), np.array([1j])),
        metadata=metadata.model_dump(mode="json"),
    )
    path = tmp_path / "invalid-metadata.h5"
    experiment.save_run(record, path, spec=declaration())
    container = load(path)
    docs = dict(container.docs)
    docs["metadata"][defect] = (
        "20261022T120000Z-ab12cd-000001-3" if defect == "run_id" else "invalid"
    )
    save(path, replace(container, docs=docs), replace=True)
    before = path.read_bytes()
    restored = experiment.load_run_with_metadata(path, spec=declaration())
    np.testing.assert_allclose(restored.result.values, [1j])
    assert (
        metadata_owner.RunMetadataContent(restored.metadata).experiment
        == "test/metadata"
    )
    with pytest.raises(ValueError, match=f"metadata.*{defect}"):
        getattr(metadata_owner.RunMetadataContent(restored.metadata), defect)
    with pytest.raises(ValueError, match="metadata") as caught:
        read_run_metadata(path)
    assert str(path) in str(caught.value)
    with pytest.raises(ValueError, match="metadata"):
        experiment.save_run(restored, tmp_path / "rejected.h5", spec=declaration())
    assert path.read_bytes() == before
    assert not (tmp_path / "rejected.h5").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("completion", "invalid"),
        ("run_id", "20261022T120000Z-ab12cd-000001-3"),
    ],
)
def test_native_save_validates_unchecked_metadata_updates(
    tmp_path: Path, field: str, value: str
) -> None:
    metadata = historical_metadata().model_copy(update={field: value})
    record = experiment.RunRecord(
        ConfigBase(),
        Signal(np.array([4000.0]), np.array([1j])),
        metadata=metadata.model_dump(mode="json"),
    )
    with pytest.raises(ValueError, match="metadata|completion"):
        experiment.save_run(record, tmp_path / "invalid.h5", spec=declaration())
    assert list(tmp_path.iterdir()) == []
