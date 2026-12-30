"""Saved workflow writers consume synthetic science payloads without experiments."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import TypeAdapter
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import (
    Axis as ContainerAxis,
)
from zcu_tools.datafile import (
    Container,
    DataArray,
    DataVariable,
    LabberMetadata,
    Variable,
    load_grouped_labber_data,
    save,
)
from zcu_tools.experiment import BaseResult, DataMeta, RunRecord, RunSpec, save_run
from zcu_tools.experiment.metadata import RunSnapshot
from zcu_tools.experiment.native_persistence import PreparedRunData
from zcu_tools.experiment.workflows import RunIdentity, RunPaths
from zcu_tools.experiment.workflows.artifacts import RunManifest
from zcu_tools.experiment.workflows.export import (
    load_trace,
    write_outputs,
)

from tests._filesystem import symlink_or_skip
from tests._native_support import native_cfg, native_container, native_metadata
from tests.experiment._saving_support import SavingCfg, SavingCore, SavingResult


@pytest.mark.parametrize("unsupported", ["3.0", "9.0"])
def test_named_trace_uses_the_declared_curve_and_rejects_unknown_versions(
    tmp_path: Path,
    unsupported: str,
) -> None:
    def derived(result: SavingResult) -> dict[str, Variable]:
        axis = ContainerAxis("Frequency", "Hz", result.frequency * 1e6)
        return {"power": Variable(np.abs(result.signal) ** 2, (axis,), "W")}

    spec = replace(SavingCore.RUN_SPEC, labber_builder=derived)
    metadata = native_metadata(spec.tag).model_dump(mode="json")
    source = RunRecord(
        SavingCfg(),
        SavingResult(np.array([4000.0, 5000.0]), np.array([3 + 4j, 0j])),
        metadata,
    )
    path = tmp_path / "trace.h5"
    save_run(source, path, spec=spec)
    trace = load_trace(tmp_path, path.name, spec)
    np.testing.assert_array_equal(trace.z, [25.0, 0.0])
    np.testing.assert_array_equal(trace.axes[0].values, [4e9, 5e9])
    with h5py.File(path, "r+") as file:
        file.attrs["format_version"] = unsupported
    with pytest.raises(ValueError, match=r"trace.h5.*format_version"):
        load_trace(tmp_path, path.name, spec)


@pytest.mark.parametrize("completion", ["complete", "unknown"])
def test_trace_requires_known_completion_but_not_known_start_time(
    tmp_path: Path, completion: str
) -> None:
    @dataclass
    class TraceResult(BaseResult):
        frequency: Annotated[NDArray[np.float64], DataMeta("frequency", unit="Hz")]
        signal: Annotated[
            NDArray[np.complex128], DataMeta("readout", dims=("frequency",), unit="V")
        ]

    spec = RunSpec(
        result_type=TraceResult,
        cfg_type=ConfigBase,
        tag="test/native",
    )
    path = tmp_path / "trace.h5"
    metadata = native_metadata().model_copy(
        update={"started_at": None, "completion": completion}
    )
    container = native_container(metadata=metadata)
    save(
        path,
        replace(
            container,
            docs={
                **container.docs,
                "cfg": {
                    "values": {},
                    "cfg_type": "ConfigBase",
                    "schema_version": "1.0",
                },
            },
        ),
    )
    if completion == "unknown":
        with pytest.raises(
            ValueError, match="Expected complete test/native acquisition"
        ):
            load_trace(tmp_path, path.name, spec)
    else:
        try:
            trace = load_trace(tmp_path, path.name, spec)
        except ValueError as error:
            pytest.fail(
                f"Complete trace does not require historical start evidence: {error}"
            )
        np.testing.assert_array_equal(trace.z, [1 + 2j, 3 - 4j])
        np.testing.assert_array_equal(trace.axes[0].values, [4e9, 5e9])


@dataclass
class SyntheticTraceResult(BaseResult):
    frequency: Annotated[NDArray[np.float64], DataMeta("frequency", unit="Hz")]
    flux: Annotated[NDArray[np.float64], DataMeta("Flux", unit="V")]
    signal: Annotated[
        NDArray[np.complex128],
        DataMeta("readout", dims=("Flux", "frequency"), unit="V"),
    ]


@pytest.fixture
def trace_spec() -> RunSpec[SyntheticTraceResult, ConfigBase]:
    return RunSpec(
        result_type=SyntheticTraceResult,
        cfg_type=ConfigBase,
        tag="test/native",
    )


@pytest.fixture
def stopped_trace() -> Container:
    container = native_container(
        metadata=native_metadata().model_copy(update={"completion": "stopped"})
    )
    return replace(
        container,
        vars={
            "Flux": DataArray(np.array([0.1, 0.2]), dims=("Flux",), unit="V"),
            "frequency": DataArray(
                np.array([4e9, 5e9, 6e9]), dims=("frequency",), unit="Hz"
            ),
            "readout": DataArray(
                np.array([[1 + 2j, 3 - 4j, 5j], [6 + 7j, complex(np.nan, np.nan), 9j]]),
                dims=("Flux", "frequency"),
                unit="V",
            ),
        },
        docs={
            **container.docs,
            "cfg": {"values": {}, "cfg_type": "ConfigBase", "schema_version": "1.0"},
        },
    )


def test_trace_rejects_stopped_by_default(
    tmp_path: Path,
    trace_spec: RunSpec[SyntheticTraceResult, ConfigBase],
    stopped_trace: Container,
) -> None:
    path = tmp_path / "stopped.h5"
    save(path, stopped_trace)
    with pytest.raises(
        ValueError, match="Expected complete test/native acquisition"
    ) as error:
        load_trace(tmp_path, path.name, trace_spec)
    assert str(path) in str(error.value)


@pytest.mark.parametrize(
    "completion,allow_stopped",
    [("complete", False), ("complete", True), ("stopped", True)],
)
def test_trace_completion_policy_preserves_raw_values_and_inner_first_axes(
    tmp_path: Path,
    trace_spec: RunSpec[SyntheticTraceResult, ConfigBase],
    stopped_trace: Container,
    completion: str,
    allow_stopped: bool,
) -> None:
    path = tmp_path / "trace.h5"
    metadata = native_metadata().model_copy(update={"completion": completion})
    save(
        path,
        replace(
            stopped_trace,
            docs={**stopped_trace.docs, "metadata": metadata.model_dump(mode="json")},
        ),
    )
    try:
        trace = load_trace(tmp_path, path.name, trace_spec, allow_stopped=allow_stopped)
    except (TypeError, ValueError) as error:
        pytest.fail(
            f"Explicit allow_stopped={allow_stopped} must load {completion} raw data: {error}"
        )
    np.testing.assert_array_equal(
        trace.z, [[1 + 2j, 3 - 4j, 5j], [6 + 7j, complex(np.nan, np.nan), 9j]]
    )
    assert trace.z.shape == (2, 3)
    assert trace.data.unit == "V"
    assert [(axis.name, axis.unit) for axis in trace.axes] == [
        ("frequency", "Hz"),
        ("Flux", "V"),
    ]
    np.testing.assert_array_equal(trace.axes[0].values, [4e9, 5e9, 6e9])
    np.testing.assert_array_equal(trace.axes[1].values, [0.1, 0.2])


@pytest.mark.parametrize("completion", ["partial", "unknown"])
@pytest.mark.parametrize("allow_stopped", [False, True])
def test_trace_never_allows_partial_or_unknown(
    tmp_path: Path,
    trace_spec: RunSpec[SyntheticTraceResult, ConfigBase],
    stopped_trace: Container,
    completion: str,
    allow_stopped: bool,
) -> None:
    path = tmp_path / "incomplete.h5"
    metadata = native_metadata().model_copy(update={"completion": completion})
    save(
        path,
        replace(
            stopped_trace,
            docs={**stopped_trace.docs, "metadata": metadata.model_dump(mode="json")},
        ),
    )
    with pytest.raises(ValueError, match="Expected complete") as error:
        load_trace(tmp_path, path.name, trace_spec, allow_stopped=allow_stopped)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("allow_stopped", [False, True])
@pytest.mark.parametrize(
    "invalid,diagnosis",
    [
        ("tag", "test/native acquisition"),
        ("unit", "/vars/readout.*unit"),
        ("missing", "/vars/readout.*missing"),
        ("empty", "Empty acquisition"),
        ("empty frequency", "Empty acquisition"),
    ],
)
def test_trace_completion_policy_keeps_validation_and_source_diagnostics(
    tmp_path: Path,
    trace_spec: RunSpec[SyntheticTraceResult, ConfigBase],
    stopped_trace: Container,
    allow_stopped: bool,
    invalid: str,
    diagnosis: str,
) -> None:
    path = tmp_path / "invalid.h5"
    metadata = native_metadata().model_copy(
        update={"completion": "stopped" if allow_stopped else "complete"}
    )
    if invalid == "tag":
        metadata = metadata.model_copy(update={"experiment": "test/other"})
    variables = dict(stopped_trace.vars)
    variable = variables["readout"]
    if invalid == "missing":
        del variables["readout"]
    elif invalid == "unit":
        variables["readout"] = replace(variable, unit="A")
    elif invalid in {"empty", "empty frequency"}:
        axis = "Flux" if invalid == "empty" else "frequency"
        shape = (0, 3) if invalid == "empty" else (2, 0)
        variables[axis] = replace(variables[axis], values=np.array([]))
        variables["readout"] = replace(variable, values=np.empty(shape, dtype=complex))
    container = replace(
        stopped_trace,
        vars=variables,
        docs={**stopped_trace.docs, "metadata": metadata.model_dump(mode="json")},
    )
    save(path, container)
    with pytest.raises(ValueError, match=diagnosis) as error:
        load_trace(tmp_path, path.name, trace_spec, allow_stopped=allow_stopped)
    assert str(path) in str(error.value)


def inputs(
    tmp_path: Path,
    lifecycle: Literal["done", "cancelled", "failed"] = "done",
) -> tuple[RunManifest, PreparedRunData, RunSnapshot]:
    metadata = native_metadata()
    now = datetime(2026, 10, 12, tzinfo=UTC)
    manifest = TypeAdapter(RunManifest).validate_python(
        {
            "format": "zcu-workflow-run",
            "format_version": 1,
            "identity": RunIdentity(metadata.run_id, metadata.provenance),
            "workflow": "synthetic",
            "plan": {"points": 2},
            "initial_tunables": {},
            "roots": RunPaths(tmp_path / "metadata", tmp_path / "data"),
            "journal": tmp_path / "metadata" / "journal.jsonl",
            "started_at": now,
            "updated_at": now,
            "ended_at": now,
            "lifecycle": lifecycle,
            "reason": None,
        }
    )
    manifest.roots.data_root.mkdir(parents=True)
    prepared = PreparedRunData(
        native_container(),
        native_cfg(),
        LabberMetadata(),
        metadata.experiment,
        "independent",
    )
    return manifest, prepared, metadata.snapshot


@pytest.mark.parametrize("lifecycle", ["done", "cancelled", "failed"])
def test_saved_export_roundtrip_rewrites_one_labber_file(
    tmp_path: Path,
    lifecycle: Literal["done", "cancelled", "failed"],
):
    manifest, prepared, snapshot = inputs(tmp_path, lifecycle)
    database = tmp_path / "database"
    first, second = (
        write_outputs(manifest, prepared, snapshot, database=database) for _ in range(2)
    )
    assert first == second
    (labber,) = second
    assert labber.status == "saved" and labber.error is None
    assert labber.path is not None
    assert labber.path.name == f"synthetic_Q1_{manifest.identity.run_id}.hdf5"
    assert list(database.rglob("*.hdf5")) == [labber.path]
    restored = load_grouped_labber_data(str(labber.path))
    np.testing.assert_array_equal(
        restored.variables[DataVariable("readout")].z, [1 + 2j, 3 - 4j]
    )


def test_workflow_exports_only_the_selected_labber_channels(tmp_path: Path) -> None:
    manifest, prepared, snapshot = inputs(tmp_path)
    signal = prepared.container.vars["readout"]
    reference = np.array([-1 - 2j, -3 + 4j])
    container = replace(
        prepared.container,
        vars={
            **prepared.container.vars,
            "reference": replace(signal, values=reference),
        },
    )
    selected = replace(prepared, container=container, labber_variables=("reference",))
    (output,) = write_outputs(manifest, selected, snapshot, database=tmp_path)
    assert output.status == "saved" and output.path is not None
    channels = load_grouped_labber_data(str(output.path)).variables
    assert list(channels) == ["reference"]
    np.testing.assert_array_equal(channels[DataVariable("reference")].z, reference)


def test_labber_writer_failure_retains_path(tmp_path: Path):
    manifest, prepared, snapshot = inputs(tmp_path)
    database = tmp_path / "database"
    database.mkdir()
    (database / "Labber").write_text("blocked")
    (labber,) = write_outputs(manifest, prepared, snapshot, database=database)
    assert labber.status == "failed"
    assert labber.path is not None and labber.error


def test_labber_refuses_a_linked_folder(tmp_path: Path):
    manifest, prepared, snapshot = inputs(tmp_path)
    database, outside = tmp_path / "database", tmp_path / "outside"
    database.mkdir()
    outside.mkdir()
    symlink_or_skip(database / "Labber", outside, target_is_directory=True)
    (labber,) = write_outputs(manifest, prepared, snapshot, database=database)
    assert labber.status == "failed" and labber.error
    assert list(outside.iterdir()) == []


def test_unusable_stem_fails_without_a_path(tmp_path: Path):
    manifest, prepared, snapshot = inputs(tmp_path)
    (labber,) = write_outputs(
        manifest,
        prepared,
        snapshot,
        database=tmp_path / "database",
        save_stem=lambda _context: "not/a/name",
    )
    assert labber.status == "failed" and labber.path is None and labber.error
    assert not (tmp_path / "database").exists()


def test_export_uses_caller_stem_and_embeds_snapshot(tmp_path: Path) -> None:
    import json

    import h5py
    from zcu_tools.resources.entry import SaveContext

    manifest, prepared, snapshot = inputs(tmp_path)
    contexts: list[SaveContext] = []

    def stem(context: SaveContext) -> str:
        contexts.append(context)
        return "workflow_Q1+Q2_exact"

    (output,) = write_outputs(
        manifest, prepared, snapshot, database=tmp_path / "database", save_stem=stem
    )
    assert output.status == "saved"
    assert output.path is not None
    assert output.path.name == f"workflow_Q1+Q2_exact_{manifest.identity.run_id}.hdf5"
    with h5py.File(output.path, "r") as file:
        comment = json.loads(str(file.attrs["comment"]))
    assert comment["snapshot"] == {"point": "sweet", "roles": {"qubit": "Q1"}}
    assert contexts[0].name == "synthetic"
    assert contexts[0].cfg == prepared.cfg.values
