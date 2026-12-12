"""Real Notebook run/save caller over fake acquisition and production storage."""

from collections.abc import Generator, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from json import loads
from pathlib import Path
from typing import IO, Literal, Self
from unittest.mock import patch

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import TypeAdapter
from zcu_tools.cfg_model import ConstWaveformCfg, PulseReadoutSpec, PulseSpec
from zcu_tools.datafile import load, load_labber_data
from zcu_tools.device import DeviceManager, FakeDevice, FakeDeviceInfo
from zcu_tools.experiment import RunRecord
from zcu_tools.experiment.artifacts import AnalysisDocument
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.metadata import CfgSnapshot
from zcu_tools.experiment.native_persistence import load_run, metadata_from_container
from zcu_tools.experiment.v2.runtime import Schedule, SignalBuffer
from zcu_tools.format_version import YamlMap
from zcu_tools.notebook import NotebookAdapter, NotebookExperiment, PartialSaveError
from zcu_tools.notebook import saving as saving_module
from zcu_tools.plotting.plots import NonPresentingHost
from zcu_tools.resources.context.library import LibrarySnapshot
from zcu_tools.resources.document_store import DocumentStore
from zcu_tools.resources.entry import (
    AcceptedPayload,
    AcquiredPayload,
    DocumentSet,
    JsonObject,
    JsonValue,
    LedgerEvent,
    ParameterFile,
    ParameterView,
    RecordsLedger,
    ResultEntry,
    RoleResolutionError,
    capture_storage,
    component_registry,
    snapshot,
    source_path,
    writeback,
)
from zcu_tools.resources.entry.aliases import EntryAliases
from zcu_tools.resources.entry.errors import AliasSyntaxError
from zcu_tools.resources.entry.schema import PARAMETER_VERSION, ParameterDocument

from tests.device._snapshot_fakes import SnapshotDevice
from tests.experiment._saving_support import (
    SavingCfg,
    SavingCore,
    SavingResult,
    saving_figure,
)
from tests.experiment._snapshot_support import SnapshotCore
from tests.notebook._interrupt_fakes import InterruptedCore
from tests.resources.entry.fakes import Driver, registry_state, restore_registry


class AliasQubit(Driver):
    resonator: str


@pytest.fixture(scope="module", autouse=True)
def accept_registry() -> Generator[None]:
    before = registry_state()
    component_registry.register("notebook/accept-driver", Driver)
    component_registry.register("notebook/alias-qubit", AliasQubit)
    registered = registry_state()
    try:
        yield
        assert registry_state() == registered, (
            "notebook tests polluted shared registries"
        )
    finally:
        restore_registry(before)


@pytest.fixture(autouse=True)
def accept_registry_guard(request: pytest.FixtureRequest) -> Generator[None]:
    before = registry_state()
    yield
    assert registry_state() == before, f"registry polluter: {request.node.nodeid}"


@pytest.fixture
def accept_point(point: DocumentSet) -> DocumentSet:
    with point.parameters.edit() as parameters:
        parameters.add_component("D1", kind="notebook/accept-driver", rate=1000.0)
        parameters.add_component("D2", kind="notebook/accept-driver", rate=2000.0)
    return point


@pytest.fixture
def ledger(point: DocumentSet, tmp_path: Path) -> RecordsLedger:
    return ResultEntry.open(
        "entry",
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    ).ledger


def experiment() -> NotebookExperiment[SavingCore]:
    return NotebookAdapter(
        soc=object(),
        soccfg=object(),
        device_manager=DeviceManager(),
        host=NonPresentingHost(),
    )(SavingCore())


@pytest.fixture
def point(tmp_path: Path) -> DocumentSet:
    entry = ResultEntry.create(
        "entry",
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    )
    entry.new_point("sweet", description="save-time context")
    return entry.documents("sweet")


@pytest.fixture
def alias_point(point: DocumentSet) -> DocumentSet:
    with point.parameters.edit() as parameters:
        parameters.add_component("Q1", kind="notebook/alias-qubit", resonator="R1")
        parameters.add_component("Q2", kind="notebook/alias-qubit", resonator="R2")
    point.aliases.save(
        EntryAliases(aliases={"qubit": "Q2", "resonator": "$qubit.resonator"})
    )
    return point


@pytest.mark.parametrize("override", [False, True], ids=["destination", "overrides"])
def test_saved_run_records_effective_aliases_and_reuses_them_on_resave(
    alias_point: DocumentSet, ledger: RecordsLedger, override: bool
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    if override:
        saved = exp.save_run(
            alias_point,
            source=source,
            aliases={"drive": "D1", "qubit": "Q1", "sensor": "S1"},
        )
        roles = {"qubit": "Q1", "resonator": "R1", "drive": "D1", "sensor": "S1"}
        stem = f"test.saving_Q1-R1-D1-S1_{saved.run_id}"
    else:
        saved = exp.save_run(alias_point, source=source)
        roles = {"qubit": "Q2", "resonator": "R2"}
        stem = f"test.saving_Q2-R2_{saved.run_id}"
    effective = {**roles, "resonator": "$qubit.resonator"}
    assert alias_point.aliases.table.aliases == {
        "qubit": "Q2",
        "resonator": "$qubit.resonator",
    }
    assert acquired_payload(ledger).roles == roles

    def check_outputs(paths: tuple[Path, ...]) -> None:
        native = next(path for path in paths if path.name == "data.h5")
        assert native.parent.name == stem
        metadata = metadata_from_container(load(native))
        assert metadata.snapshot.roles == roles
        assert metadata.parameter_snapshot is not None
        recorded = metadata.parameter_snapshot.aliases
        assert isinstance(recorded, dict)
        assert list(recorded.items()) == list(effective.items())
        labber = next(path for path in paths if path.suffix == ".hdf5")
        assert loads(load_labber_data(str(labber)).metadata.comment)["snapshot"] == {
            "point": "sweet",
            "roles": roles,
        }

    check_outputs(saved.paths)
    with alias_point.aliases.edit() as aliases:
        aliases["qubit"] = "Other"
    saved.save()
    check_outputs(saved.paths)
    assert [event.kind for event in ledger.events()] == ["acquired", "saved", "saved"]


def test_saved_run_omits_link_to_unbound_alias_from_resolved_roles(
    accept_point: DocumentSet, ledger: RecordsLedger
) -> None:
    destination = EntryAliases(
        aliases={"qubit": "", "resonator": "$qubit.resonator", "drive": "D1"}
    )
    accept_point.aliases.save(destination)
    exp = experiment()
    saved = exp.save_run(accept_point, source=exp.run(SavingCfg()))

    native = next(path for path in saved.paths if path.name == "data.h5")
    metadata = metadata_from_container(load(native))
    assert metadata.parameter_snapshot is not None
    assert metadata.parameter_snapshot.aliases == destination.aliases
    assert metadata.snapshot.roles == {"drive": "D1"}
    assert acquired_payload(ledger).roles == {"drive": "D1"}


def test_saved_run_uses_cfg_captured_before_the_record_was_mutated(
    point: DocumentSet,
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg(gain=2.0))
    assert source.cfg is not None
    source.cfg.gain = 3.0

    saved = exp.save_run(point, source=source)

    native = next(path for path in saved.paths if path.name == "data.h5")
    loaded = exp.load(native)
    assert loaded.cfg is not None
    assert loaded.cfg.gain == 2.0


def test_saved_run_keeps_its_device_snapshot_across_later_acquisitions(
    point: DocumentSet,
) -> None:
    manager = DeviceManager()
    flux = SnapshotDevice()
    flux.set_value(0.25)
    flux.events.clear()
    manager.register_device("flux", flux)
    exp = NotebookAdapter(
        soc=object(), soccfg=object(), device_manager=manager, host=NonPresentingHost()
    )(SnapshotCore())
    first = exp.run(SavingCfg())
    assert flux.events == ["read", "write"]
    saved = exp.save_run(point, source=first)
    flux.set_value(0.9)
    second = exp.run(SavingCfg())
    second_evidence = exp.acquisition_for(second)
    assert second_evidence.device_snapshot is not None
    assert second_evidence.device_snapshot["flux"]["value"] == 0.9
    flux.read_failure = OSError("Save must not read hardware")
    read_count = flux.events.count("read")
    report = saved.save()
    path = next(
        item.output.path for item in report.outputs if item.output.format == "data_h5"
    )
    restored = load(path)
    device_snapshot = metadata_from_container(restored).device_snapshot
    assert device_snapshot is not None
    assert device_snapshot["flux"]["value"] == 0.25
    assert flux.events.count("read") == read_count


def test_saved_run_without_connected_devices_writes_empty_snapshot(
    point: DocumentSet,
) -> None:
    exp = experiment()
    record = exp.run(SavingCfg())
    saved = exp.save_run(point, source=record)
    path = next(
        item.output.path
        for item in saved.report.outputs
        if item.output.format == "data_h5"
    )
    assert metadata_from_container(load(path)).device_snapshot == {}


def acquired_payload(ledger: RecordsLedger) -> AcquiredPayload:
    """Read the saved run's acquired payload and fail on a missing/wrong event."""
    event = next(event for event in ledger.events() if event.kind == "acquired")
    assert isinstance(event.payload, AcquiredPayload)
    return event.payload


def analysis_document() -> AnalysisDocument:
    return AnalysisDocument(
        pane="analysis", parameters={"skip": 1}, summary={"frequency": 5000.0}
    )


def test_producer_failure_preserves_previous_notebook_record_and_evidence() -> None:
    cause = RuntimeError("producer failed")

    class Program:
        def acquire(
            self, *_args: object, **_kwargs: object
        ) -> list[NDArray[np.float64]]:
            raise cause

        def acquire_decimated(
            self, *_args: object, **_kwargs: object
        ) -> list[NDArray[np.float64]]:
            raise NotImplementedError

    class Core(SavingCore):
        fail = False

        def run(self, config: SavingCfg, *, context: RunContext | None) -> SavingResult:
            if self.fail:
                if context is None:
                    raise ValueError("RunContext required")
                with Schedule(SignalBuffer((3,)), scope=context.scope) as sched:
                    sched.run_acquire(Program(), context.soc)
            return super().run(config, context=context)

    core = Core()
    exp = NotebookAdapter(
        soc=object(),
        soccfg=object(),
        device_manager=DeviceManager(),
        host=NonPresentingHost(),
    )(core)
    previous = exp.run(SavingCfg())
    evidence = exp.acquisition_for(previous)
    core.fail = True
    with pytest.raises(RuntimeError) as caught:
        exp.run(SavingCfg())
    assert caught.value is cause
    assert exp.last_run is previous
    assert exp.acquisition_for(previous) == evidence


@pytest.mark.parametrize("mode", ["software", "program", "program-round"])
def test_sigint_cooperative_acquisition_preserves_saveable_result(
    point: DocumentSet, mode: Literal["software", "program", "program-round"]
) -> None:
    core = InterruptedCore(mode)
    exp = NotebookAdapter(
        soc=object(),
        soccfg=object(),
        device_manager=DeviceManager(),
        host=NonPresentingHost(),
    )(core)
    record = exp.run(SavingCfg())
    expected = np.array([1.0, np.nan, np.nan], dtype=np.complex128)
    assert record is exp.last_run
    assert core.context is not None
    assert core.context.scope.stop.is_set()
    assert core.context.scope.stop.reason
    assert exp.acquisition_for(record).completion == "stopped"
    np.testing.assert_allclose(record.result.signal, expected, equal_nan=True)
    saved = exp.save_run(point, source=record)
    native = next(
        item.output.path
        for item in saved.report.outputs
        if item.output.format == "data_h5"
    )
    labber = next(
        item.output.path
        for item in saved.report.outputs
        if item.output.format == "labber"
    )
    loaded = load(native)
    loaded_metadata = metadata_from_container(loaded)
    assert loaded_metadata.completion == "stopped"
    restored, _ = load_run(native, spec=core.AXES_SPEC)
    np.testing.assert_allclose(restored.result.signal, expected, equal_nan=True)
    np.testing.assert_allclose(
        load_labber_data(str(labber)).z, expected, equal_nan=True
    )


def test_device_operation_interrupt_escapes_and_preserves_previous_record() -> None:
    core = InterruptedCore("device")
    manager = DeviceManager()
    exp = NotebookAdapter(
        soc=object(),
        soccfg=object(),
        device_manager=manager,
        host=NonPresentingHost(),
    )(core)
    previous = exp.run(SavingCfg())
    evidence = exp.acquisition_for(previous)
    interrupt = KeyboardInterrupt("Device operation stopped")

    class InterruptingDevice(FakeDevice):
        info_model = FakeDeviceInfo

        def set_value(self, value: float) -> float:
            del value
            raise interrupt

    manager.register_device("sensor", InterruptingDevice())
    with pytest.raises(KeyboardInterrupt) as caught:
        exp.run(SavingCfg(dev={"probe": "sensor"}))
    assert caught.value is interrupt
    assert exp.last_run is previous
    assert exp.acquisition_for(previous) == evidence


def test_preparation_failure_retains_partial_handle_and_saves_files(
    point: DocumentSet, ledger: RecordsLedger
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    source.result.signal = source.result.signal[:1]
    try:
        exp.save_run(
            point,
            source=source,
            figures={"fit": saving_figure()},
            analysis=(analysis_document(),),
        )
    except PartialSaveError as error:
        partial = error
    except (TypeError, ValueError) as error:
        pytest.fail(f"Data preparation aborted independent files: {error}")
    else:
        pytest.fail("Invalid data must be reported as a partial save")
    assert partial.run.run_id == exp.acquisition_for(source).run_id
    assert partial.run.report == partial.report
    data = [item for item in partial.report.outputs if item.key.member == "data"]
    files = [item for item in partial.report.outputs if item.key.member != "data"]
    assert len(data) == 2
    assert all(item.status == "failed" and item.error for item in data)
    assert len(files) == 3
    assert all(item.status == "saved" and item.output.path.is_file() for item in files)
    assert [event.kind for event in ledger.events()] == ["acquired", "saved"]


def test_real_caller_writes_all_formats_and_retains_acquisition(
    point: DocumentSet,
    tmp_path: Path,
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg(gain=2.0))
    acquisition = exp.acquisition_for(source)
    assert not (tmp_path / "Database" / "entry" / "runs").exists()
    saved = exp.save_run(
        point,
        source=source,
        figures={"fit": saving_figure()},
        analysis=(analysis_document(),),
        comment="original comment",
    )
    assert saved.run_id == acquisition.run_id
    assert len(saved.paths) == 5
    native = next(
        item.output.path
        for item in saved.report.outputs
        if item.output.format == "data_h5"
    )
    labber = next(
        item.output.path
        for item in saved.report.outputs
        if item.output.format == "labber"
    )
    loaded = load(native)
    loaded_metadata = metadata_from_container(loaded)
    assert loaded_metadata.started_at is not None
    assert datetime.fromisoformat(loaded_metadata.started_at) == acquisition.started_at
    assert loaded_metadata.finished_at is not None
    assert (
        datetime.fromisoformat(loaded_metadata.finished_at) == acquisition.finished_at
    )
    assert loaded_metadata.completion == acquisition.completion
    assert loaded_metadata.provenance == acquisition.provenance
    assert loaded_metadata.snapshot.point == "sweet"
    assert loaded_metadata.snapshot.roles == {}
    assert (
        TypeAdapter(CfgSnapshot).validate_python(loaded.docs["cfg"]).values["gain"]
        == 2.0
    )
    assert load_labber_data(str(labber)).z.shape == (3,)
    pngs = [
        item.output.path for item in saved.report.outputs if item.output.format == "png"
    ]
    assert pngs[0].read_bytes() == pngs[1].read_bytes()
    ledger = ResultEntry.open(
        "entry",
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    ).ledger
    assert [event.kind for event in ledger.events()] == ["acquired", "saved"]
    assert acquired_payload(ledger).roles == {}


def test_global_run_saves_entry_figures_and_accepts_into_global_documents(
    point: DocumentSet, tmp_path: Path
) -> None:
    entry = ResultEntry.open(
        "entry", result_root=tmp_path / "results", database_root=tmp_path / "Database"
    )
    view = entry.parameters()
    view.add_component("D1", kind="notebook/accept-driver", rate=1000.0)
    global_aliases = EntryAliases(aliases={"notebook_target": "D1"})
    entry.aliases().save(global_aliases)
    entry.aliases("sweet").save(EntryAliases(aliases={"point_only": "D2"}))
    point_parameters = source_path(point.parameters).read_bytes()
    point_library = (source_path(point.parameters).parent / "library.yaml").read_bytes()
    destination = entry.documents()
    exp = experiment()
    saved = exp.save_run(
        destination,
        source=exp.run(SavingCfg()),
        figures={"fit": saving_figure()},
    )
    native = next(
        item.output.path
        for item in saved.report.outputs
        if item.output.format == "data_h5"
    )
    assert native.parent.parent == entry.database_path / "runs"
    metadata = metadata_from_container(load(native))
    assert metadata.snapshot.entry_name == "entry"
    assert metadata.snapshot.point is None
    assert metadata.parameter_snapshot is not None
    assert metadata.parameter_snapshot.aliases == global_aliases.aliases
    figures = [
        item.output.path for item in saved.report.outputs if item.output.format == "png"
    ]
    assert len(figures) == 2
    assert {path.parent for path in figures} == {
        native.parent / "figures",
        entry.result_path / "figures",
    }
    assert figures[0].read_bytes() == figures[1].read_bytes()
    pulse = pulse_spec()
    waveform = ConstWaveformCfg(length=0.075)
    event_id = saved.accept(
        parameter={"D1.rate": (1500.0, {"stderr": 0.5})},
        module={"D1.pulses.pi": pulse},
        waveform={"D1.waveforms.base": waveform},
    )
    reopened = ResultEntry.open(
        "entry", result_root=tmp_path / "results", database_root=tmp_path / "Database"
    )
    assert reopened.parameters().D1.rate == 1500.0
    assert reopened.parameters().meta("D1.rate") == {"stderr": 0.5}
    library = reopened.library().snapshot()
    assert library.module_spec("D1.pulses.pi") == pulse
    assert library.waveform_spec("D1.waveforms.base") == waveform
    assert destination.library.snapshot().module_spec("D1.pulses.pi") == pulse
    assert source_path(point.parameters).read_bytes() == point_parameters
    assert (
        source_path(point.parameters).parent / "library.yaml"
    ).read_bytes() == point_library
    accepted = reopened.ledger.get(event_id).event
    assert accepted.kind == "accepted"
    assert isinstance(accepted.payload, AcceptedPayload)
    assert accepted.payload.run_id == saved.run_id
    assert acquired_payload(reopened.ledger).point is None


def test_resave_rewrites_fixed_outputs_and_uses_new_labber_file(
    point: DocumentSet,
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg(gain=2.0))
    saved = exp.save_run(point, source=source, analysis=(analysis_document(),))
    first = saved.report
    native = next(
        item.output.path for item in first.outputs if item.output.format == "data_h5"
    )
    previous_labber = next(
        item.output.path for item in first.outputs if item.output.format == "labber"
    )
    later_source = exp.run(SavingCfg(gain=9.0))
    assert exp.acquisition_for(later_source).run_id != saved.run_id
    later = saved.save(comment="updated comment")
    assert later.run_id == first.run_id
    assert (
        next(
            item.output.path
            for item in later.outputs
            if item.output.format == "data_h5"
        )
        == native
    )
    assert (
        next(
            item.output.path for item in later.outputs if item.output.format == "labber"
        )
        != previous_labber
    )
    loaded = load(native)
    assert (
        TypeAdapter(CfgSnapshot).validate_python(loaded.docs["cfg"]).values["gain"]
        == 2.0
    )


@pytest.mark.parametrize(
    ("offset_hours", "saved_at", "expected_dates"),
    [
        (
            8,
            datetime(2026, 12, 31, 16, 30, tzinfo=UTC),
            (("2027", "01", "Data_0101"), ("2027", "01", "Data_0102")),
        ),
        (
            -7,
            datetime(2027, 1, 1, 1, 30, tzinfo=UTC),
            (("2026", "12", "Data_1231"), ("2027", "01", "Data_0101")),
        ),
        (
            0,
            datetime(2027, 1, 1, 0, 30, tzinfo=UTC),
            (("2027", "01", "Data_0101"), ("2027", "01", "Data_0102")),
        ),
    ],
)
def test_save_and_resave_use_host_local_labber_date(
    point: DocumentSet,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offset_hours: int,
    saved_at: datetime,
    expected_dates: tuple[tuple[str, str, str], tuple[str, str, str]],
) -> None:
    local_zone = timezone(timedelta(hours=offset_hours))
    now = saved_at

    # Isolate clock and host timezone without changing process-global TZ state.
    class HostClock(datetime):
        """Supply fixed instants and emulate this test's local timezone."""

        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Self:
            return cls.fromtimestamp(now.timestamp(), tz)

        def astimezone(self, tz: tzinfo | None = None) -> Self:
            return super().astimezone(local_zone if tz is None else tz)

    monkeypatch.setattr(saving_module, "datetime", HostClock)
    exp = experiment()
    source = exp.run(SavingCfg())
    acquisition = exp.acquisition_for(source)
    saved = exp.save_run(point, source=source)
    first = saved.report
    now += timedelta(days=1)
    second = saved.save()
    reports = (first, second)
    labber_paths: list[Path] = []
    native_paths: list[Path] = []
    for report, expected in zip(reports, expected_dates, strict=True):
        assert report.run_id == acquisition.run_id
        assert all(item.status == "saved" for item in report.outputs)
        labber = next(
            item.output.path
            for item in report.outputs
            if item.output.format == "labber"
        )
        labber_paths.append(labber)
        assert labber.is_file()
        assert labber.name == f"test.saving_{acquisition.run_id}.hdf5"
        assert (
            labber.relative_to(tmp_path / "Database" / "entry" / "Labber").parts[:3]
            == expected
        )
        native_paths.append(
            next(
                item.output.path
                for item in report.outputs
                if item.output.format == "data_h5"
            )
        )
    assert labber_paths[0] != labber_paths[1]
    assert native_paths[0] == native_paths[1]
    loaded = load(native_paths[1])
    loaded_metadata = metadata_from_container(loaded)
    assert loaded_metadata.started_at is not None
    assert datetime.fromisoformat(loaded_metadata.started_at) == acquisition.started_at
    assert loaded_metadata.finished_at is not None
    assert (
        datetime.fromisoformat(loaded_metadata.finished_at) == acquisition.finished_at
    )
    ledger = ResultEntry.open(
        "entry",
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    ).ledger
    events = ledger.events()
    assert [event.kind for event in events] == ["acquired", "saved", "saved"]
    assert all(
        datetime.fromisoformat(event.at).utcoffset() == timedelta(0) for event in events
    )


def test_partial_error_retains_handle_and_explicit_resave_reuses_directory(
    point: DocumentSet,
    tmp_path: Path,
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    run_id = exp.acquisition_for(source).run_id
    blocker = tmp_path / "Database/entry/runs" / f"test.saving_{run_id}" / "figures"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("block run PNGs")
    with pytest.raises(PartialSaveError, match="outputs failed") as caught:
        exp.save_run(point, source=source, figures={"fit": saving_figure()})
    partial = caught.value
    assert (
        len([item for item in partial.report.outputs if item.status == "failed"]) == 1
    )
    assert partial.run.run_id == run_id
    assert partial.run.report == partial.report
    blocker.unlink()
    rewritten = partial.run.save()
    assert rewritten.run_id == run_id
    assert all(item.status == "saved" for item in rewritten.outputs)
    native = next(
        item.output.path
        for item in rewritten.outputs
        if item.output.format == "data_h5"
    )
    assert native.parent == blocker.parent


def test_analysis_encoding_failure_retains_handle_and_saves_other_members(
    point: DocumentSet,
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    acquisition = exp.acquisition_for(source)
    figure = saving_figure()
    document = analysis_document()
    document.summary["frequency"] = float("nan")
    with pytest.raises(PartialSaveError, match="outputs failed") as caught:
        exp.save_run(
            point, source=source, figures={"fit": figure}, analysis=(document,)
        )
    partial = caught.value
    assert partial.run.run_id == acquisition.run_id
    assert partial.run.report == partial.report
    failed = [item for item in partial.report.outputs if item.status == "failed"]
    assert len(failed) == 1
    assert all(item.key.member == "analysis" and item.error for item in failed)
    assert {"data_h5", "labber"} <= {
        item.output.format for item in partial.report.outputs if item.status == "saved"
    }
    assert all(path.is_file() for path in partial.run.paths)
    rewritten = partial.run.save(
        figures={"fit": saving_figure()}, analysis=(analysis_document(),)
    )
    assert rewritten.run_id == acquisition.run_id
    assert all(item.status == "saved" for item in rewritten.outputs)


def test_failed_new_labber_retains_native_historical_link(point: DocumentSet) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(point, source=source)
    labber = next(
        item.output.path
        for item in saved.report.outputs
        if item.output.format == "labber"
    )
    # All files in this test's Labber directory belong to this run.
    labber.unlink()
    labber.parent.rmdir()
    labber.parent.write_text("block subsequent Labber output")
    with pytest.raises(PartialSaveError, match="outputs failed") as caught:
        saved.save()
    assert caught.value.run.paths == tuple(
        item.output.path
        for item in caught.value.report.outputs
        if item.status == "saved"
    )


def test_stale_or_unowned_source_fails_before_creating_run_outputs(
    point: DocumentSet,
    tmp_path: Path,
) -> None:
    exp = experiment()
    stale = exp.run(SavingCfg())
    exp.run(SavingCfg(gain=2.0))
    with pytest.raises(ValueError, match="acquisition evidence"):
        exp.save_run(point, source=stale)
    manual = RunRecord(cfg=SavingCfg(), result=stale.result)
    with pytest.raises(ValueError, match="acquisition evidence"):
        exp.save_run(point, source=manual)
    assert not (tmp_path / "Database" / "entry" / "runs").exists()


def test_save_run_captures_committed_documents_of_a_point_selected_after_run(
    point: DocumentSet, tmp_path: Path
) -> None:
    entry = ResultEntry.open(
        "entry",
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    )
    entry.aliases().save(EntryAliases(aliases={"drive": "global_driver"}))
    entry.aliases("sweet").save(EntryAliases(aliases={"drive": "first_driver"}))
    exp = experiment()
    source = exp.run(SavingCfg(gain=2.0))
    entry.new_point("other", mode="clone", clone_from=point.parameters)
    aliases = EntryAliases(
        aliases={
            "drive": "D1",
            "sense": "$drive.sense",
            "many": ["D2", "D1"],
            "spare": "",
        }
    )
    entry.aliases("other").save(aliases)
    destination = entry.documents("other")
    with destination.parameters.edit() as parameters:
        parameters.description = "committed description"
        parameters.add_component("D1", kind="notebook/accept-driver", sense="S1")
    module_key = "D1.pulses.pi"
    with destination.library.edit() as library:
        library.set_module(module_key, pulse_spec())

    destination.parameters.description = "unsaved description"
    destination.library.modules[module_key] = pulse_spec(gain=0.5)
    destination.aliases["drive"] = "unsaved_driver"

    saved = exp.save_run(destination, source=source)
    destination.parameters.save()
    destination.library.save()
    destination.aliases.save()
    saved.save()

    native = next(path for path in saved.paths if path.name == "data.h5")
    restored = exp.load(native)
    assert restored.cfg == source.cfg
    metadata = metadata_from_container(load(native))
    assert metadata.snapshot.point == "other"
    assert metadata.parameter_snapshot is not None
    assert metadata.parameter_snapshot.point.value("general.description") == (
        "committed description"
    )
    recorded_library = LibrarySnapshot.from_content(metadata.parameter_snapshot.library)
    assert recorded_library.module_spec(module_key) == pulse_spec()
    recorded_aliases = metadata.parameter_snapshot.aliases
    assert isinstance(recorded_aliases, dict)
    assert list(recorded_aliases.items()) == list(aliases.aliases.items())


@pytest.mark.parametrize(
    ("rows", "error", "message"),
    [
        pytest.param("{drive: 42}", ValueError, "aliases", id="file-format"),
        pytest.param(
            "{drive: '$later.field'}", AliasSyntaxError, "earlier", id="file-syntax"
        ),
        pytest.param(
            "{drive: D1, sense: '$drive.missing'}",
            RoleResolutionError,
            "missing",
            id="unreadable-link",
        ),
    ],
)
def test_invalid_destination_aliases_fail_before_writing_outputs(
    accept_point: DocumentSet,
    ledger: RecordsLedger,
    tmp_path: Path,
    rows: str,
    error: type[Exception],
    message: str,
) -> None:
    source_path(accept_point.parameters).with_name("aliases.yaml").write_text(
        f'format: zcu.aliases\nformat_version: "1.0"\naliases: {rows}\n'
    )
    accept_point.aliases.refresh()
    exp = experiment()
    source = exp.run(SavingCfg())

    with pytest.raises(error, match=message):
        exp.save_run(accept_point, source=source)

    assert not (tmp_path / "Database" / "entry").exists()
    assert not ledger.events()


def test_invalid_alias_override_fails_before_writing_outputs(
    alias_point: DocumentSet, ledger: RecordsLedger, tmp_path: Path
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())

    with pytest.raises(AliasSyntaxError, match="nonempty component identifier"):
        exp.save_run(alias_point, source=source, aliases={"qubit": "$resonator"})

    assert not (tmp_path / "Database" / "entry").exists()
    assert not ledger.events()


def test_ledger_append_failure_propagates_after_files_are_written(
    point: DocumentSet,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    original = RecordsLedger.append

    def reject_saved(
        self: RecordsLedger,
        event: LedgerEvent,
        *,
        record: JsonObject | None = None,
    ) -> None:
        if event.kind == "saved":
            raise OSError("ledger unavailable")
        original(self, event, record=record)

    monkeypatch.setattr(RecordsLedger, "append", reject_saved)
    with pytest.raises(OSError, match="ledger unavailable"):
        exp.save_run(point, source=source)
    native = (
        tmp_path
        / "Database"
        / "entry"
        / "runs"
        / f"test.saving_{exp.acquisition_for(source).run_id}"
        / "data.h5"
    )
    assert (
        metadata_from_container(load(native)).run_id
        == exp.acquisition_for(source).run_id
    )


@pytest.mark.parametrize(
    "metadata", [{"stderr": 0.25}, {}, {"stderr": -1, "comment": ["caller", None]}]
)
def test_accept_writes_concrete_component_values_and_caller_metadata(
    accept_point: DocumentSet, ledger: RecordsLedger, metadata: YamlMap
) -> None:
    with accept_point.aliases.edit() as aliases:
        aliases["general"] = "unused"
    with accept_point.parameters.edit() as draft:
        draft.set_meta("D1.rate", {"stderr": 9.0, "stale": True})
        draft.set_meta("general.description", {"comment": "kept"})
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(accept_point, source=source)
    event_id = saved.accept(
        parameter={
            "D1.rate": (1250.0, metadata),
            "general.description": "accepted fit",
        },
    )
    event = ledger.get(event_id).event
    assert event.kind == "accepted"
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.run_id == saved.run_id
    assert [(write.path, write.value) for write in event.payload.writes] == [
        ("D1.rate", 1250.0),
        ("general.description", "accepted fit"),
    ]
    accept_point.parameters.refresh()
    assert accept_point.parameters.D1.rate == 1250.0
    assert accept_point.parameters.D2.rate == 2000.0
    assert accept_point.parameters.description == "accepted fit"
    assert accept_point.parameters.meta("D1.rate") == metadata
    assert accept_point.parameters.meta("general.description") == {"comment": "kept"}


def test_accept_preserves_json_containers_and_existing_metadata(
    point: DocumentSet, ledger: RecordsLedger
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(point, source=source)
    with point.parameters.edit() as draft:
        draft.set_meta("general.ext.series", {"comment": "kept"})
    event_id = saved.accept(
        parameter={"general.ext": {"series": [1, 2], "optional": None}}
    )
    point.parameters.refresh()
    assert point.parameters.general.ext.series == [1, 2]
    assert point.parameters.general.ext.optional is None
    event = ledger.get(event_id).event
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.writes[0].value == {"series": [1, 2], "optional": None}
    assert point.parameters.meta("general.ext.series") == {"comment": "kept"}


def test_accept_keeps_original_point_and_run_after_later_acquisition(
    accept_point: DocumentSet, tmp_path: Path, ledger: RecordsLedger
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(accept_point, source=source)
    entry = ResultEntry.open(
        "entry",
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    )
    entry.new_point("other", description="untouched")
    other_point = entry.documents("other")
    next_source = exp.run(SavingCfg(gain=3.0))
    next_saved = exp.save_run(other_point, source=next_source)
    event_id = saved.accept(parameter={"D1.rate": 1500.0})
    assert accept_point.parameters.D1.rate == 1500.0
    assert accept_point.parameters.D2.rate == 2000.0
    assert other_point.parameters.description == "untouched"
    event = ledger.get(event_id).event
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.run_id == saved.run_id
    assert event.payload.run_id != next_saved.run_id


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({}, "nonempty"),
        ({"general.ext.flux_value": float("nan")}, "strict JSON"),
        ({"general.ext.flux_value": float("inf")}, "strict JSON"),
        ({"general.ext.flux_value": (1.0, 0.25)}, "dictionary"),
        ({"general.ext.flux_value": (1.0, None)}, "dictionary"),
        ({"general.ext.flux_value": (1.0, {"bad": (1, 2)})}, "bad"),
    ],
)
def test_accept_rejects_invalid_input_without_point_writes(
    point: DocumentSet,
    ledger: RecordsLedger,
    values: Mapping[str, JsonValue | tuple[JsonValue, YamlMap]],
    message: str,
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(point, source=source)
    before = ledger.events()
    before_point = snapshot(point.parameters)
    with pytest.raises(ValueError, match=message):
        saved.accept(parameter=values)
    assert ledger.events() == before
    assert point.parameters.description == "save-time context"
    assert snapshot(point.parameters) == before_point


def test_accept_schema_failure_keeps_event_and_rolls_back_point_group(
    accept_point: DocumentSet, ledger: RecordsLedger
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(accept_point, source=source)
    before_point = snapshot(accept_point.parameters)
    with pytest.raises(writeback.WritebackApplyError) as caught:
        saved.accept(
            parameter={
                "general.description": "candidate",
                "D1.rate": "not a number",
                "D2.rate": 3000.0,
            },
            module={"D1.pulses.pi": pulse_spec()},
        )
    event = ledger.events()[-1]
    assert event.kind == "accepted"
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.run_id == saved.run_id
    assert event.payload.writes[1].value == "not a number"
    assert caught.value.event_id == event.id
    assert caught.value.applied == 0
    assert caught.value.result.committed == ()
    assert isinstance(caught.value.__cause__, ValueError)
    assert "rate" in str(caught.value.__cause__)
    accept_point.parameters.refresh()
    assert snapshot(accept_point.parameters) == before_point
    binding = capture_storage(accept_point.parameters)
    entry = ResultEntry.open(
        binding.entry_name,
        result_root=binding.result_path.parent,
        database_root=binding.database_path.parent,
    )
    assert entry.library(binding.point).snapshot().module_keys() == ()


def test_accept_commit_validator_error_propagates_and_keeps_event(
    point: DocumentSet, tmp_path: Path, ledger: RecordsLedger
) -> None:
    failure = RuntimeError("point validation rejected the fit")

    def reject_fit(document: ParameterDocument) -> None:
        if document.general.description == "candidate":
            raise failure

    path = source_path(point.parameters)

    bound = ParameterView(
        DocumentStore(
            path,
            ParameterDocument,
            format="zcu.parameter-container",
            supported_version=PARAMETER_VERSION,
            validate=reject_fit,
        ),
        path,
        result_root=tmp_path / "results",
        database_root=tmp_path / "Database",
    )
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(replace(point, parameters=ParameterFile(bound)), source=source)
    before_point = snapshot(bound)
    with pytest.raises(writeback.WritebackApplyError) as caught:
        saved.accept(parameter={"general.description": "candidate"})
    assert caught.value.__cause__ is failure
    assert caught.value.applied == 0
    assert caught.value.event_id == ledger.events()[-1].id
    assert ledger.events()[-1].kind == "accepted"
    bound.refresh()
    assert bound.description == "save-time context"
    assert snapshot(bound) == before_point


@pytest.mark.parametrize("failure_type", [IsADirectoryError, PermissionError])
def test_accept_ledger_error_propagates_without_point_writes(
    point: DocumentSet, tmp_path: Path, failure_type: type[OSError]
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(point, source=source)
    before_point = snapshot(point.parameters)
    path = tmp_path / "results" / "entry" / "records" / "ledger.jsonl"
    path.unlink()
    path.mkdir()
    failure = failure_type("ledger cannot be opened")
    original_open = Path.open

    def open_path(
        file: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str] | IO[bytes]:
        if file == path:
            raise failure
        return original_open(file, mode, buffering, encoding, errors, newline)

    # The filesystem reports EISDIR on POSIX and EACCES on Windows.
    with (
        patch.object(Path, "open", open_path),
        pytest.raises(failure_type) as caught,
    ):
        saved.accept(parameter={"general.description": "candidate"})
    assert caught.value is failure
    point.parameters.refresh()
    assert point.parameters.description == "save-time context"
    assert snapshot(point.parameters) == before_point


def pulse_spec(*, gain: float = 0.25) -> PulseSpec:
    return PulseSpec(
        ch=0, nqz=1, freq=100.0, gain=gain, waveform=ConstWaveformCfg(length=0.05)
    )


def test_accept_rejects_calibration_from_a_different_run_before_writing(
    point: DocumentSet, ledger: RecordsLedger
) -> None:
    exp = experiment()
    first = exp.run(SavingCfg())
    saved = exp.save_run(point, source=first)
    second = exp.run(SavingCfg(gain=2.0))
    before = ledger.events()

    with pytest.raises(ValueError, match="source run"):
        saved.accept(source=second, module={"Drive.pulses.pi": pulse_spec()})
    assert ledger.events() == before
    assert not point.library.modules

    saved.accept(source=first, module={"Drive.pulses.pi": pulse_spec()})
    assert point.library.modules["Drive.pulses.pi"] == pulse_spec()


@pytest.mark.parametrize("document", ["parameters", "library"])
def test_accept_with_open_destination_edit_leaves_no_accepted_event(
    accept_point: DocumentSet, ledger: RecordsLedger, document: str
) -> None:
    exp = experiment()
    saved = exp.save_run(accept_point, source=exp.run(SavingCfg()))
    before = ledger.events()
    if document == "parameters":
        accept_point.parameters.D1.rate = 3000.0
        with pytest.raises(ValueError, match="Finish the destination document edit"):
            saved.accept(parameter={"D1.rate": 1500.0})
    else:
        accept_point.library.modules["D1.pulses.pi"] = pulse_spec(gain=0.1)
        with pytest.raises(ValueError, match="Finish the destination document edit"):
            saved.accept(module={"D1.pulses.pi": pulse_spec()})
    assert ledger.events() == before


def test_accept_writes_parameter_module_waveform_with_one_event(
    accept_point: DocumentSet, tmp_path: Path, ledger: RecordsLedger
) -> None:
    exp = experiment()
    source = exp.run(SavingCfg())
    saved = exp.save_run(accept_point, source=source)
    exp.run(SavingCfg(gain=2.0))
    pulse = pulse_spec()
    waveform = ConstWaveformCfg(length=0.075)
    before = len(ledger.events())
    event_id = saved.accept(
        parameter={"D1.rate": (1500.0, {"stderr": 0.5})},
        module={"D1.pulses.pi": pulse},
        waveform={"D1.waveforms.base": waveform},
    )
    assert len(ledger.events()) == before + 1
    event = ledger.get(event_id).event
    assert isinstance(event.payload, AcceptedPayload)
    assert [(w.path, w.value) for w in event.payload.writes] == [
        ("D1.rate", 1500.0),
        ("D1.pulses.pi", pulse.to_dict()),
        ("D1.waveforms.base", waveform.to_dict()),
    ]
    assert event.origin == "notebook"
    assert event.payload.run_id == saved.run_id
    assert event.payload.source is None
    entry = ResultEntry.open(
        "entry", result_root=tmp_path / "results", database_root=tmp_path / "Database"
    )
    library = entry.library("sweet").snapshot()
    assert library.module_spec("D1.pulses.pi") == pulse
    assert library.waveform_spec("D1.waveforms.base") == waveform
    assert accept_point.parameters.D1.rate == 1500.0
    assert accept_point.parameters.meta("D1.rate") == {"stderr": 0.5}


@pytest.mark.parametrize("family", ["module", "waveform"])
def test_accept_library_only_is_nonempty(
    accept_point: DocumentSet, tmp_path: Path, family: str
) -> None:
    exp = experiment()
    saved = exp.save_run(accept_point, source=exp.run(SavingCfg()))
    if family == "module":
        saved.accept(module={"D1.pulses.pi": pulse_spec()})
    else:
        saved.accept(waveform={"D1.waveforms.base": ConstWaveformCfg(length=0.1)})
    entry = ResultEntry.open(
        "entry", result_root=tmp_path / "results", database_root=tmp_path / "Database"
    )
    library = entry.library("sweet").snapshot()
    if family == "module":
        assert library.module_keys() == ("D1.pulses.pi",)
    else:
        assert library.waveform_keys() == ("D1.waveforms.base",)


def test_accept_library_failure_keeps_point_and_rolls_back_library_group(
    accept_point: DocumentSet, tmp_path: Path, ledger: RecordsLedger
) -> None:
    exp = experiment()
    saved = exp.save_run(accept_point, source=exp.run(SavingCfg()))
    before = len(ledger.events())
    with pytest.raises(writeback.WritebackApplyError) as caught:
        saved.accept(
            parameter={"D1.rate": 1700.0},
            module={
                "D1.pulses.good": pulse_spec(),
                "D1.pulses.bad": PulseReadoutSpec(
                    gen_ch=0,
                    nqz=1,
                    gain=0.1,
                    waveform=ConstWaveformCfg(length=1.0),
                    ro_ch=0,
                    ro_length=0.1,
                    freq=100.0,
                ),
                "D1.pulses.later": pulse_spec(gain=0.5),
            },
            waveform={"D1.waveforms.later": ConstWaveformCfg(length=0.1)},
        )
    assert len(ledger.events()) == before + 1
    accept_point.parameters.refresh()
    assert accept_point.parameters.D1.rate == 1700.0
    entry = ResultEntry.open(
        "entry", result_root=tmp_path / "results", database_root=tmp_path / "Database"
    )
    library = entry.library("sweet").snapshot()
    assert library.module_keys() == ()
    assert caught.value.event_id == ledger.events()[-1].id
    assert caught.value.applied == 1
    assert [
        (item.index, item.path, item.value) for item in caught.value.result.committed
    ] == [(0, "D1.rate", 1700.0)]
    assert isinstance(caught.value.__cause__, ValueError)
    assert "Wrong module family" in str(caught.value.__cause__)
    assert library.waveform_keys() == ()
    event = ledger.events()[-1]
    assert event.kind == "accepted"
    assert isinstance(event.payload, AcceptedPayload)
    assert event.payload.run_id == saved.run_id
    assert [item.path for item in event.payload.writes] == [
        "D1.rate",
        "D1.pulses.good",
        "D1.pulses.bad",
        "D1.pulses.later",
        "D1.waveforms.later",
    ]


def test_accept_rejects_empty_writeback_before_ledger(
    point: DocumentSet, ledger: RecordsLedger
) -> None:
    exp = experiment()
    saved = exp.save_run(point, source=exp.run(SavingCfg()))
    before = ledger.events()
    with pytest.raises(ValueError, match="nonempty"):
        saved.accept()
    with pytest.raises(ValueError, match="nonempty"):
        saved.accept(parameter={}, module={}, waveform={}, records={})
    assert ledger.events() == before
    assert point.parameters.description == "save-time context"
