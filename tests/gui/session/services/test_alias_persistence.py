"""Point-local authored aliases through public storage and session seams."""

from collections.abc import Generator
from hashlib import sha256
from pathlib import Path

import pytest
from zcu_tools.gui.event_bus import BaseEventBus
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.session.events import (
    AliasesChangedPayload,
    EntryDocumentsChangedPayload,
)
from zcu_tools.gui.session.services.context import ContextService
from zcu_tools.gui.session.state import SessionState
from zcu_tools.gui.session.types import SessionEnv
from zcu_tools.resources.entry import ResultEntry, RoleResolutionError
from zcu_tools.resources.entry.aliases import AliasValue, EntryAliases
from zcu_tools.resources.entry.errors import AliasSyntaxError
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.gui._context_reads import capture_focus
from tests.resources.entry.fakes import register_fakes, registry_state, restore_registry

PRESET = {"driver": "", "sense": "$driver.sense"}
AUTHORED = {"driver": "Q1", "sense": "$driver.sense", "spare": ""}


@pytest.fixture(autouse=True)
def registered_models() -> Generator[None]:
    before = registry_state()
    try:
        register_fakes()
        installed = registry_state()
        yield
        assert registry_state() == installed
    finally:
        restore_registry(before)


def service(bus: BaseEventBus | None = None) -> ContextService:
    return ContextService(
        SessionState(SessionEnv(parameters=None, soc=None, soccfg=None)),
        bus if bus is not None else BaseEventBus(),
        bind_assets=ArbWaveformDatabase.info_at,
    )


def entry_at(root: Path, name: str = "entry") -> ResultEntry:
    entry = ResultEntry.create(
        name, result_root=root / "result", database_root=root / "Database"
    )
    entry.parameters().add_component("Q1", kind="fake/drive/a", rate=4300.0, sense="R1")
    entry.parameters().add_component("R1", kind="fake/sensor", rate=6500.0)
    entry.new_point("first")
    return entry


def write_table(entry: ResultEntry, body: str, *, version: str = "1.0") -> None:
    (entry.result_path / "points" / "first" / "aliases.yaml").write_text(
        f'format: zcu.aliases\nformat_version: "{version}"\naliases: {body}\n',
        encoding="utf-8",
    )


def test_apply_translates_alias_syntax_error(tmp_path: Path) -> None:
    context = service()
    context.install_entry(entry_at(tmp_path))

    with pytest.raises(
        InvalidInputError, match="Alias 'driver' must reference an earlier row's field"
    ) as caught:
        context.apply_aliases({"driver": "$driver.sense"})

    assert caught.value.reason_code == "alias_invalid"
    assert isinstance(caught.value.__cause__, AliasSyntaxError)


def test_list_apply_reopen_capture_storage_and_failed_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = entry_at(tmp_path)
    context = service()
    context.install_entry(entry)
    context.use_point("first")
    rows = {"driver": "Q1", "participants": ["$driver.sense", "Q1"]}
    try:
        context.apply_aliases(rows, point=context.current_point_label())
    except (AttributeError, ValueError) as error:
        pytest.fail(f"Apply must save an ordered alias list: {error}")
    captured = capture_focus(context)
    assert captured.value("$participants") == ["R1", "Q1"]
    assert captured.lookup_point("$participants").value == ["R1", "Q1"]
    assert captured.alias_names()["participants"] == ["R1", "Q1"]
    with pytest.raises(RoleResolutionError, match="list"):
        captured.resolve_path("$participants.rate")
    assert captured.resolved_aliases()[1].resolved == ["R1", "Q1"]
    context.use_point("first")
    assert context.get_aliases(point=context.current_point_label()) == rows
    assert entry.aliases(point="first").read().require_valid().aliases[
        "participants"
    ] == [
        "$driver.sense",
        "Q1",
    ]
    events: list[AliasesChangedPayload] = []
    context_bus = BaseEventBus()
    fresh = service(context_bus)
    fresh.install_entry(entry)
    fresh.use_point("first")
    context_bus.subscribe(AliasesChangedPayload, events.append)
    old_file = (entry.result_path / "points/first/aliases.yaml").read_bytes()

    def fail_replace(source: Path, destination: Path) -> Path:
        raise OSError("synthetic list save failure")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="synthetic list save failure"):
            fresh.apply_aliases(
                {"participants": ["Q1"]}, point=fresh.current_point_label()
            )
    assert fresh.get_aliases(point=fresh.current_point_label()) == rows
    assert (entry.result_path / "points/first/aliases.yaml").read_bytes() == old_file
    assert events == []
    context.apply_aliases({"participants": []}, point=context.current_point_label())
    with pytest.raises(RoleResolutionError, match="not bound"):
        capture_focus(context).value("$participants")
    assert captured.value("$participants") == ["R1", "Q1"]
    context.use_point("first")
    assert context.get_aliases(point=context.current_point_label()) == {
        "participants": []
    }
    assert entry.aliases(point="first").read().require_valid().aliases == {
        "participants": []
    }


def test_file_revisions_are_installed_snapshots_and_alias_writes_publish_after_disk(
    tmp_path: Path,
) -> None:
    context = service()
    assert hasattr(context, "get_file_revisions"), "Context needs point-file revisions"
    assert context.get_file_revisions() == ()
    entry = entry_at(tmp_path)
    context.install_entry(entry)
    assert len(context.get_file_revisions()) == 3
    context.use_point("first")
    files = context.get_file_revisions()
    assert [item.document for item in files] == ["parameters", "library", "aliases"]
    assert all(item.path.is_absolute() for item in files)
    assert files[2].revision is None
    for item in files[:2]:
        assert item.revision == sha256(item.path.read_bytes()).hexdigest()
    context.apply_aliases(AUTHORED, point=context.current_point_label())
    installed = context.get_file_revisions()
    assert installed[:2] == files[:2]
    assert installed[2].revision == sha256(installed[2].path.read_bytes()).hexdigest()
    assert entry.aliases(point="first").read().require_valid().aliases["driver"] == "Q1"
    write_table(entry, "{}")
    assert context.get_file_revisions() == installed
    context.use_point("first")
    assert context.get_file_revisions()[2].revision != installed[2].revision
    context.clear_context()
    assert context.get_file_revisions() == ()


def test_entry_alias_apply_updates_installed_revision_without_changing_point(
    tmp_path: Path,
) -> None:
    context = service()
    entry = entry_at(tmp_path)
    context.install_entry(entry)
    context.use_point("first")
    active = capture_focus(context)
    captured = context.read_context(point=None)
    files = context.get_installed_file_revisions()

    context.apply_aliases(AUTHORED, point=None)

    assert context.get_aliases(point=None) == AUTHORED
    assert context.read_context(point=None).value("$driver.rate") == 4300.0
    assert context.get_aliases(point=context.current_point_label()) == {}
    assert capture_focus(context).document() == active.document()
    assert captured.resolved_aliases() == ()
    installed = context.get_installed_file_revisions()
    assert installed[:5] == files[:5]
    assert installed[5].revision == sha256(installed[5].path.read_bytes()).hexdigest()
    assert entry.aliases().read().require_valid().aliases["driver"] == "Q1"
    assert entry.aliases(point="first").read().require_valid().aliases == {}


def test_entry_alias_first_write_rejects_external_creation_without_success_fact(
    tmp_path: Path,
) -> None:
    entry = entry_at(tmp_path)
    events: list[EntryDocumentsChangedPayload] = []
    bus = BaseEventBus()
    context = service(bus)
    context.install_entry(entry)
    context.use_point("first")
    bus.subscribe(EntryDocumentsChangedPayload, events.append)
    entry.aliases().save(EntryAliases(aliases={"external": "R1"}))

    with pytest.raises(FailedPreconditionError) as failure:
        context.apply_aliases(AUTHORED, point=None)

    assert failure.value.reason_code == "revision_mismatch"
    assert events == []
    assert context.get_aliases(point=None) == {}
    assert context.get_installed_file_revisions()[5].revision is None
    assert entry.aliases().read().require_valid().aliases == {"external": "R1"}


def test_saved_table_loads_in_order_without_filling_empty_rows(tmp_path: Path) -> None:
    entry = entry_at(tmp_path)
    write_table(
        entry, '\n  spare: ""\n  driver: Q1\n  sense: $driver.sense', version="1.8"
    )
    context = service()
    context.install_entry(entry)
    context.use_point("first")
    assert list(context.get_aliases(point=context.current_point_label()).items()) == [
        ("spare", ""),
        ("driver", "Q1"),
        ("sense", "$driver.sense"),
    ]
    write_table(entry, "{}")
    context.install_entry(entry)
    context.use_point("first")
    assert context.get_aliases(point=context.current_point_label()) == {}
    write_table(entry, '\n  driver: ""\n  sense: $driver.sense')
    context.install_entry(entry)
    context.use_point("first")
    assert context.get_aliases(point=context.current_point_label()) == PRESET


def test_switch_point_reloads_local_table_without_global_or_preset_fallback(
    tmp_path: Path,
) -> None:
    entry = entry_at(tmp_path)
    entry.new_point("second")
    entry.aliases().save(EntryAliases(aliases={"global_only": "Q1"}))
    entry.aliases(point="second").save(EntryAliases(aliases={"driver": "R1"}))
    context = service()
    context.install_entry(entry)
    assert context.get_aliases(point=context.current_point_label()) == {
        "global_only": "Q1"
    }
    context.use_point("first")
    assert context.get_aliases(point=context.current_point_label()) == {}
    context.apply_aliases(AUTHORED, point=context.current_point_label())
    context.use_point("second")
    assert context.get_aliases(point=context.current_point_label()) == {"driver": "R1"}
    assert capture_focus(context).value("$driver.rate") == 6500.0
    context.use_point("first")
    assert context.get_aliases(point=context.current_point_label()) == AUTHORED


@pytest.mark.parametrize(
    "body,version,expected_error",
    [
        ("[]", "1.0", ValueError),
        ("\n  driver: null", "1.0", ValueError),
        ("\n  driver: 7", "1.0", ValueError),
        ("\n  driver: $sense.rate\n  sense: R1", "1.0", InvalidInputError),
        ("{}", "2.0", ValueError),
    ],
)
def test_bad_alias_file_isolated_until_consumed_and_repaired(
    tmp_path: Path, body: str, version: str, expected_error: type[Exception]
) -> None:
    context = service()
    first = entry_at(tmp_path, "one")
    context.install_entry(first)
    context.use_point("first")
    entry = first
    entry.new_point("second")
    (entry.result_path / "points" / "second" / "aliases.yaml").write_text(
        f'format: zcu.aliases\nformat_version: "{version}"\naliases: {body}\n',
        encoding="utf-8",
    )
    target = context.use_point("second")
    captured = capture_focus(context)
    assert captured.value("Q1.rate") == 4300.0
    assert captured.library.module_keys() == ()
    context.set_parameter(target, "Q1.rate", 4400.0)
    assert capture_focus(context).value("Q1.rate") == 4400.0
    with pytest.raises(expected_error) as failure:
        captured.resolve_path("$driver.rate")
    if isinstance(failure.value, InvalidInputError):
        assert failure.value.reason_code == "alias_invalid"
        notebook = entry.documents(point="second")
        assert notebook.parameters.Q1.rate == 4400.0
        assert notebook.library.snapshot().module_keys() == ()
        observed = notebook.aliases.read()
        assert isinstance(observed.error, AliasSyntaxError)
        with pytest.raises(AliasSyntaxError, match="earlier row") as notebook_failure:
            _ = notebook.aliases["driver"]
        assert notebook_failure.value is observed.error
        assert type(failure.value.__cause__) is type(notebook_failure.value)
        assert str(failure.value) == str(notebook_failure.value)
    source = entry.result_path / "points/second/aliases.yaml"
    invalid_bytes = source.read_bytes()
    revision = context.get_file_revisions()[2]
    assert revision.revision == sha256(invalid_bytes).hexdigest()
    entry.aliases(point="second").save(EntryAliases(aliases={"driver": "Q1"}))
    repaired = context.reload_file(source.resolve(), revision.revision)
    assert repaired.revision == sha256(source.read_bytes()).hexdigest()
    assert capture_focus(context).resolve_path("$driver.rate") == "Q1.rate"
    with pytest.raises(expected_error) as fixed_failure:
        captured.resolve_path("$driver.rate")
    assert fixed_failure.value is failure.value
    entry.aliases(point="second").save(EntryAliases(aliases={"driver": "R1"}))
    external = source.read_bytes()
    with pytest.raises(FailedPreconditionError) as conflict:
        context.reload_file(source.resolve(), revision.revision)
    assert conflict.value.reason_code == "revision_mismatch"
    assert source.read_bytes() == external


def test_apply_round_trip_entry_isolation_and_write_through_set(tmp_path: Path) -> None:
    first = entry_at(tmp_path, "one")
    second = entry_at(tmp_path, "two")
    context = service()
    context.install_entry(first)
    context.use_point("first")
    context.apply_aliases(AUTHORED, point=context.current_point_label())
    saved = first.aliases(point="first").read().require_valid()
    assert list(saved.aliases.items()) == [
        ("driver", "Q1"),
        ("sense", "$driver.sense"),
        ("spare", ""),
    ]
    context.apply_aliases({"transient": "Q1"}, point=context.current_point_label())
    assert first.aliases(point="first").read().require_valid().aliases == {
        "transient": "Q1"
    }
    reopened = ResultEntry.open(
        "one", result_root=tmp_path / "result", database_root=tmp_path / "Database"
    )
    fresh = service()
    fresh.install_entry(reopened)
    fresh.use_point("first")
    assert fresh.get_aliases(point=fresh.current_point_label()) == {"transient": "Q1"}
    fresh.install_entry(second)
    fresh.use_point("first")
    fresh.apply_aliases({}, point=fresh.current_point_label())
    assert second.aliases(point="first").read().require_valid().aliases == {}
    assert first.aliases().read().require_valid().aliases == {}
    fresh.install_entry(reopened)
    fresh.use_point("first")
    assert fresh.get_aliases(point=fresh.current_point_label()) == {"transient": "Q1"}
    fresh.install_entry(second)
    fresh.use_point("first")
    assert fresh.get_aliases(point=fresh.current_point_label()) == {}


def test_completed_alias_changes_persist_updates_additions_and_removals(
    tmp_path: Path,
) -> None:
    entry = entry_at(tmp_path)
    context = service()
    context.install_entry(entry)
    context.use_point("first")

    updated = {"qubit": "Q2"}
    context.apply_aliases(updated, point="first")
    assert entry.aliases("first").table.aliases == updated

    added = {"qubit": "Q2", "spare": ""}
    context.apply_aliases(added, point="first")
    assert list(entry.aliases("first").table.aliases.items()) == [
        ("qubit", "Q2"),
        ("spare", ""),
    ]

    context.apply_aliases(updated, point="first")
    fresh = service()
    fresh.install_entry(entry)
    fresh.use_point("first")
    assert fresh.get_aliases(point="first") == updated


@pytest.mark.parametrize(
    "draft",
    [
        {"qubit": "Q1", "": ""},
        {"qubit": "$missing.field"},
        {"qubit": "bad name", "resonator": "bad second"},
    ],
)
def test_rejected_alias_changes_preserve_bytes_and_installed_rows_until_repair(
    tmp_path: Path, draft: dict[str, AliasValue]
) -> None:
    entry = entry_at(tmp_path)
    entry.new_point("second")
    context = service()
    context.install_entry(entry)
    context.use_point("first")
    saved = {"qubit": "Q1", "resonator": "$qubit.sense"}
    context.apply_aliases(saved, point="first")
    path = entry.result_path / "points" / "first" / "aliases.yaml"
    original = path.read_bytes()

    with pytest.raises(InvalidInputError) as error:
        context.apply_aliases(draft, point="first")

    assert error.value.reason_code == "alias_invalid"
    assert path.read_bytes() == original
    assert context.get_aliases(point="first") == saved
    context.use_point("second")
    context.use_point("first")
    assert context.get_aliases(point="first") == saved

    context.apply_aliases({"qubit": "Q2"}, point="first")
    assert entry.aliases("first").table.aliases == {"qubit": "Q2"}


def test_apply_failure_preserves_file_rows_and_events_then_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bus = BaseEventBus()
    context = service(bus)
    entry = entry_at(tmp_path)
    context.install_entry(entry)
    context.use_point("first")
    context.apply_aliases(AUTHORED, point=context.current_point_label())
    events: list[AliasesChangedPayload] = []
    bus.subscribe(AliasesChangedPayload, events.append)

    def fail_replace(source: Path, destination: Path) -> Path:
        raise OSError("synthetic replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="synthetic replace failure"):
            context.apply_aliases({}, point=context.current_point_label())
    assert context.get_aliases(point=context.current_point_label()) == AUTHORED
    assert not events
    fresh = service()
    fresh.install_entry(entry)
    fresh.use_point("first")
    assert fresh.get_aliases(point=fresh.current_point_label()) == AUTHORED
    context.apply_aliases({}, point=context.current_point_label())
    assert context.get_aliases(point=context.current_point_label()) == {}
    assert len(events) == 1


def test_apply_without_entry_fails_without_changing_rows_or_an_unopened_entry(
    tmp_path: Path,
) -> None:
    context = service()
    entry = entry_at(tmp_path)
    entry.aliases().save(EntryAliases(aliases={"unopened": "Q1"}))
    with pytest.raises(FailedPreconditionError) as failure:
        context.apply_aliases(AUTHORED, point=context.current_point_label())
    assert failure.value.reason_code == "no_context"
    assert context.get_aliases(point=context.current_point_label()) == {}
    assert entry.aliases().read().require_valid().aliases == {"unopened": "Q1"}
    context.clear_context()
    assert context.get_aliases(point=context.current_point_label()) == {}


def test_invalid_apply_preserves_point_table(tmp_path: Path) -> None:
    context = service()
    entry = entry_at(tmp_path)
    context.install_entry(entry)
    context.use_point("first")
    with pytest.raises(InvalidInputError):
        context.apply_aliases(
            {"driver": "$later.rate"}, point=context.current_point_label()
        )
    assert entry.aliases(point="first").read().require_valid().aliases == {}
    assert context.get_aliases(point=context.current_point_label()) == {}


def test_missing_names_are_diagnosed_only_when_used(tmp_path: Path) -> None:
    context = service()
    entry = entry_at(tmp_path)
    write_table(entry, "\n  driver: Gone\n  flux_dev: MissingDevice")
    context.install_entry(entry)
    context.use_point("first")
    capture = capture_focus(context)
    assert capture.value("Q1.rate") == 4300.0
    assert capture.value("$driver") == "Gone"
    assert capture.value("$flux_dev") == "MissingDevice"
    with pytest.raises(RoleResolutionError, match="Unknown parameter namespace 'Gone'"):
        capture.value("$driver.rate")
    with pytest.raises(
        RoleResolutionError, match="Unknown parameter namespace 'MissingDevice'"
    ):
        capture.value("$flux_dev.rate")


def test_temporary_capture_and_historical_storage_stay_fixed(tmp_path: Path) -> None:
    """Regression guard: temporary overrides and capture isolation already work."""
    context = service()
    entry = entry_at(tmp_path, "one")
    context.install_entry(entry)
    context.use_point("first")
    context.apply_aliases(AUTHORED, point=context.current_point_label())
    capture = capture_focus(context)
    storage = context.capture_storage(capture)
    temporary = context.read_context(
        aliases={"driver": "R1"}, point=context.current_point_label()
    )
    assert temporary.value("$driver.rate") == 6500.0
    assert context.get_aliases(point=context.current_point_label()) == AUTHORED
    context.install_entry(entry_at(tmp_path, "two"))
    assert capture.value("$driver.rate") == 4300.0
    assert context.capture_storage(capture) == storage
    assert storage.entry_name == entry.result_path.name
