"""Global and point authored aliases through public entry and codec seams."""

import json
from pathlib import Path

import pytest
from zcu_tools.resources.document_store import ConflictError, DocumentRevision
from zcu_tools.resources.entry import ParameterView, ResultEntry, document_revision
from zcu_tools.resources.entry.aliases import (
    AliasReadResult,
    EntryAliases,
    load_entry_aliases,
    save_entry_aliases,
)
from zcu_tools.resources.entry.errors import AliasSyntaxError


@pytest.fixture
def authored() -> EntryAliases:
    return EntryAliases(aliases={"spare": "", "drive": "Q1", "sense": "$drive.sense"})


def test_alias_read_result_accepts_aliases_and_revision(
    tmp_path: Path, authored: EntryAliases
) -> None:
    revision = DocumentRevision(tmp_path / "aliases.yaml", "observed")
    result = AliasReadResult(authored, revision)

    assert result.revision == revision
    assert result.error is None
    assert result.require_valid() == authored


def test_alias_read_result_third_positional_argument_defers_the_original_error(
    tmp_path: Path,
) -> None:
    revision = DocumentRevision(tmp_path / "aliases.yaml", "observed")
    error = AliasSyntaxError("invalid alias")
    result = AliasReadResult(EntryAliases(aliases={}), revision, error)

    assert result.error is error
    with pytest.raises(AliasSyntaxError) as caught:
        result.require_valid()
    assert caught.value is error


def test_invalid_alias_assignment_leaves_no_pending_change(entry: ResultEntry) -> None:
    aliases = entry.aliases()
    invalid = json.loads("[7]")

    with pytest.raises(ValueError, match="readout"):
        aliases["readout"] = invalid

    with aliases.edit() as draft:
        draft["readout"] = "R1"
    assert aliases["readout"] == "R1"


def test_explicit_alias_replacement_checks_the_observed_revision(
    entry: ResultEntry,
) -> None:
    stale = entry.documents().aliases
    entry.aliases().save(EntryAliases(aliases={"drive": "Q1"}))

    with pytest.raises(ConflictError, match="aliases.yaml"):
        stale.save(EntryAliases(aliases={"drive": "Q2"}))
    assert entry.aliases()["drive"] == "Q1"


def test_alias_reads_detach_lists_in_a_with_edit(entry: ResultEntry) -> None:
    aliases = entry.documents().aliases
    aliases["qubits"] = ["Q1"]
    aliases.save()

    with aliases.edit() as draft:
        qubits = draft["qubits"]
        assert isinstance(qubits, list)
        qubits.append("Q2")
    assert aliases["qubits"] == ["Q1"]

    with aliases.edit() as draft:
        draft["qubits"] = qubits
    assert aliases["qubits"] == ["Q1", "Q2"]


def test_missing_global_aliases_are_empty_until_first_explicit_save(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    source = entry.result_path / "aliases.yaml"
    assert entry.aliases().table == EntryAliases(aliases={})
    handle = entry.aliases()
    aliases = handle.read().require_valid()
    revision = document_revision(handle)
    assert aliases.aliases == {}
    assert revision.revision is None
    assert entry.aliases().read().revision == revision
    assert not source.exists()

    written = entry.aliases().save(authored)
    restored_handle = entry.aliases()
    restored = restored_handle.read().require_valid()
    installed = document_revision(restored_handle)
    assert restored == authored
    assert installed == written
    assert installed.revision is not None


def test_missing_point_aliases_do_not_fall_back_to_global(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    entry.new_point("legacy")
    entry.aliases().save(authored)
    assert entry.aliases(point="legacy").read().require_valid() == EntryAliases(
        aliases={}
    )
    assert entry.aliases().read().require_valid() == authored


def test_direct_alias_edits_only_publish_on_save(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    entry.new_point("one")
    handle = entry.aliases("one")
    handle.save(authored)

    handle["drive"] = "Q2"
    handle["mux"] = ["Q2", "Q1"]
    del handle["spare"]

    assert dict(handle) == {
        "drive": "Q2",
        "sense": "$drive.sense",
        "mux": ["Q2", "Q1"],
    }
    assert handle.table == entry.aliases("one").table == authored
    handle.save()
    assert list(entry.aliases("one").items()) == list(handle.items())


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("drive", "$sense.drive", "earlier row"),
        ("invalid name", "Q1", "invalid name"),
    ],
)
def test_point_alias_save_rejects_invalid_syntax_without_writing(
    entry: ResultEntry, authored: EntryAliases, name: str, value: str, message: str
) -> None:
    entry.new_point("one")
    point = entry.documents(point="one")
    point.aliases.save(authored)
    path = entry.result_path / "points/one/aliases.yaml"
    before = path.read_bytes()

    point.aliases[name] = value
    with pytest.raises(AliasSyntaxError, match=message):
        point.aliases.save()

    assert path.read_bytes() == before
    assert point.aliases.table == authored
    assert point.aliases[name] == value


def test_alias_edit_rejects_invalid_syntax_without_writing(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    aliases = entry.documents().aliases
    aliases.save(authored)
    path = entry.result_path / "aliases.yaml"
    before = path.read_bytes()

    with pytest.raises(AliasSyntaxError, match="earlier row"), aliases.edit() as draft:
        draft["drive"] = "$sense.drive"

    assert path.read_bytes() == before
    assert aliases.table == authored


def test_alias_codec_save_rejects_invalid_syntax_without_writing(
    tmp_path: Path, authored: EntryAliases
) -> None:
    path = tmp_path / "aliases.yaml"
    save_entry_aliases(path, authored)
    before = path.read_bytes()

    with pytest.raises(AliasSyntaxError, match="invalid name"):
        save_entry_aliases(path, EntryAliases(aliases={"invalid name": "Q1"}))

    assert path.read_bytes() == before


def test_alias_edit_commits_on_normal_exit_and_aborts_on_error(
    entry: ResultEntry,
) -> None:
    handle = entry.aliases()

    def abort_edit() -> None:
        with handle.edit() as aliases:
            aliases["drive"] = "Q1"
            raise ValueError("abort")

    with pytest.raises(ValueError, match="abort"):
        abort_edit()
    assert not (entry.result_path / "aliases.yaml").exists()

    with handle.edit() as aliases:
        aliases["drive"] = "Q2"
        aliases["sense"] = "$drive.sense"
        assert not (entry.result_path / "aliases.yaml").exists()

    assert (
        list(handle.items())
        == list(entry.aliases().items())
        == [
            ("drive", "Q2"),
            ("sense", "$drive.sense"),
        ]
    )


def test_staged_alias_save_preserves_another_writers_change(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    handle = entry.aliases()
    handle.save(authored)
    handle["drive"] = "Q2"

    with pytest.raises(RuntimeError, match="unsaved"), handle.edit():
        pass
    entry.aliases().save(EntryAliases(aliases={"drive": "Q3"}))
    with pytest.raises(ConflictError, match="aliases.yaml"):
        handle.save()

    assert handle["drive"] == "Q2"
    assert handle.table == authored
    assert entry.aliases()["drive"] == "Q3"


def test_empty_alias_edit_adopts_the_latest_table(entry: ResultEntry) -> None:
    handle = entry.aliases()
    newer = EntryAliases(aliases={"drive": "Q3"})
    with handle.edit() as aliases:
        assert aliases == {}
        entry.aliases().save(newer)

    assert handle.table == newer


def test_alias_edit_conflict_preserves_committed_observation(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    handle = entry.aliases()
    handle.save(authored)
    newer = EntryAliases(aliases={"drive": "Q3"})

    def conflicting_edit() -> None:
        with handle.edit() as aliases:
            aliases["drive"] = "Q2"
            entry.aliases().save(newer)

    with pytest.raises(ConflictError, match="aliases.yaml"):
        conflicting_edit()
    assert handle.table == authored
    assert entry.aliases().table == newer


def test_alias_round_trip_keeps_global_and_points_independent(
    entry: ResultEntry, entry_roots: tuple[Path, Path], authored: EntryAliases
) -> None:
    entry.new_point("one")
    entry.new_point("two")
    entry.aliases().save(authored)
    point_table = EntryAliases(aliases={"drive": "Q2", "spare": ""})
    entry.aliases(point="one").save(point_table)
    loaded = entry.aliases(point="one").table
    assert list(loaded.aliases.items()) == [("drive", "Q2"), ("spare", "")]
    loaded.aliases["drive"] = "not persisted"
    results, database = entry_roots
    reopened = ResultEntry.open("entry", result_root=results, database_root=database)
    assert reopened.aliases(point="one").read().require_valid() == point_table
    assert reopened.aliases(point="two").read().require_valid() == EntryAliases(
        aliases={}
    )
    assert list(reopened.aliases().read().require_valid().aliases.items()) == list(
        authored.aliases.items()
    )
    reopened.aliases(point="one").save(EntryAliases(aliases={}))
    assert entry.aliases(point="one").read().require_valid() == EntryAliases(aliases={})
    assert entry.aliases().read().require_valid() == authored


@pytest.mark.parametrize("operation", ["load", "save"])
def test_point_alias_io_rejects_unsafe_labels(
    entry: ResultEntry, operation: str
) -> None:
    if operation == "load":
        with pytest.raises(ValueError, match="name"):
            entry.aliases(point="../escape").read().require_valid()
    else:
        with pytest.raises(ValueError, match="name"):
            entry.aliases(point="../escape").save(EntryAliases(aliases={}))


def test_point_alias_load_reads_only_the_selected_alias_file(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    directory = entry.result_path / "points" / "orphan"
    directory.mkdir()
    save_entry_aliases(directory / "aliases.yaml", authored)
    (directory / "parameters.yaml").write_text("broken: [")
    (directory / "library.yaml").write_text("broken: [")
    assert entry.aliases(point="orphan").read().require_valid() == authored
    assert entry.aliases(point="absent").read().require_valid() == EntryAliases(
        aliases={}
    )
    assert not (entry.result_path / "points/absent").exists()


def test_point_alias_save_needs_parameters_but_not_library(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    directory = entry.result_path / "points" / "partial"
    directory.mkdir()
    source = directory / "parameters.yaml"
    source.write_text("{}\n", encoding="utf-8")
    handle = entry.aliases("partial")
    written = handle.save(authored)
    assert handle.read().require_valid() == authored
    assert document_revision(handle) == written
    assert source.read_text(encoding="utf-8") == "{}\n"
    assert not (directory / "library.yaml").exists()
    source.unlink()
    before = (directory / "aliases.yaml").read_bytes()
    with pytest.raises(FileNotFoundError):
        handle.save(EntryAliases(aliases={}))
    assert handle.read().require_valid() == authored
    assert document_revision(handle) == written
    assert (directory / "aliases.yaml").read_bytes() == before
    with pytest.raises(FileNotFoundError):
        entry.aliases(point="absent").save(authored)
    assert not (entry.result_path / "points/absent").exists()


def test_point_aliases_accept_forward_minor_and_preserve_raw_rows(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    entry.new_point("one")
    source = entry.result_path / "points/one/aliases.yaml"
    source.write_text(
        'format: zcu.aliases\nformat_version: "1.8"\naliases:\n'
        '  spare: ""\n  drive: Q1\n  sense: $drive.sense\n',
        encoding="utf-8",
    )
    assert list(
        entry.aliases(point="one").read().require_valid().aliases.items()
    ) == list(authored.aliases.items())


@pytest.mark.parametrize(
    "version,body",
    [("2.0", "{}"), ("1.0", "[]"), ("1.0", "{drive: null}"), ("1.0", "{drive: 7}")],
)
def test_point_aliases_reject_invalid_documents_without_global_fallback(
    entry: ResultEntry, authored: EntryAliases, version: str, body: str
) -> None:
    entry.aliases().save(authored)
    entry.new_point("one")
    source = entry.result_path / "points/one/aliases.yaml"
    source.write_text(
        f'format: zcu.aliases\nformat_version: "{version}"\naliases: {body}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="aliases"):
        _ = entry.aliases(point="one").table
    assert entry.aliases().read().require_valid() == authored


def test_new_point_copies_global_aliases_only_at_creation(
    entry: ResultEntry, authored: EntryAliases
) -> None:
    entry.new_point("unseeded")
    assert (
        load_entry_aliases(entry.result_path / "points/unseeded/aliases.yaml") is None
    )
    entry.aliases().save(authored)
    entry.new_point("seeded")
    source = entry.result_path / "aliases.yaml"
    destination = entry.result_path / "points/seeded/aliases.yaml"
    assert load_entry_aliases(destination) == authored
    entry.aliases().save(EntryAliases(aliases={"drive": "Q2"}))
    assert load_entry_aliases(destination) == authored
    assert (
        load_entry_aliases(entry.result_path / "points/unseeded/aliases.yaml") is None
    )
    save_entry_aliases(destination, EntryAliases(aliases={}))
    assert load_entry_aliases(source) == EntryAliases(aliases={"drive": "Q2"})


@pytest.mark.parametrize("foreign", [False, True], ids=["same-entry", "cross-entry"])
@pytest.mark.parametrize("via_view", [False, True], ids=["label", "view"])
def test_clone_copies_published_source_point_aliases_not_either_global(
    entry: ResultEntry,
    entry_roots: tuple[Path, Path],
    authored: EntryAliases,
    foreign: bool,
    via_view: bool,
) -> None:
    results, database = entry_roots
    source_entry = (
        ResultEntry.create("source", result_root=results, database_root=database)
        if foreign
        else entry
    )
    source_view = source_entry.new_point("original")
    source_aliases = source_entry.result_path / "points/original/aliases.yaml"
    save_entry_aliases(source_aliases, authored)
    source_entry.aliases().save(EntryAliases(aliases={"drive": "source_global"}))
    entry.aliases().save(EntryAliases(aliases={"drive": "destination_global"}))
    clone_from: str | ParameterView = (
        source_view if via_view else ("source/original" if foreign else "original")
    )
    entry.new_point("cloned", mode="clone", clone_from=clone_from)
    destination = entry.result_path / "points/cloned/aliases.yaml"
    assert load_entry_aliases(destination) == authored
    save_entry_aliases(source_aliases, EntryAliases(aliases={"drive": "later_source"}))
    assert load_entry_aliases(destination) == authored
    save_entry_aliases(destination, EntryAliases(aliases={}))
    assert load_entry_aliases(source_aliases) == EntryAliases(
        aliases={"drive": "later_source"}
    )
    source_aliases.unlink()
    entry.new_point("missing", mode="clone", clone_from=clone_from)
    assert load_entry_aliases(entry.result_path / "points/missing/aliases.yaml") is None
    assert entry.aliases().read().require_valid() == EntryAliases(
        aliases={"drive": "destination_global"}
    )
