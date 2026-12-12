"""Strict authored alias data and entry-owned YAML persistence."""

from collections.abc import Callable, Generator, Iterator, MutableMapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from filelock import FileLock
from pydantic import BaseModel, ConfigDict, TypeAdapter
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from zcu_tools.format_version import FormatVersion, YamlMap, validate_header
from zcu_tools.utils import atomic_replace

from ..document_store import ConflictError, DocumentRevision
from ..file_lock import lock_path_for

if TYPE_CHECKING:
    from .alias_table import AliasTable

type AliasValue = str | list[str]
"""An authored or resolved scalar name or ordered name list; empty means unbound."""


class EntryAliases(BaseModel):
    """A global or point authored insertion-ordered alias table, not resolved names.

    aliases maps names to raw scalar bindings or ordered lists in authored order.
    An empty string is unbound; $ links keep their original text. An empty
    mapping is an explicitly saved empty table, distinct from a missing file.
    Non-string keys or elements raise ValidationError; null/numbers never coerce.
    This model checks shape only. File codecs use AliasTable to check syntax
    and backward links. Component resolution is not part of file I/O.
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    aliases: dict[str, AliasValue]


@dataclass(frozen=True)
class AliasReadResult:
    """One raw-byte observation, including a deferred content failure.

    aliases is the parsed table, or an empty table for missing/invalid content.
    revision hashes the exact observed bytes, including invalid content; None
    means absent only. error is the original decoding, header, schema or alias
    syntax exception, or None for a valid table or missing file. Callers must
    raise error before consuming aliases. Filesystem errors other than absence
    are not deferred.
    """

    aliases: EntryAliases
    revision: DocumentRevision
    _table: "AliasTable" = field(repr=False, compare=False)
    error: Exception | None = None

    def require_valid(self) -> EntryAliases:
        """Return the authored data or raise the deferred content error."""
        if self.error is not None:
            raise self.error
        return self.aliases

    def require_table(self) -> "AliasTable":
        """Copy the already validated table, or raise the deferred content error."""
        if self.error is not None:
            raise self.error
        return deepcopy(self._table)


class _AliasRows(MutableMapping[str, AliasValue]):
    """Share validated, isolated row access between a file and its edit block."""

    def __init__(
        self,
        read: Callable[[], dict[str, AliasValue]],
        write: Callable[[], dict[str, AliasValue]],
    ) -> None:
        self._read_rows = read
        self._write_rows = write

    def __getitem__(self, key: str) -> AliasValue:
        """Read a detached authored row, raising KeyError for a missing name."""
        return deepcopy(self._read_rows()[key])

    def __setitem__(self, key: str, value: AliasValue) -> None:
        """Validate and stage the authored row without writing the file."""
        validated = EntryAliases.model_validate({"aliases": {key: value}})
        self._write_rows()[key] = validated.aliases[key]

    def __delitem__(self, key: str) -> None:
        """Stage removal of an existing row; a missing name raises KeyError."""
        if key not in self._read_rows():
            raise KeyError(key)
        del self._write_rows()[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate authored names in the current mapping order."""
        return iter(self._read_rows())

    def __len__(self) -> int:
        """Return the number of currently authored rows."""
        return len(self._read_rows())


class AliasFile(_AliasRows):
    """An authored alias mapping bound to one global or point aliases.yaml.

    Construction reads only source, once. Missing files give an empty table and
    revision None. Format and alias syntax errors are deferred in read().error.
    Other I/O errors raise. Mapping writes stage changes on this handle until
    save(). Mapping reads use the staged values and copy any lists; assign a
    revised list to change its items. table and read() describe only the
    committed observation.
    """

    def __init__(
        self,
        source: Path,
        *,
        required_parameters: Path | None = None,
        check_replacement_revision: bool = False,
    ) -> None:
        """Bind source and optional parameter file required by writes.

        check_replacement_revision also applies the installed revision check to
        save(table). Manual edits and edit() always check their revision.
        """
        self._source = source
        self._required_parameters = required_parameters
        self._check_replacement_revision = check_replacement_revision
        self._observation = read_entry_aliases(source)
        self._draft: dict[str, AliasValue] | None = None
        self._editing = False
        super().__init__(self._values, self._manual_edit)

    def _values(self) -> dict[str, AliasValue]:
        if self._draft is not None:
            return self._draft
        return self._observation.require_valid().aliases

    def _manual_edit(self) -> dict[str, AliasValue]:
        if self._editing:
            raise RuntimeError("Use the alias mapping yielded by edit()")
        if self._draft is None:
            self._draft = self.table.aliases
        return self._draft

    @property
    def table(self) -> EntryAliases:
        """Copy the held authored table or raise its content error, without I/O."""
        return self._observation.require_valid().model_copy(deep=True)

    def read(self) -> AliasReadResult:
        """Return an isolated copy of the held observation, without I/O."""
        observed = self._observation
        return replace(observed, aliases=observed.aliases.model_copy(deep=True))

    def save(self, aliases: EntryAliases | None = None) -> DocumentRevision:
        """Validate and atomically save the staged table, retaining its order.

        Without aliases, unchanged values are a no-op and changed values require
        the observed file revision to match. Invalid ordered syntax raises
        AliasSyntaxError without writing. Conflicts, validation and I/O errors
        keep the manual draft. An explicit aliases argument replaces the complete
        table, including a known invalid file. For handles opened with a
        replacement revision check, it must match the observed revision.
        Explicit replacement cannot be combined with a manual draft. All writes
        require the bound point's parameter file to exist. Use the block's
        yielded mapping when edit() is active; calling save() there raises.
        """
        if self._editing:
            raise RuntimeError("edit() commits the yielded alias mapping on exit")
        if aliases is not None:
            if self._draft is not None:
                raise RuntimeError("Save the unsaved alias changes before replacement")
            expected = (
                self._observation.revision if self._check_replacement_revision else None
            )
            return self._commit(aliases, expected=expected)
        observed = self._observation
        if self._draft is None:
            return observed.revision
        revision = self._commit_edit(observed, self._draft)
        self._draft = None
        return revision

    @contextmanager
    def edit(self) -> Generator[MutableMapping[str, AliasValue]]:
        """Yield freshly read rows and commit them on successful block exit.

        Body, validation and I/O errors preserve the committed observation.
        Invalid ordered syntax raises AliasSyntaxError without writing.
        Changed rows require the same file revision at commit; an empty edit
        adopts the latest valid observation. Nested blocks or unsaved manual
        changes raise RuntimeError on entry.
        List values are detached, as in direct reads. Assign the revised list
        to change its items.
        """
        if self._editing:
            raise RuntimeError("Nested alias edits are not allowed")
        if self._draft is not None:
            raise RuntimeError("Save the unsaved alias changes before edit()")
        observed = read_entry_aliases(self._source)
        draft = observed.require_valid().model_copy(deep=True).aliases
        self._editing = True
        try:
            yield _AliasRows(lambda: draft, lambda: draft)
            self._commit_edit(observed, draft)
        finally:
            self._editing = False

    def _commit_edit(
        self, observed: AliasReadResult, draft: dict[str, AliasValue]
    ) -> DocumentRevision:
        if list(draft.items()) == list(observed.require_valid().aliases.items()):
            latest = read_entry_aliases(self._source)
            latest.require_valid()
            self._observation = latest
            return latest.revision
        return self._commit(EntryAliases(aliases=draft), expected=observed.revision)

    def _commit(
        self, aliases: EntryAliases, *, expected: DocumentRevision | None
    ) -> DocumentRevision:
        if (
            self._required_parameters is not None
            and not self._required_parameters.is_file()
        ):
            raise FileNotFoundError(self._required_parameters)
        copied = aliases.model_copy(deep=True)
        with FileLock(str(lock_path_for(self._source)), timeout=10.0):
            if expected is not None:
                current = read_entry_aliases(self._source).revision
                if current != expected:
                    raise ConflictError(
                        expected.path,
                        (),
                        expected.revision,
                        current.revision,
                        proposed=TypeAdapter(YamlMap).validate_python(
                            copied.model_dump()
                        ),
                    )
            observation = _write_entry_aliases(self._source, copied)
            self._observation = observation
        return observation.revision

    def refresh(self, *, strict: bool = False) -> bool:
        """Reread only this file; report ordered content or validity changes.

        Lax mode installs deferred format and syntax errors. Strict mode raises
        those errors without installation. I/O failures always retain the observation.
        Header/comment-only changes and missing/valid-empty transitions return
        False but update revision. Two invalid observations compare byte hashes.
        A manual or active block edit must finish before refresh.
        """
        if self._draft is not None or self._editing:
            raise RuntimeError("Finish the alias edit before refresh()")
        candidate = read_entry_aliases(self._source)
        if strict and candidate.error is not None:
            raise candidate.error
        previous = self._observation
        if previous.error is not None and candidate.error is not None:
            changed = previous.revision != candidate.revision
        elif previous.error is not None or candidate.error is not None:
            changed = True
        else:
            changed = list(previous.aliases.aliases.items()) != list(
                candidate.aliases.aliases.items()
            )
        self._observation = candidate
        return changed


def read_entry_aliases(source: Path) -> AliasReadResult:
    """Observe aliases once, retaining content errors and the same bytes hash.

    Missing source yields an empty table and revision=None. Invalid UTF-8,
    YAML, header, schema or alias syntax yields the original error with an empty
    table, not a valid fallback. Other I/O errors propagate. No files are written.
    """
    try:
        content = source.read_bytes()
    except FileNotFoundError:
        empty = EntryAliases(aliases={})
        return AliasReadResult(
            empty, DocumentRevision(source.resolve(), None), _alias_table(empty)
        )
    revision = DocumentRevision(source.resolve(), sha256(content).hexdigest())
    try:
        raw = YAML(typ="safe").load(content.decode("utf-8"))
        aliases = _parse_alias_document(raw, source=source)
        table = _alias_table(aliases)
    except (ValueError, YAMLError) as error:
        empty = EntryAliases(aliases={})
        return AliasReadResult(empty, revision, _alias_table(empty), error)
    return AliasReadResult(aliases, revision, table)


def load_entry_aliases(source: Path) -> EntryAliases | None:
    """Read source as zcu.aliases major 1, preserving authored mapping order.

    Return None only when source does not exist. Accept forward 1.x minors.
    Bad headers raise FormatError/VersionError; malformed structure or non-string
    elements raise ValidationError/ValueError or a YAML parser error. Invalid
    ordered syntax raises AliasSyntaxError. Other I/O failures propagate.
    No fallback, component lookup or file writes occur.
    """
    aliases, _ = load_entry_aliases_with_revision(source)
    return aliases


def load_entry_aliases_with_revision(
    source: Path,
) -> tuple[EntryAliases | None, DocumentRevision]:
    """Read and validate aliases and hash exactly those bytes in one read.

    Missing source returns (None, revision=None). Other failures propagate
    without a result, as load_entry_aliases does. No file writes occur.
    """
    result = read_entry_aliases(source)
    if result.error is not None:
        raise result.error
    return (
        None if result.revision.revision is None else result.aliases
    ), result.revision


def parse_entry_aliases(raw: object, *, source: Path) -> EntryAliases:
    """Validate an in-memory zcu.aliases 1.x document without resolving links.

    raw is an external document; source labels diagnostics. No I/O occurs.
    Preserve authored row/element order and strict strings, as load_entry_aliases does.
    Invalid headers, missing rows or non-string elements raise ValueError.
    Invalid ordered syntax raises AliasSyntaxError.
    """
    aliases = _parse_alias_document(raw, source=source)
    _alias_table(aliases)
    return aliases


def _parse_alias_document(raw: object, *, source: Path) -> EntryAliases:
    document = TypeAdapter(YamlMap).validate_python(raw, strict=True)
    validate_header(
        document,
        expected_format="zcu.aliases",
        supported_version=FormatVersion(1, 0),
        source=source,
    )
    if "aliases" not in document:
        raise ValueError(f"{source}: missing aliases mapping")
    return EntryAliases.model_validate({"aliases": document["aliases"]})


def _alias_table(aliases: EntryAliases) -> "AliasTable":
    # AliasTable uses this module's AliasValue; import after module initialization.
    from .alias_table import AliasRow, AliasTable

    return AliasTable(
        [AliasRow(name, value) for name, value in aliases.aliases.items()]
    )


def save_entry_aliases(destination: Path, aliases: EntryAliases) -> DocumentRevision:
    """Replace destination with zcu.aliases 1.0 and this authored table.

    The parent must exist. Validate strict scalar/list data and raise
    AliasSyntaxError for invalid ordered syntax before replacing any bytes.
    Write a sibling temporary, close it, then atomically replace the destination.
    I/O failures propagate and retain the old destination; cleanup removes the
    temporary. Return the version of the exact bytes written. No lock,
    multiwriter merge or power-loss guarantee is provided.
    """
    return _write_entry_aliases(destination, aliases).revision


def _write_entry_aliases(destination: Path, aliases: EntryAliases) -> AliasReadResult:
    validated = EntryAliases.model_validate(aliases.model_dump())
    table = _alias_table(validated)
    document = TypeAdapter(YamlMap).validate_python(
        {
            "format": "zcu.aliases",
            "format_version": "1.0",
            "aliases": validated.aliases,
        },
        strict=True,
    )
    rendered = StringIO()
    YAML(typ="rt").dump(document, rendered)
    content = rendered.getvalue().encode("utf-8")
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        atomic_replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    revision = DocumentRevision(destination.resolve(), sha256(content).hexdigest())
    return AliasReadResult(validated, revision, table)
