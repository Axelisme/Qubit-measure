"""Session alias observations and projections against a fixed capture."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass

from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.resources.document_store import DocumentRevision
from zcu_tools.resources.entry import alias_table
from zcu_tools.resources.entry.aliases import AliasReadResult, AliasValue
from zcu_tools.resources.entry.errors import AliasSyntaxError


@contextmanager
def alias_input_errors() -> Generator[None]:
    """Translate only alias syntax errors to session InvalidInputError(alias_invalid)."""
    try:
        yield
    except AliasSyntaxError as error:
        raise InvalidInputError(str(error), reason_code="alias_invalid") from error


def build_alias_table(
    aliases: Mapping[str, AliasValue] | Sequence[alias_table.AliasRow],
) -> alias_table.AliasTable:
    """Validate an alias mapping or authored rows in order without resolving links.

    Mapping keys are alias names and iteration order is preserved. Syntax
    failures raise InvalidInputError(alias_invalid) with the original message
    and AliasSyntaxError cause.
    """
    # ADR-0063: resources owns syntax; the GUI boundary classifies its failures.
    rows = (
        tuple(alias_table.AliasRow(name, value) for name, value in aliases.items())
        if isinstance(aliases, Mapping)
        else aliases
    )
    with alias_input_errors():
        return alias_table.AliasTable(rows)


@dataclass(frozen=True)
class ResolvedAliasRow:
    """One row projected from a fixed capture without consumer kind checks.

    alias and value preserve the authored name and binding in table order.
    resolved is a concrete name or ordered name list on success, otherwise None.
    error is None on success or the RoleResolutionError diagnostic on failure.
    Context source failures are not represented as rows; the whole read raises.
    """

    alias: str
    value: AliasValue
    resolved: AliasValue | None
    error: str | None = None


def scalar_alias_bindings(
    rows: Sequence[ResolvedAliasRow],
    required: Set[str],
    *,
    missing_message: Callable[[set[str]], str],
) -> dict[str, str]:
    """Admit scalar bindings from a fixed resolved-alias projection.

    rows comes from DocumentSetCapture.resolved_aliases(); required contains the
    consumer's placeholder names. Return all resolved scalar rows, without
    mutating the projection. Required lists raise InvalidInputError before
    missing checks. Absent, unbound and failed rows count as missing.
    Only when names are missing, call missing_message with their set to format
    the consumer's diagnostic, then raise InvalidInputError with that message.
    The callback formats text only; it does not decide admission.
    """
    lists = {row.alias for row in rows if isinstance(row.resolved, list)} & required
    if lists:
        raise InvalidInputError(
            f"Template aliases {', '.join(sorted(lists))} are lists; bind each to one name in Aliases"
        )
    bindings = {
        row.alias: row.resolved for row in rows if isinstance(row.resolved, str)
    }
    missing = set(required) - bindings.keys()
    if missing:
        raise InvalidInputError(missing_message(missing))
    return bindings


@dataclass(frozen=True)
class AliasSnapshot:
    """A session alias observation with syntax validation and deferred errors.

    table is usable only when error is None. revision is the observed raw-byte
    version, including invalid content, or None before a point is selected.
    error retains the original file-content or session-syntax failure. Consumers
    must raise it before using table; it is never a valid empty fallback.
    """

    table: alias_table.AliasTable
    revision: DocumentRevision | None = None
    error: Exception | None = None

    @property
    def rows(self) -> tuple[alias_table.AliasRow, ...]:
        """Return detached authored rows, or raise the original observation error."""
        if self.error is not None:
            raise self.error
        with alias_input_errors():
            return self.table.rows

    @classmethod
    def from_read(cls, result: AliasReadResult) -> AliasSnapshot:
        """Validate one owner observation without rereading or raising content errors.

        Preserve result.revision and its original error. For valid file content,
        validate AliasTable syntax/order and retain InvalidInputError on failure.
        Missing files produce an empty usable table. No I/O or writes occur.
        """
        table = alias_table.AliasTable()
        error = result.error
        if error is None:
            try:
                table = build_alias_table(result.aliases.aliases)
            except InvalidInputError as cause:
                error = cause
        return cls(table, result.revision, error)
