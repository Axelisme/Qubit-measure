"""Validate ordered alias rows and read them against a fixed point snapshot."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

from pydantic import TypeAdapter, ValidationError

from zcu_tools.format_version import YamlValue
from zcu_tools.resources.entry import RoleResolutionError, document_value
from zcu_tools.resources.entry.alias_reference import (
    AliasReference,
    is_public_identifier,
)
from zcu_tools.resources.entry.aliases import AliasValue
from zcu_tools.resources.entry.errors import AliasSyntaxError
from zcu_tools.resources.entry.schema import ParameterContent

if TYPE_CHECKING:
    from zcu_tools.resources.entry import RoleSpec
    from zcu_tools.resources.entry.schema import ParameterDocument


@dataclass(frozen=True)
class AliasRow:
    """One authored row in the ordered global alias table.

    alias is a public identifier, such as qubit or resonator. value is a
    concrete component or device identifier, an empty string for unbound, or a
    dotted reference beginning with $, such as $qubit.resonator. An ordered
    list accepts nonempty names or such references; [] is unbound. References
    may name only an earlier row. AliasTable validates values and ordering as
    one batch; constructing a row alone does not validate a table.
    """

    alias: str
    value: AliasValue


# ADR-0063: global and point aliases share ordered syntax, with no scope fallback.
class AliasTable:
    """Own an ordered in-memory table; read links only when an alias is used.

    Construction and replace validate the complete authored table without
    reading components. AliasSyntaxError leaves the old table
    unchanged. Reads use only the supplied fixed ParameterDocument, not a provider,
    file, registry, or hardware. Empty bindings remain legal until read. No
    persistence, default policy or event publication belongs to this owner.
    """

    def __init__(self, rows: Sequence[AliasRow] = ()) -> None:
        """Install validated rows in order; duplicate or invalid rows raise."""
        self._rows: tuple[AliasRow, ...] = ()
        self._stored: YamlValue = None
        self.replace(rows)

    @classmethod
    def from_content(cls, content: YamlValue) -> AliasTable:
        """Retain stored rows without validating unrelated rows until requested."""
        table = cls()
        table._stored = deepcopy(content)
        return table

    def content(self) -> YamlValue:
        """Copy captured authored content without validating unused stored rows."""
        if self._stored is not None:
            return deepcopy(self._stored)
        return TypeAdapter(YamlValue).validate_python(
            {row.alias: row.value for row in self._rows}
        )

    def _stored_table(self, alias: str | None) -> AliasTable:
        raw = self._stored
        if not isinstance(raw, dict):
            raise ValueError("stored aliases must be a mapping")
        keys = list(raw)

        def read_step(name: str) -> _LinkStep:
            if name not in raw:
                raise RoleResolutionError(name, None, None, "Unknown alias")
            try:
                value = TypeAdapter(AliasValue).validate_python(raw[name])
            except ValidationError as exc:
                raise ValueError(f"alias {name!r}: {exc}") from exc
            preceding = set(keys[: keys.index(name)])
            references: list[AliasReference] = []
            for item in [value] if isinstance(value, str) else value:
                reference = _validate_binding(
                    name, item, preceding, allow_empty=isinstance(value, str)
                )
                if reference is not None:
                    references.append(reference)
            return _LinkStep(AliasRow(name, value), tuple(references))

        roots = keys if alias is None else [alias]
        selected = {step.row.alias: step.row for step in _walk_links(roots, read_step)}
        return AliasTable(tuple(selected[key] for key in keys if key in selected))

    @property
    def rows(self) -> tuple[AliasRow, ...]:
        """Return detached authored rows, including ordered lists and $ references."""
        if self._stored is not None:
            return self._stored_table(None).rows
        return deepcopy(self._rows)

    def replace(self, rows: Sequence[AliasRow]) -> None:
        """Atomically replace all rows after syntax and backward-link checks.

        Names and dotted reference segments must be public identifiers. Empty
        strings and lists are unbound. Nonempty lists preserve element order;
        each element must be a nonempty name or backward $ link.
        A $ reference needs an alias and at least one field;
        it may refer only to a preceding row. Concrete names are not checked
        against point or device catalogs; replacing rows needs no snapshot.
        Raises AliasSyntaxError without modifying the old rows.
        """
        candidate = deepcopy(tuple(rows))
        preceding: set[str] = set()
        for row in candidate:
            if not is_public_identifier(row.alias) or row.alias in preceding:
                raise AliasSyntaxError(f"Invalid or duplicate alias {row.alias!r}")
            values = [row.value] if isinstance(row.value, str) else row.value
            for value in values:
                _validate_binding(
                    row.alias, value, preceding, allow_empty=isinstance(row.value, str)
                )
            preceding.add(row.alias)
        self._rows = candidate

    def with_override(self, alias: str, component: str) -> AliasTable:
        """Return an independent one-use table with this concrete binding.

        Replace an existing row in place or append a previously absent alias.
        Dependent $ rows retain their authored links. Empty or malformed
        component/device identifiers raise AliasSyntaxError.
        Field readability and optional consumer kind are checked by resolve.
        The original table is never changed.
        """
        if not is_public_identifier(component):
            raise AliasSyntaxError(
                "A temporary target must be a nonempty component identifier"
            )
        rows = [
            AliasRow(row.alias, component) if row.alias == alias else row
            for row in self._rows
        ]
        if not any(row.alias == alias for row in self._rows):
            rows.append(AliasRow(alias, component))
        return AliasTable(rows)

    def resolve(
        self,
        alias: str,
        point: ParameterDocument | ParameterContent,
        *,
        kind: str | None = None,
    ) -> str:
        """Read an alias's component or device name from a fixed global or point.

        Concrete names need not belong to point.components or a device catalog.
        Follow only this row's earlier-row dependency chain. kind optionally
        requires a component matching a fnmatch pattern for component consumers.
        Lists are rejected explicitly; use resolve_value for ordered list reads.
        Unknown aliases, unbound links, unreadable fields, non-name link
        targets and wrong kinds raise RoleResolutionError naming the requested
        alias. Its message names $alias; unknown and unbound rows also say what
        to add or bind in Aliases, naming the empty row a link chain ends at.
        Its reason stays "Unknown alias" or "Alias is not bound" for those two
        cases. No same-named concrete component substitutes for an alias.
        """
        row = next((row for row in self._rows if row.alias == alias), None)
        if row is not None and isinstance(row.value, list) and row.value:
            raise _list_error(alias, kind)
        name = self.resolve_value(alias, point, kind=kind)
        if isinstance(name, list):
            raise _list_error(alias, kind)
        return name

    def resolve_value(
        self,
        alias: str,
        point: ParameterDocument | ParameterContent,
        *,
        kind: str | None = None,
    ) -> AliasValue:
        """Read one fixed scalar or ordered list, validating every link and kind.

        Missing rows, empty strings/lists and unbound dependencies raise
        RoleResolutionError. Empty bindings use reason "Alias is not bound";
        a nonempty list with an unbound element uses "Alias list element is not bound".
        Invalid elements fail the entire read, naming their zero-based index and
        authored value. Link errors retain their reason and exception cause.
        Lists never flatten and cannot serve as scalar link roots. No catalog is required
        without kind. Returned lists are detached from authored rows.
        """
        if self._stored is not None:
            return self._stored_table(alias).resolve_value(alias, point, kind=kind)
        name = self._resolve_name(alias, point, kind=kind)
        if name is None:
            root = self._link_chain(alias)[-1].row.alias
            message = (
                f"${alias} is not bound: bind it in Aliases"
                if root == alias
                else f"${alias} is not bound: it links to ${root}, which is "
                f"unbound; bind ${root} in Aliases"
            )
            raise RoleResolutionError(
                alias, None, kind, "Alias is not bound", message=message
            )
        return name

    def names(
        self,
        point: ParameterDocument | ParameterContent,
        declarations: Mapping[str, RoleSpec],
    ) -> dict[str, AliasValue]:
        """Capture all bound rows as concrete names for Run/storage records.

        Empty strings/lists and empty scalar dependency chains are omitted.
        Consumer declarations require scalar names and constrain their kinds;
        other authored rows contribute scalar names or ordered resolved lists.
        Nonempty invalid links and wrong kinds raise RoleResolutionError.
        Returned names are independent data; no declaration.via inference or
        concrete-name fallback is performed.
        """
        if self._stored is not None:
            return self._stored_table(None).names(point, declarations)
        names: dict[str, AliasValue] = {}
        for row in self._rows:
            spec = declarations.get(row.alias)
            if spec is not None and isinstance(row.value, list) and row.value:
                raise _list_error(row.alias, spec.kind)
            name = self._resolve_name(
                row.alias, point, kind=None if spec is None else spec.kind
            )
            if spec is not None and isinstance(name, list):
                raise _list_error(row.alias, spec.kind)
            if name is not None:
                names[row.alias] = name
        return names

    def _resolve_name(
        self,
        alias: str,
        point: ParameterDocument | ParameterContent,
        *,
        kind: str | None = None,
    ) -> AliasValue | None:
        if all(row.alias != alias for row in self._rows):
            raise RoleResolutionError(
                alias,
                None,
                None,
                "Unknown alias",
                message=f"${alias} is not defined: add it in Aliases",
            )
        row = next(row for row in self._rows if row.alias == alias)
        if not row.value:
            return None
        if isinstance(row.value, list):
            names: list[str] = []
            for index, value in enumerate(row.value):
                try:
                    name = self._scalar_name(alias, point, value=value, kind=kind)
                except RoleResolutionError as error:
                    raise RoleResolutionError(
                        alias,
                        error.focus,
                        error.required_kind,
                        error.reason,
                        message=f"${alias}[{index}] element {value!r}: {error}",
                    ) from error
                if name is None:
                    raise RoleResolutionError(
                        alias,
                        None,
                        kind,
                        "Alias list element is not bound",
                        message=f"${alias}[{index}] element {value!r} links to an unbound alias",
                    )
                names.append(name)
            return names
        return self._scalar_name(alias, point, value=row.value, kind=kind)

    def _scalar_name(
        self,
        alias: str,
        point: ParameterDocument | ParameterContent,
        *,
        value: str,
        kind: str | None,
    ) -> str | None:
        chain = self._link_chain(alias, value=value)
        name = chain[-1].row.value
        if isinstance(name, list):
            if not name:
                return None
            raise _list_error(alias, kind)
        if not name:
            return None
        # Read each link's field outward, from the root's name back to alias.
        for link in reversed(chain[:-1]):
            referring_alias = link.row.alias
            suffix = link.references[0].path
            try:
                target = document_value(point, f"{name}.{suffix}")
            except AttributeError as cause:
                raise RoleResolutionError(
                    alias,
                    None,
                    None,
                    f"Unreadable link for {referring_alias!r}: {name}.{suffix}",
                    message=f"${alias} cannot be resolved: {name}.{suffix} is "
                    f"missing (link in ${referring_alias})",
                ) from cause
            if not isinstance(target, str) or not is_public_identifier(target):
                raise RoleResolutionError(
                    alias,
                    None,
                    None,
                    f"Link for {referring_alias!r} must name a component or device",
                    message=f"${alias} cannot be resolved: {name}.{suffix} must "
                    f"name a component or device (link in ${referring_alias})",
                )
            name = target
        component_kind = None
        if kind is not None:
            if isinstance(point, ParameterContent):
                component_kind = point.component_kind(name)
            else:
                component = point.components.get(name)
                component_kind = None if component is None else component.kind
        if kind is not None and (
            component_kind is None or not fnmatchcase(component_kind, kind)
        ):
            raise RoleResolutionError(
                alias,
                None,
                kind,
                f"Alias targets wrong-kind component {name!r}",
                message=f"${alias} resolves to {name!r}, which is not a "
                f"component of kind {kind!r}",
            )
        return name

    def _link_chain(
        self, alias: str, *, value: str | None = None
    ) -> tuple[_LinkStep, ...]:
        """Follow a scalar binding (or one list element), requested alias first.

        Every step except the last has exactly one link to the next row. A
        concrete name, an empty binding or a list ends the chain.
        """
        rows = {row.alias: row for row in self._rows}

        def read_step(name: str) -> _LinkStep:
            row = (
                AliasRow(alias, value)
                if name == alias and value is not None
                else rows[name]
            )
            if isinstance(row.value, str) and row.value.startswith("$"):
                return _LinkStep(row, (AliasReference.parse(row.value),))
            return _LinkStep(row, ())

        return tuple(_walk_links([alias], read_step))


@dataclass(frozen=True)
class _LinkStep:
    row: AliasRow
    references: tuple[AliasReference, ...]


def _walk_links(
    roots: Sequence[str], read_step: Callable[[str], _LinkStep]
) -> Iterator[_LinkStep]:
    """Visit each reachable row once, following the references supplied by read_step."""
    pending = list(roots)
    visited: set[str] = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        step = read_step(name)
        pending.extend(reference.alias for reference in step.references)
        yield step


def _list_error(alias: str, kind: str | None) -> RoleResolutionError:
    return RoleResolutionError(
        alias,
        None,
        kind,
        "Alias is a list",
        message=f"${alias} is a list; this consumer requires one component or device name",
    )


def _validate_binding(
    alias: str, value: str, preceding: set[str], *, allow_empty: bool
) -> AliasReference | None:
    """Check one authored binding and return its link, if any."""
    if not value.startswith("$"):
        if not (allow_empty and not value) and not is_public_identifier(value):
            raise AliasSyntaxError(
                f"Invalid component name for alias {alias!r}: {value!r}"
            )
        return None

    message = f"Alias {alias!r} must reference an earlier row's field"
    try:
        reference = AliasReference.parse(value)
    except AliasSyntaxError as exc:
        raise AliasSyntaxError(message) from exc
    if (
        reference.alias not in preceding
        or not reference.path
        or not all(map(is_public_identifier, reference.path.split(".")))
    ):
        raise AliasSyntaxError(message)
    return reference
