"""Validate ordered alias mappings and resolve them against a fixed point."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import TypeAdapter, ValidationError

from zcu_tools.format_version import YamlValue, yaml_value_adapter
from zcu_tools.resources.entry import RoleResolutionError, document_value
from zcu_tools.resources.entry.alias_reference import (
    AliasReference,
    is_public_identifier,
)
from zcu_tools.resources.entry.aliases import AliasValue
from zcu_tools.resources.entry.errors import AliasSyntaxError

if TYPE_CHECKING:
    from zcu_tools.resources.entry.schema import ParameterContent, ParameterDocument


# ADR-0081: global and point aliases share ordered syntax, with no scope fallback.
class AliasTable:
    """Own an ordered in-memory table; read links only when an alias is used.

    Construction and replace validate the complete authored table without
    reading components. AliasSyntaxError leaves the old table
    unchanged. Reads use only the supplied fixed ParameterDocument, not a provider,
    file, registry, or hardware. Empty bindings remain legal until read. No
    persistence, default policy or event publication belongs to this owner.
    """

    def __init__(self, aliases: Mapping[str, AliasValue] = {}) -> None:
        """Copy the ordered alias mapping; invalid syntax raises AliasSyntaxError."""
        self._aliases: dict[str, AliasValue] = {}
        self._stored: YamlValue = None
        self.replace(aliases)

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
        return yaml_value_adapter().validate_python(self._aliases)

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
            return _LinkStep(name, value, tuple(references))

        roots = keys if alias is None else [alias]
        selected = {step.alias: step.value for step in _walk_links(roots, read_step)}
        return AliasTable({key: selected[key] for key in keys if key in selected})

    @property
    def aliases(self) -> dict[str, AliasValue]:
        """Return a detached ordered copy, including lists and authored $ links.

        For a stored table, validate all stored bindings first.
        """
        if self._stored is not None:
            return self._stored_table(None).aliases
        return deepcopy(self._aliases)

    def replace(self, aliases: Mapping[str, AliasValue]) -> None:
        """Atomically replace the mapping after syntax and backward-link checks.

        Names and dotted reference segments must be public identifiers. Empty
        strings and lists are unbound. Nonempty lists preserve element order;
        each element must be a nonempty name or backward $ link.
        A $ reference needs an alias and at least one field;
        it may refer only to a preceding row. Concrete names are not checked
        against point or device catalogs; replacing aliases needs no snapshot.
        A successful replacement discards any stored rows without reading them.
        Raises AliasSyntaxError without modifying the old table.
        """
        candidate = deepcopy(dict(aliases))
        preceding: set[str] = set()
        for alias, binding in candidate.items():
            if not is_public_identifier(alias):
                # Keep the published diagnostic for invalid names unchanged.
                raise AliasSyntaxError(f"Invalid or duplicate alias {alias!r}")
            values = [binding] if isinstance(binding, str) else binding
            for value in values:
                _validate_binding(
                    alias, value, preceding, allow_empty=isinstance(binding, str)
                )
            preceding.add(alias)
        self._aliases = candidate
        self._stored = None

    def with_override(self, alias: str, component: str) -> AliasTable:
        """Return an independent one-use table with this concrete binding.

        Replace an existing row in place or append a previously absent alias.
        Dependent $ rows retain their authored links. Invalid alias names or
        component/device identifiers raise AliasSyntaxError. For stored tables,
        the original content must be a mapping; other rows stay opaque until
        requested. Field readability is checked by resolve. The original table
        is never changed.
        """
        if not is_public_identifier(component):
            raise AliasSyntaxError(
                "A temporary target must be a nonempty component identifier"
            )
        if self._stored is None:
            return AliasTable({**self._aliases, alias: component})
        if not isinstance(self._stored, dict):
            raise ValueError("stored aliases must be a mapping")
        if not is_public_identifier(alias):
            raise AliasSyntaxError(f"Invalid or duplicate alias {alias!r}")
        return AliasTable.from_content({**self._stored, alias: component})

    def resolve(
        self,
        alias: str,
        point: ParameterDocument | ParameterContent,
    ) -> str:
        """Read an alias's component or device name from a fixed global or point.

        Concrete names need not belong to point.components or a device catalog.
        Follow only this row's earlier-row dependency chain.
        Lists are rejected explicitly; use resolve_value for ordered list reads.
        Unknown aliases, unbound links, unreadable fields, non-name link
        targets raise RoleResolutionError naming the requested
        alias. Its message names $alias; unknown and unbound rows also say what
        to add or bind in Aliases, naming the empty row a link chain ends at.
        Its reason stays "Unknown alias" or "Alias is not bound" for those two
        cases. No same-named concrete component substitutes for an alias.
        """
        value = self._aliases.get(alias)
        if isinstance(value, list) and value:
            raise _list_error(alias)
        name = self.resolve_value(alias, point)
        if isinstance(name, list):
            raise _list_error(alias)
        return name

    def resolve_value(
        self,
        alias: str,
        point: ParameterDocument | ParameterContent,
    ) -> AliasValue:
        """Read one scalar name or ordered list, validating its links.

        Missing rows, empty strings/lists and unbound dependencies raise
        RoleResolutionError. Empty bindings use reason "Alias is not bound";
        a nonempty list with an unbound element uses "Alias list element is not bound".
        Invalid elements fail the entire read, naming their zero-based index and
        authored value. Link errors retain their reason and exception cause.
        Lists never flatten and cannot serve as scalar link roots.
        Returned lists are detached from authored rows.
        """
        if self._stored is not None:
            return self._stored_table(alias).resolve_value(alias, point)
        name = self._resolve_name(alias, point)
        if name is None:
            root = self._link_chain(alias)[-1].alias
            message = (
                f"${alias} is not bound: bind it in Aliases"
                if root == alias
                else f"${alias} is not bound: it links to ${root}, which is "
                f"unbound; bind ${root} in Aliases"
            )
            raise RoleResolutionError(
                alias, None, None, "Alias is not bound", message=message
            )
        return name

    def names(
        self, point: ParameterDocument | ParameterContent
    ) -> dict[str, AliasValue]:
        """Resolve all bound rows as detached names against the supplied point.

        Empty strings/lists and empty scalar dependency chains are omitted.
        Bound rows yield a single name or an ordered list of names. Invalid
        links raise RoleResolutionError; there is no concrete-name fallback.
        """
        if self._stored is not None:
            return self._stored_table(None).names(point)
        names: dict[str, AliasValue] = {}
        for alias in self._aliases:
            name = self._resolve_name(alias, point)
            if name is not None:
                names[alias] = name
        return names

    def _resolve_name(
        self,
        alias: str,
        point: ParameterDocument | ParameterContent,
    ) -> AliasValue | None:
        if alias not in self._aliases:
            raise RoleResolutionError(
                alias,
                None,
                None,
                "Unknown alias",
                message=f"${alias} is not defined: add it in Aliases",
            )
        binding = self._aliases[alias]
        if not binding:
            return None
        if isinstance(binding, list):
            names: list[str] = []
            for index, value in enumerate(binding):
                try:
                    name = self._scalar_name(alias, point, value=value)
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
                        None,
                        "Alias list element is not bound",
                        message=f"${alias}[{index}] element {value!r} links to an unbound alias",
                    )
                names.append(name)
            return names
        return self._scalar_name(alias, point, value=binding)

    def _scalar_name(
        self,
        alias: str,
        point: ParameterDocument | ParameterContent,
        *,
        value: str,
    ) -> str | None:
        chain = self._link_chain(alias, value=value)
        name = chain[-1].value
        if isinstance(name, list):
            if not name:
                return None
            raise _list_error(alias)
        if not name:
            return None
        # Read each link's field outward, from the root's name back to alias.
        for link in reversed(chain[:-1]):
            referring_alias = link.alias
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
        return name

    def _link_chain(
        self, alias: str, *, value: str | None = None
    ) -> tuple[_LinkStep, ...]:
        """Follow a scalar binding (or one list element), requested alias first.

        Every step except the last has exactly one link to the next row. A
        concrete name, an empty binding or a list ends the chain.
        """

        def read_step(name: str) -> _LinkStep:
            binding = (
                value if name == alias and value is not None else self._aliases[name]
            )
            if isinstance(binding, str) and binding.startswith("$"):
                return _LinkStep(name, binding, (AliasReference.parse(binding),))
            return _LinkStep(name, binding, ())

        return tuple(_walk_links([alias], read_step))


@dataclass(frozen=True)
class _LinkStep:
    alias: str
    value: AliasValue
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


def _list_error(alias: str) -> RoleResolutionError:
    return RoleResolutionError(
        alias,
        None,
        None,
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
