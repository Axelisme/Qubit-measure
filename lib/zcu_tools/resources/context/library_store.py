"""Library disk admission, explicit empty initialization and point cloning."""

from copy import deepcopy
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from ruamel.yaml import YAML

from zcu_tools.format_version import (
    FormatVersion,
    VersionError,
    YamlMap,
    YamlValue,
    validate_header,
)

from ..document_store import DocumentStore
from .library import (
    MODULE_LIBRARY_FORMAT,
    MODULE_LIBRARY_VERSION,
    MODULE_LIBRARY_VERSION_TEXT,
    LibrarySpec,
    ModuleLibraryDocument,
)

_ENTRY_SPEC = TypeAdapter[object](LibrarySpec)
_ENTRY_YAML = TypeAdapter(YamlValue)
_UPGRADE_HINT = (
    "library 2.x requires upgrade: python -m migrations.upgrade_library <entry> "
    "(preview); add --apply to back up and replace"
)


class _LibraryContainer(BaseModel):
    """Validate the container shape without parsing individual Specs."""

    model_config = ConfigDict(extra="forbid", strict=True)
    format: str
    format_version: str
    components: dict[str, dict[str, object]] = Field(default_factory=dict)


def _read_document(
    document: dict[str, object], version: FormatVersion
) -> dict[str, object]:
    extra = "allow" if version.minor > MODULE_LIBRARY_VERSION.minor else None
    container = _LibraryContainer.model_validate(document, extra=extra)
    invalid: dict[str, str] = {}
    components: dict[str, dict[str, object]] = {}
    for component, entries in container.components.items():
        if not component or "." in component:
            raise ValueError(f"Invalid component path segment: {component!r}")
        admitted: dict[str, object] = {}
        for name, raw in entries.items():
            if not name or "." in name:
                raise ValueError(f"Invalid library name path segment: {name!r}")
            key = f"{component}.{name}"
            try:
                _ENTRY_SPEC.validate_python(raw)
                _ENTRY_YAML.validate_python(raw, strict=True)
            except ValueError as exc:
                invalid[key] = f"{key}: {exc}"
            else:
                admitted[name] = raw
        components[component] = admitted
    if "components" in document:
        document["components"] = components
    document["invalid_entries"] = invalid
    return document


def create_empty_library(path: Path) -> None:
    """Create an empty current-version library in a caller-owned unpublished directory.

    The parent must exist. This explicit initialization is separate from
    read/empty-edit, which never create a missing library. Existing destinations
    raise FileExistsError without changing bytes, including nonempty libraries.
    No source, aliases or parameters are read or modified. Serialization or I/O
    failures propagate and remove only the file created by this call. Callers
    publish the enclosing directory after initialization; no multi-file or
    concurrent-reader transaction is provided.
    """
    document = ModuleLibraryDocument(
        format=MODULE_LIBRARY_FORMAT, format_version=MODULE_LIBRARY_VERSION_TEXT
    )
    stream = path.open("x", encoding="utf-8")
    try:
        with stream:
            YAML(typ="rt").dump(document.model_dump(mode="python"), stream)
    except BaseException:
        path.unlink()
        raise


def copy_library(source: Path, destination: Path) -> None:
    """Copy admitted Specs to a new file, omitting invalid entries.

    A missing source leaves destination absent. Otherwise destination must not
    exist and its parent must exist. Source bytes stay unchanged. Forward-minor
    fields survive. I/O, header and container errors propagate; no attachment
    is accessed.
    """
    store = open_library_store(source, allow_absent=True)
    with store.locked():
        store.refresh()
        try:
            original = source.read_bytes()
        except FileNotFoundError:
            return
        document = TypeAdapter(dict[str, object]).validate_python(
            YAML(typ="rt").load(original.decode("utf-8")), strict=True
        )
        version = validate_header(
            document,
            expected_format=MODULE_LIBRARY_FORMAT,
            supported_version=MODULE_LIBRARY_VERSION,
            source=source,
        )
        candidate = _read_document(deepcopy(document), version)
        candidate.pop("invalid_entries", None)
        TypeAdapter(YamlMap).validate_python(candidate, strict=True)
        if candidate == document:
            with destination.open("xb") as stream:
                stream.write(original)
        else:
            with destination.open("x", encoding="utf-8") as stream:
                YAML(typ="rt").dump(candidate, stream)


def open_library_store(
    path: Path, *, allow_absent: bool = False
) -> DocumentStore[ModuleLibraryDocument]:
    """Open library.yaml without modifying it.

    Invalid disk Specs are omitted from the snapshot and recorded by key in
    invalid_entries. Header/container errors propagate; opening a 2.x file raises
    ValueError naming the offline upgrade command. Strict refresh rejects
    invalid Specs instead of omitting them. Draft operations remain strict.
    allow_absent supplies an empty snapshot with revision None for a missing
    file. Nonempty edits then create it. No references materialize and reads
    never create missing files or directories.
    """
    try:
        return DocumentStore(
            path,
            ModuleLibraryDocument,
            format=MODULE_LIBRARY_FORMAT,
            supported_version=MODULE_LIBRARY_VERSION,
            validate=lambda document: document.validate_content(),
            read_normalize=_read_document,
            absent_document=(
                ModuleLibraryDocument(
                    format=MODULE_LIBRARY_FORMAT,
                    format_version=MODULE_LIBRARY_VERSION_TEXT,
                )
                if allow_absent
                else None
            ),
        )
    except VersionError as exc:
        if isinstance(exc.actual, str) and exc.actual.startswith("2."):
            raise ValueError(f"{path}: {_UPGRADE_HINT}") from exc
        raise
