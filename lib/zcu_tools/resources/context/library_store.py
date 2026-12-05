"""Library disk admission, explicit empty initialization and point cloning."""

from copy import copy, deepcopy
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from ruamel.yaml import YAML

from zcu_tools.format_version import FormatVersion, YamlMap, YamlValue, validate_header

from ..document_store import DocumentStore
from .library import (
    LIBRARY_PARTITIONS,
    MODULE_LIBRARY_FORMAT,
    MODULE_LIBRARY_VERSION,
    MODULE_LIBRARY_VERSION_TEXT,
    ComponentLibrary,
    ModuleLibraryDocument,
    library_key_kind,
)

_ENTRY_YAML = TypeAdapter(YamlValue)


class _ComponentContainer(BaseModel):
    """Validate partition shape without attempting to parse individual Specs."""

    model_config = ConfigDict(extra="forbid", strict=True)
    pulses: dict[str, object] = Field(default_factory=dict)
    readout: dict[str, object] = Field(default_factory=dict)
    reset: dict[str, object] = Field(default_factory=dict)
    gates: dict[str, object] = Field(default_factory=dict)
    waveforms: dict[str, object] = Field(default_factory=dict)


class _LibraryContainer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    format: str
    format_version: str
    components: dict[str, _ComponentContainer] = Field(default_factory=dict)


def _read_document(
    document: dict[str, object], version: FormatVersion, *, upgrade: bool = True
) -> dict[str, object]:
    document.pop("provenance", None)
    extra = "allow" if version.minor > MODULE_LIBRARY_VERSION.minor else None
    container = _LibraryContainer.model_validate(document, extra=extra)
    invalid: dict[str, str] = {}
    components = document.get("components", {})
    if not isinstance(components, dict):
        raise ValueError("Library components must be a mapping")
    for component, partitions in container.components.items():
        if not component or "." in component:
            raise ValueError(f"Invalid component path segment: {component!r}")
        raw_partitions = components[component]
        if not isinstance(raw_partitions, dict):
            raise ValueError("Library component must be a mapping")
        raw_partitions = copy(raw_partitions)
        components[component] = raw_partitions
        for partition in LIBRARY_PARTITIONS:
            entries = copy(getattr(partitions, partition))
            for name, raw in tuple(entries.items()):
                root = f"{component}.{partition}.{name}"
                library_key_kind(root)
                try:
                    if partition == "pulses" and (
                        not isinstance(raw, dict) or "type" not in raw
                    ):
                        raise ValueError("Pulse Spec requires type")
                    ComponentLibrary.model_validate({partition: {name: raw}})
                    _ENTRY_YAML.validate_python(raw, strict=True)
                except ValueError as exc:
                    invalid[root] = f"{root}: {exc}"
                    del entries[name]
            if partition in raw_partitions:
                raw_partitions[partition] = entries
    document["invalid_entries"] = invalid
    if upgrade and version.minor < MODULE_LIBRARY_VERSION.minor:
        # Leave upgrade out of draft patch conflicts; commit writes the normalized header.
        document["format_version"] = MODULE_LIBRARY_VERSION_TEXT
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
    """Copy admitted Specs to a new file, omitting legacy sources and invalid roots.

    A missing source leaves destination absent. Otherwise destination must not
    exist and its parent must exist. Source bytes stay unchanged. Forward-minor
    fields survive. I/O, header and container errors propagate; no ledger or
    attachment is accessed.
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
        candidate = _read_document(deepcopy(document), version, upgrade=False)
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
    """Open library.yaml without modifying it or consulting a ledger.

    Invalid disk Specs are omitted from the snapshot and recorded by root in
    invalid_entries. Header/container errors propagate. Strict refresh rejects
    invalid Specs instead of omitting them. Draft operations remain strict.
    Legacy provenance is ignored; a nonempty commit drops it from disk.
    allow_absent supplies an empty snapshot with revision None for a missing
    file. Nonempty edits then create it. No references materialize and reads
    never create missing files or directories.
    """
    return DocumentStore(
        path,
        ModuleLibraryDocument,
        format=MODULE_LIBRARY_FORMAT,
        supported_version=MODULE_LIBRARY_VERSION,
        validate=lambda document: document.validate_content(),
        read_normalize=_read_document,
        absent_document=(
            ModuleLibraryDocument(
                format=MODULE_LIBRARY_FORMAT, format_version=MODULE_LIBRARY_VERSION_TEXT
            )
            if allow_absent
            else None
        ),
    )
