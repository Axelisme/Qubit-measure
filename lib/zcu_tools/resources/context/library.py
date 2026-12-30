"""Global and point persistent Specs, isolated snapshots and single-file edits.

Library keys are concrete component.name pairs. Modules and waveforms share one
namespace per component; an entry's own type or style tag tells them apart. No
role expansion, legacy flat-file bridge, implicit synchronization or reference
cascade is provided. DocumentStore owns version handling, conflicts and atomic
replacement.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, MutableMapping
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import TracebackType
from typing import Annotated, Literal, TypeIs
from weakref import WeakKeyDictionary

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    RootModel,
    Tag,
    TypeAdapter,
    ValidationError,
)

from zcu_tools.cfg_model import (
    CfgValidationContext,
    ModuleCfg,
    ModuleCfgFactory,
    ModuleSpec,
    WaveformAssetInfo,
    WaveformCfg,
    WaveformCfgFactory,
    WaveformSpec,
    is_module_spec_type,
    module_spec_from_raw,
    waveform_spec_from_raw,
)
from zcu_tools.format_version import (
    FormatVersion,
    YamlMap,
    YamlValue,
    yaml_map_adapter,
    yaml_value_adapter,
)

from ..document_store import (
    DocumentChange,
    DocumentRevision,
    DocumentStore,
    DocumentValue,
    StagedDocument,
)
from ..projection import ProjectionPath, typed_projection, typed_summary

MODULE_LIBRARY_FORMAT = "zcu.module-library"
MODULE_LIBRARY_VERSION = FormatVersion(3, 0)
MODULE_LIBRARY_VERSION_TEXT = (
    f"{MODULE_LIBRARY_VERSION.major}.{MODULE_LIBRARY_VERSION.minor}"
)
type LibraryKind = Literal["module", "waveform"]


def _tagged_kind(entry: object) -> LibraryKind | None:
    """Return the kind named by a raw or typed entry's tag field.

    Modules carry type and waveforms carry style. None means neither or both.
    """
    fields = type(entry).model_fields if isinstance(entry, BaseModel) else entry
    if not isinstance(fields, dict) or ("type" in fields) == ("style" in fields):
        return None
    return "module" if "type" in fields else "waveform"


type LibrarySpec = Annotated[
    Annotated[ModuleSpec, Tag("module")] | Annotated[WaveformSpec, Tag("waveform")],
    Discriminator(
        _tagged_kind,
        custom_error_type="library_entry_tag",
        custom_error_message="A library entry needs either type (module) or style (waveform)",
    ),
]
"""One named library entry: a persistent module or waveform Spec."""


def _is_module(spec: ModuleSpec | WaveformSpec) -> TypeIs[ModuleSpec]:
    return is_module_spec_type(type(spec))


def library_spec_content(spec: ModuleSpec | WaveformSpec) -> YamlMap:
    """Return a Spec in library.yaml shape, with tags and unexpanded child keys.

    Use the same model serialization as the library document. Non-YAML values
    raise ValidationError. This does not read assets or mutate the Spec.
    """
    return yaml_map_adapter().validate_python(spec.model_dump(mode="python"))


class ModuleLibraryDocument(BaseModel):
    """Full working-unit YAML shape for a point's library.yaml.

    format is zcu.module-library; format_version is the major.minor header
    interpreted by DocumentStore. components maps nonempty dot-free component
    names to that component's entries by nonempty dot-free name; a name is one
    module or one waveform. invalid_entries holds omitted disk keys and their
    validation diagnostics, and is never serialized. Empty mappings are legal.
    Unknown current-minor fields are rejected; Store preserves future fields.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    format: Literal["zcu.module-library"]
    format_version: str
    components: dict[str, dict[str, LibrarySpec]] = Field(default_factory=dict)
    invalid_entries: dict[str, str] = Field(default_factory=dict, exclude=True)

    def validate_content(self) -> None:
        """Validate persistent keys and Specs without I/O or materializing references."""
        _validate_document(self)


def split_library_key(path: str) -> tuple[str, str]:
    """Split "Q1.pi_amp" into its component and entry name.

    Any other number of segments, or an empty one, raises ValueError. The entry
    need not exist.
    """
    parts = path.split(".")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Invalid library key: {path!r}; expected component.name")
    component, name = parts
    return component, name


def _validate_names(document: ModuleLibraryDocument) -> None:
    for component, entries in document.components.items():
        if not component or "." in component:
            raise ValueError(f"Invalid component path segment: {component!r}")
        for name in entries:
            if not name or "." in name:
                raise ValueError(f"Invalid library name path segment: {name!r}")


def _family(spec: ModuleSpec | WaveformSpec) -> str:
    """Return pulse, readout, reset, gate or waveform."""
    return spec.type.split("/")[0] if _is_module(spec) else "waveform"


def _put_entry(
    document: ModuleLibraryDocument, path: str, spec: ModuleSpec | WaveformSpec
) -> None:
    """Write one entry, but never turn an existing name into another family."""
    component, name = split_library_key(path)
    entries = document.components.setdefault(component, {})
    if name in entries and _family(entries[name]) != _family(spec):
        raise ValueError(
            f"Library key {path!r} already holds a {_family(entries[name])}; "
            f"rename or delete it before writing a {_family(spec)} there"
        )
    entries[name] = spec


class LibraryFormatError(ValueError):
    """Captured library content uses a format major this program does not read."""


class LibraryContent(RootModel[YamlValue]):
    """Opaque captured library sections; requested roots are decoded by this owner.

    root may be missing (None) or an older unused shape. Construction never
    validates Specs. Accessing a malformed used section raises ValueError.
    """

    root: YamlValue = None

    def require_current_format(self) -> None:
        """Raise LibraryFormatError if captured content uses another major version.

        A captured library is never converted. A mapping without a text
        format_version counts as another version. Missing content (None) and
        other malformed sections are left for the read that uses them.
        """
        if not isinstance(self.root, dict):
            return
        version = self.root.get("format_version")
        major = version.split(".")[0] if isinstance(version, str) else None
        if major != str(MODULE_LIBRARY_VERSION.major):
            raise LibraryFormatError(
                f"Captured library uses format {version!r}, but this program reads "
                f"{MODULE_LIBRARY_VERSION.major}.x; use the program version that saved it"
            )

    def keys(self, *, waveform: bool) -> tuple[str, ...]:
        """List recorded keys of the requested kind, without decoding Specs.

        Missing library content, another format major, malformed containers or an
        entry without one type or style tag raise ValueError.
        """
        self.require_current_format()
        if not isinstance(self.root, dict) or not isinstance(
            components := self.root.get("components"), dict
        ):
            raise ValueError("library components must be a mapping")
        wanted = "waveform" if waveform else "module"
        keys: list[str] = []
        for component, entries in components.items():
            if not isinstance(entries, dict):
                raise ValueError(f"library {component}: expected mapping")
            for name, entry in entries.items():
                key = f"{component}.{name}"
                split_library_key(key)
                kind = _tagged_kind(entry)
                if kind is None:
                    raise ValueError(f"library {key}: needs either type or style")
                if kind == wanted:
                    keys.append(key)
        return tuple(sorted(keys))

    def spec(self, path: str) -> YamlValue:
        """Copy the raw Spec at component.name.

        Missing keys raise KeyError; malformed keys or sections raise ValueError.
        Another format major raises LibraryFormatError whatever the key looks
        like, because older programs wrote keys in another shape.
        """
        self.require_current_format()
        node = self.root
        for part in ("components", *split_library_key(path)):
            if not isinstance(node, dict):
                raise ValueError(f"library {path}: expected mapping at {part}")
            if part not in node:
                raise KeyError(f"library {path}: missing {part}")
            node = node[part]
        return deepcopy(node)


class LibrarySnapshot:
    """An independent memory-only document and fixed ModuleResolver.

    Queries never read files or ledger. Spec queries preserve references; cfg
    queries materialize through core factories and the bound asset capability.
    Returned documents, models and YAML values are independent. If the snapshot
    holds captured content of another format major, every query except content()
    and invalid_entries() raises LibraryFormatError, a ValueError.
    """

    def __init__(
        self,
        document: ModuleLibraryDocument,
        *,
        assets: WaveformAssetInfo | None = None,
    ) -> None:
        """Copy a validated document; assets may be absent until arb is used."""
        _validate_names(document)
        self._document = document.model_copy(deep=True)
        self._assets = assets
        self._content: LibraryContent | None = None

    @classmethod
    def from_content(cls, content: LibraryContent) -> LibrarySnapshot:
        """Restore opaque captured content; validate only requested roots on use."""
        result = cls(
            ModuleLibraryDocument(
                format=MODULE_LIBRARY_FORMAT, format_version=MODULE_LIBRARY_VERSION_TEXT
            )
        )
        result._content = content.model_copy(deep=True)
        return result

    def content(self) -> LibraryContent:
        """Copy captured content without decoding unused sections or Specs."""
        if self._content is not None:
            return self._content.model_copy(deep=True)
        return LibraryContent(
            yaml_value_adapter().validate_python(
                self._document.model_dump(mode="python")
            )
        )

    def document(self) -> ModuleLibraryDocument:
        """Copy the complete working-unit document without I/O."""
        if self._content is not None:
            self._content.require_current_format()
            return ModuleLibraryDocument.model_validate(self._content.root)
        return self._document.model_copy(deep=True)

    def projection(self, segments: ProjectionPath) -> object:
        """Project a native document subtree without decoding other Specs.

        Use literal string keys and nonnegative integer sequence indexes.
        Empty segments explicitly validate the complete library. Selected
        components and Specs retain their whole projection checks; selected
        leaves retain field checks. No references or assets are loaded.
        Invalid paths raise ProjectionPathError; used schema failures propagate.
        """
        return typed_projection(self._readable(), ModuleLibraryDocument, segments)

    def summary(self, describe: Callable[[object], object]) -> object:
        """Describe sequence leaves and validate only fields emitted by a summary.

        describe formats a sequence's shape without projecting its elements.
        Used scalar fields keep their schema checks. No materialization, I/O or
        empty-on-error substitution occurs; malformed used content raises.
        """
        return typed_summary(self._readable(), ModuleLibraryDocument, describe)

    def _readable(self) -> object:
        if self._content is None:
            return self._document
        self._content.require_current_format()
        return self._content.root

    def _keys(self, kind: LibraryKind) -> tuple[str, ...]:
        if self._content is not None:
            return self._content.keys(waveform=kind == "waveform")
        return tuple(
            sorted(
                f"{component}.{name}"
                for component, entries in self._document.components.items()
                for name, spec in entries.items()
                if _tagged_kind(spec) == kind
            )
        )

    def module_keys(self) -> tuple[str, ...]:
        """Return the sorted component.name keys of all modules."""
        return self._keys("module")

    def waveform_keys(self) -> tuple[str, ...]:
        """Return the sorted component.name keys of all waveforms."""
        return self._keys("waveform")

    def _entry(self, path: str) -> object:
        """Return the stored Spec or raw captured entry; the caller must copy it."""
        if self._content is not None:
            return self._content.spec(path)
        component, name = split_library_key(path)
        entries = self._document.components.get(component, {})
        if name not in entries:
            raise KeyError(path)
        return entries[name]

    def entry_kind(self, path: str) -> LibraryKind:
        """Return whether the entry at component.name is a module or a waveform.

        Only the tag is read. A missing entry raises KeyError; a malformed key
        or an entry without one type or style tag raises ValueError.
        """
        kind = _tagged_kind(self._entry(path))
        if kind is None:
            raise ValueError(f"Library entry {path!r} needs either type or style")
        return kind

    def _require_key(self, path: str) -> None:
        """Reject a malformed key, after ruling out content of another format."""
        if self._content is not None:
            self._content.require_current_format()
        split_library_key(path)

    def _require_kind(self, path: str, expected: LibraryKind) -> None:
        kind = self.entry_kind(path)
        if kind != expected:
            raise ValueError(f"Library key {path!r} is a {kind}, not a {expected}")

    def validation_context(self) -> CfgValidationContext:
        """Return a fresh context bound to this resolver and its asset capability."""
        return CfgValidationContext(modules=self, assets=self._assets)

    def module_spec(self, path: str) -> ModuleSpec:
        """Copy a module Spec; malformed keys and waveforms raise ValueError, missing KeyError."""
        self._require_kind(path, "module")
        spec = TypeAdapter(ModuleSpec).validate_python(
            self._entry(path), extra="ignore"
        )
        return spec.model_copy(deep=True)

    def waveform_spec(self, path: str) -> WaveformSpec:
        """Copy a waveform Spec; malformed keys and modules raise ValueError, missing KeyError."""
        self._require_kind(path, "waveform")
        spec = TypeAdapter(WaveformSpec).validate_python(
            self._entry(path), extra="ignore"
        )
        return spec.model_copy(deep=True)

    def get_module(self, path: str) -> ModuleCfg:
        """Materialize a concrete module key; core reference/asset failures propagate."""
        self._require_key(path)
        return ModuleCfgFactory.from_raw(path, context=self.validation_context())

    def get_waveform(self, path: str) -> WaveformCfg:
        """Materialize a concrete waveform key; core reference/asset failures propagate."""
        self._require_key(path)
        return WaveformCfgFactory.from_raw(path, context=self.validation_context())

    def value(self, path: str) -> YamlValue:
        """Read a materialized entry's declared leaf; missing raises AttributeError.

        path is component.name plus a dotted data suffix, never a role. Core resolution
        failures propagate; non-YAML runtime values raise TypeError.
        """
        result = self.lookup(path)
        if not result.present:
            raise AttributeError(path)
        return result.value

    def lookup(self, path: str) -> DocumentValue:
        """Read a materialized leaf, preserving missing versus null.

        Missing requested entries/leaves return present=False. Invalid syntax,
        nested reference, core validation and asset failures propagate. Runtime
        leaves without a YAML representation raise TypeError.
        """
        component, _, rest = path.partition(".")
        name, *suffix = rest.split(".")
        if not suffix:
            raise ValueError(f"Library value path requires a leaf: {path!r}")
        key = f"{component}.{name}"
        try:
            kind = self.entry_kind(key)
        except KeyError:
            # Only the requested entry is absent; materialization is outside this catch.
            return DocumentValue(False, None)
        value: object = (
            self.get_module(key) if kind == "module" else self.get_waveform(key)
        )
        for segment in suffix:
            if (
                not isinstance(value, BaseModel)
                or segment not in type(value).model_fields
            ):
                return DocumentValue(False, None)
            value = getattr(value, segment)
        try:
            return DocumentValue(True, yaml_value_adapter().validate_python(value))
        except ValidationError as exc:
            raise TypeError(
                f"Library leaf is not YAML-representable: {path!r}"
            ) from exc

    def entry_value(self, path: str, *, kind: LibraryKind) -> YamlMap:
        """Copy an entry's Spec mapping without materialization; errors follow module_spec."""
        spec = self.module_spec(path) if kind == "module" else self.waveform_spec(path)
        return library_spec_content(spec)

    def invalid_entries(self) -> dict[str, str]:
        """Return omitted disk keys and their Spec validation diagnostics."""
        return dict(self._document.invalid_entries)

    def renamed(
        self, from_path: str, to_path: str, *, kind: LibraryKind
    ) -> LibrarySnapshot:
        """Pure-relocate Spec in a copy, without evaluating children.

        Missing source raises KeyError. A source of the other kind, or a
        destination that already names any module or waveform, raises
        ValueError. No other references change.
        """
        self._require_kind(from_path, kind)
        component, name = split_library_key(from_path)
        new_component, new_name = split_library_key(to_path)
        candidate = self.document()
        destination = candidate.components.setdefault(new_component, {})
        if new_name in destination:
            raise ValueError(f"Rename destination already exists: {to_path!r}")
        destination[new_name] = candidate.components[component].pop(name)
        return LibrarySnapshot(candidate, assets=self._assets)

    def replaced_module(self, path: str, value: ModuleSpec) -> LibrarySnapshot:
        """Return a copy with a module written at path, new or existing.

        A malformed key, or an existing waveform or module of another family
        (pulse, readout, reset, gate), raises ValueError.
        """
        candidate = self.document()
        _put_entry(candidate, path, module_spec_from_raw(value))
        return LibrarySnapshot(candidate, assets=self._assets)

    def replaced_waveform(self, path: str, value: WaveformSpec) -> LibrarySnapshot:
        """Return a copy with a waveform written at path, new or existing.

        A malformed key or an existing module raises ValueError.
        """
        candidate = self.document()
        _put_entry(candidate, path, waveform_spec_from_raw(value))
        return LibrarySnapshot(candidate, assets=self._assets)

    def deleted(self, path: str, *, kind: LibraryKind) -> LibrarySnapshot:
        """Copy and remove one entry without cascading; errors follow module_spec."""
        self._require_kind(path, kind)
        component, name = split_library_key(path)
        candidate = self.document()
        del candidate.components[component][name]
        return LibrarySnapshot(candidate, assets=self._assets)


def _validate_document(document: ModuleLibraryDocument) -> None:
    """Validate persistent keys and Specs without external dependencies."""
    _validate_names(document)
    yaml_map_adapter().validate_python(document.model_dump(mode="python"))
    for entries in document.components.values():
        for spec in entries.values():
            if _is_module(spec):
                module_spec_from_raw(spec)
            else:
                waveform_spec_from_raw(spec)


class _LibraryEntries[Spec](MutableMapping[str, Spec]):
    """Map one Spec family to its owner's validated edit operations."""

    def __init__(
        self,
        keys: Callable[[], tuple[str, ...]],
        read: Callable[[str], Spec],
        write: Callable[[str, Spec], None],
        delete: Callable[[str], None],
    ) -> None:
        self._keys = keys
        self._read = read
        self._write = write
        self._delete = delete

    def __getitem__(self, path: str) -> Spec:
        return self._read(path)

    def __setitem__(self, path: str, value: Spec) -> None:
        self._write(path, value)

    def __delitem__(self, path: str) -> None:
        self._delete(path)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys())

    def __len__(self) -> int:
        return len(self._keys())

    def __contains__(self, path: object) -> bool:
        # Reading a key of the other kind raises ValueError; membership is just False.
        return path in self._keys()


class LibraryEdit:
    """One DocumentStore draft; every operation outside its body raises RuntimeError."""

    def __init__(
        self,
        document: ModuleLibraryDocument,
        *,
        assets: WaveformAssetInfo | None,
    ) -> None:
        """Bind a Store-owned draft and optional asset capability until edit exits."""
        self._document = document
        self._assets = assets
        self._active = True

    def _ensure_active(self) -> None:
        """Reject access once the owning with body has exited."""
        if not self._active:
            raise RuntimeError("LibraryEdit is outside its edit body")

    def __enter__(self) -> LibraryEdit:
        """Enter this live draft's body; expired drafts raise RuntimeError."""
        self._ensure_active()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Expire the draft; propagate any body failure without commit or suppression.

        The three arguments describe the body's exception, or are all None on
        normal exit. The enclosing DocumentStore context owns commit.
        """
        self._active = False

    def _install(self, candidate: ModuleLibraryDocument) -> None:
        """Validate a complete candidate before replacing the draft components."""
        self._ensure_active()
        candidate.validate_content()
        self._document.components = candidate.components

    def snapshot(self) -> LibrarySnapshot:
        """Copy this draft's current Specs for subsequent materialization."""
        self._ensure_active()
        return LibrarySnapshot(self._document, assets=self._assets)

    @property
    def modules(self) -> MutableMapping[str, ModuleSpec]:
        """Read, set or delete concrete module keys in this transaction."""
        return _LibraryEntries(
            lambda: self.snapshot().module_keys(),
            lambda path: self.snapshot().module_spec(path),
            self.set_module,
            lambda path: self.delete(path, kind="module"),
        )

    @property
    def waveforms(self) -> MutableMapping[str, WaveformSpec]:
        """Read, set or delete concrete waveform keys in this transaction."""
        return _LibraryEntries(
            lambda: self.snapshot().waveform_keys(),
            lambda path: self.snapshot().waveform_spec(path),
            self.set_waveform,
            lambda path: self.delete(path, kind="waveform"),
        )

    def set_module(self, path: str, value: ModuleSpec) -> None:
        """Set one module; errors follow replaced_module and leave the draft unchanged."""
        self._install(self.snapshot().replaced_module(path, value).document())

    def set_waveform(self, path: str, value: WaveformSpec) -> None:
        """Set one waveform; errors follow replaced_waveform and leave the draft unchanged."""
        self._install(self.snapshot().replaced_waveform(path, value).document())

    def replace_contents(self, candidate: LibrarySnapshot) -> None:
        """Install a complete isolated candidate into this active transaction.

        Validate schema before changing the transaction.
        Candidate may combine the snapshot's pure rename/delete/replacement
        operations; no references materialize and no files commit until edit
        exits successfully. Inactive draft, schema errors propagate.
        Subsequent snapshot reads see the replacement; body/conflict/I/O errors
        still leave the owning ModuleLibrary unpublished.
        """
        self._install(candidate.document())

    def rename(self, from_path: str, to_path: str, *, kind: LibraryKind) -> None:
        """Pure-relocate this draft's Spec; policy follows renamed."""
        candidate = self.snapshot().renamed(from_path, to_path, kind=kind)
        self._install(candidate.document())

    def delete(self, path: str, *, kind: LibraryKind) -> None:
        """Delete only this entry; errors follow deleted, no reference cascade."""
        candidate = self.snapshot().deleted(path, kind=kind)
        self._install(candidate.document())


# The entry package query cannot access protected members under Pyright or add a
# public revision query; this weak table shares the store assigned only in __init__.
_library_stores: WeakKeyDictionary[
    ModuleLibrary, DocumentStore[ModuleLibraryDocument]
] = WeakKeyDictionary()


def library_revision(library: ModuleLibrary) -> DocumentRevision:
    """Return the installed library bytes' revision without reading disk.

    Used by resources.entry.document_revision for the library owner adapter.
    Missing libraries have revision=None until a refresh or edit installs bytes.
    """
    return _library_stores[library].document_revision


class ModuleLibrary:
    """Global or point library with published snapshots and local Spec edits.

    Map writes stay local until save(). edit() commits on successful exit.
    Snapshot is memory-only and exposes the published Specs. Each commit is an
    optimistic transaction on one file.
    """

    def __init__(
        self,
        path: Path,
        *,
        assets: WaveformAssetInfo | None = None,
        allow_absent: bool = False,
    ) -> None:
        """Open library.yaml without writes or ledger dependencies.

        assets is optional for Spec-only operations; Arb materialization needs a
        provider. Invalid disk Specs are skipped with invalid_entries diagnostics.
        Header/container/I/O errors propagate. Draft edits remain strict.
        allow_absent treats a missing file as empty with revision None, without
        creating it. The first nonempty edit creates it in its existing parent.
        """
        self._path = path.resolve()
        self._assets = assets
        self._pending: StagedDocument[ModuleLibraryDocument] | None = None
        self._editing = False
        from .library_store import open_library_store

        self._store = open_library_store(self._path, allow_absent=allow_absent)
        _library_stores[self] = self._store

    @property
    def source_path(self) -> Path:
        """Return the absolute library.yaml path for external watchers."""
        return self._path

    def snapshot(self) -> LibrarySnapshot:
        """Return an isolated copy of the published document, without file I/O or notice."""
        return LibrarySnapshot(self._store.snapshot(), assets=self._assets)

    def _visible_snapshot(self) -> LibrarySnapshot:
        if self._pending is None:
            return self.snapshot()
        return LibrarySnapshot(self._pending.value, assets=self._assets)

    def _stage(self, apply: Callable[[LibraryEdit], None]) -> None:
        if self._editing:
            raise RuntimeError("Use the draft yielded by library.edit()")
        pending = self._pending if self._pending is not None else self._store.stage()
        with LibraryEdit(pending.value, assets=self._assets) as draft:
            apply(draft)
        self._pending = pending

    @property
    def modules(self) -> MutableMapping[str, ModuleSpec]:
        """Read or stage named module Specs. Call save() to publish mutations."""
        return _LibraryEntries(
            lambda: self._visible_snapshot().module_keys(),
            lambda path: self._visible_snapshot().module_spec(path),
            lambda path, value: self._stage(
                lambda draft: draft.set_module(path, value)
            ),
            lambda path: self._stage(lambda draft: draft.delete(path, kind="module")),
        )

    @property
    def waveforms(self) -> MutableMapping[str, WaveformSpec]:
        """Read or stage named waveform Specs. Call save() to publish mutations."""
        return _LibraryEntries(
            lambda: self._visible_snapshot().waveform_keys(),
            lambda path: self._visible_snapshot().waveform_spec(path),
            lambda path, value: self._stage(
                lambda draft: draft.set_waveform(path, value)
            ),
            lambda path: self._stage(lambda draft: draft.delete(path, kind="waveform")),
        )

    def save(self) -> None:
        """Atomically commit local map edits. Conflicts and I/O errors keep them pending."""
        if self._editing:
            raise RuntimeError("library.edit() commits on successful exit")
        pending = self._pending
        if pending is not None:
            self._pending = None
            try:
                self._store.save(pending)
            except BaseException:
                self._pending = pending
                raise

    @property
    def has_open_edit(self) -> bool:
        """Return whether a manual draft or an edit() block is open."""
        return self._pending is not None or self._editing

    @contextmanager
    def edit(self) -> Generator[LibraryEdit]:
        """Open a draft and commit on successful exit; body/schema/conflict/I/O failures do not publish.

        Pending manual changes and nested edits raise RuntimeError. Draft
        operations expire on exit. Subscribers see the committed snapshot.
        """
        if self._pending is not None:
            raise RuntimeError("Call library.save() before opening library.edit()")
        with (
            self._store.edit() as document,
            LibraryEdit(
                document,
                assets=self._assets,
            ) as draft,
        ):
            self._editing = True
            try:
                yield draft
            finally:
                self._editing = False

    def refresh(self, *, strict: bool = False) -> bool:
        """Reload and publish changed valid content; return whether it changed.

        By default invalid disk Specs are skipped and reported in invalid_entries.
        strict=True validates the whole external candidate without skipping.
        Validation and I/O failures retain the installed snapshot and revision.
        Refresh never writes the document. An active draft must finish first.
        """
        if self.has_open_edit:
            raise RuntimeError("Finish the library edit before refresh()")
        return self._store.refresh(strict=strict)

    def subscribe(
        self, callback: Callable[[DocumentChange], None]
    ) -> Callable[[], None]:
        """Observe published changes; return an idempotent unsubscribe function.

        Callback errors are isolated by DocumentStore and do not undo commits.
        """
        return self._store.subscribe(callback)
