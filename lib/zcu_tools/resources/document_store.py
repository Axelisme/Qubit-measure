# tolerated(file-size): One edit transaction owns load, draft presence, three-way merge,
# conflict values and commit; they share the absent-key marker and installed snapshot.
"""Typed optimistic transactions over a round-trip YAML document.

Each store owns an independent memory snapshot. ``snapshot`` never reads disk;
``edit`` reloads under short entry/commit locks and rejects nested transactions.
All changed fields merge or conflict as one transaction. Schema/custom validation
and sibling-file replacement precede memory publication. This is single-file
atomicity, not a crash journal or a multi-file durability guarantee.

Values retain the model/caller's working units on disk. This store does not
interpret unit metadata or convert values; untouched YAML nodes remain intact.
Nonempty edits persist validated serialization, including read-time conversions.
Forward-minor leftovers stay on disk; extra=allow models expose them in typed views.

Observers run after publication and unlock. Their exceptions are logged at ERROR,
with traceback, rather than reclassifying a completed commit as failed. External
changes are adopted by ``refresh`` or a successful edit, including an empty edit;
this module does not run a file watcher.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from io import StringIO
from math import isnan
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, TypeIs, overload

from filelock import FileLock, Timeout
from pydantic import BaseModel
from ruamel.yaml import YAML

from zcu_tools.format_version import (
    FormatVersion,
    YamlMap,
    YamlValue,
    validate_header,
    yaml_map_adapter,
    yaml_value_adapter,
)
from zcu_tools.resources.file_lock import lock_path_for
from zcu_tools.utils import atomic_replace

type FieldPath = tuple[str, ...]

__all__ = (
    "ConflictError",
    "DocumentChange",
    "DocumentStore",
    "DocumentRevision",
    "DocumentValue",
    "FieldPath",
    "LockTimeoutError",
)

_SUPPORTED_VERSION = FormatVersion(1, 0)


@dataclass(frozen=True)
class DocumentRevision:
    """An installed file version, without reading the current disk contents.

    path is the absolute owner file path. revision is its raw bytes' SHA-256
    hex digest. Store documents are validated; aliases may retain an observed
    content error, so their hash does not imply validity. None denotes an absent
    optional file, including an opt-in absent store document.
    """

    path: Path
    revision: str | None


@dataclass(frozen=True)
class DocumentChange:
    """A published change delivered after the outermost store lock is released.

    source is the YAML file path. paths contains structural tuples of mapping
    keys, never split on dots; sequences count as a whole field. For reason
    "commit", paths come from changed typed model fields in working units.
    For reason "refresh", they come from raw YAML and can include header or
    forward-minor fields. A nonempty paths tuple reports structural differences,
    not every field present in the snapshot.
    """

    source: Path
    paths: tuple[FieldPath, ...]
    reason: Literal["commit", "refresh"]


@dataclass(frozen=True)
class DocumentValue:
    """A detached canonical YAML value from one failed document transaction.

    present is False for an absent key and True for a stored value, including
    YAML null. value is None when absent; otherwise it holds the canonical
    YAML value in working units. Mutable values never alias the error or store.
    """

    present: bool
    value: YamlValue


class _Missing(Enum):
    # Absent keys must differ from YAML null during patch/conflict comparison.
    VALUE = "<missing>"


class ConflictError(RuntimeError):
    """A changed path no longer matches the normalized baseline, so nothing commits.

    source is the YAML path; path is a tuple of unchanged mapping keys.
    original/current are the normalized values at that path, or the absent-key
    marker displayed as "<missing>". Null is None, distinct from that marker.
    For external creation against an absent document, path is (), original is
    absent and current is the competing raw-byte SHA-256, without parsing it.
    """

    def __init__(
        self,
        source: Path,
        path: FieldPath,
        original: YamlValue | _Missing,
        current: YamlValue | _Missing,
        *,
        proposed: YamlValue | _Missing,
    ) -> None:
        """Capture this rejected edit's source, path and three detached values.

        original/current are normalized baseline/competing values; proposed is
        canonical draft serialization at the same mapping-key path. The existing
        absent-key marker distinguishes absence from YAML null in each value.
        """
        self.source = source
        self.path = path
        self.original = deepcopy(original)
        self.current = deepcopy(current)
        self._proposed = deepcopy(proposed)
        super().__init__(
            f"{source}: conflict at {path!r}: original={original!r}, current={current!r}"
        )

    @property
    def original_value(self) -> DocumentValue:
        """Return a detached baseline value at this conflict's mapping-key path.

        An absent key is present=False/value=None; YAML null is present=True.
        """
        return _document_value(self.original)

    @property
    def current_value(self) -> DocumentValue:
        """Return a detached value read under the failed commit's lock.

        This is the normalized competing value, not a later refresh or read.
        """
        return _document_value(self.current)

    @property
    def proposed_value(self) -> DocumentValue:
        """Return canonical draft serialization at the conflict path.

        Capture the full ancestor value when a changed leaf meets a replaced or
        absent ancestor, before final model validation. Reading this projection
        does not rerun model hooks.
        """
        return _document_value(self._proposed)


def _document_value(value: YamlValue | _Missing) -> DocumentValue:
    """Translate the existing absent-key marker and detach a conflict value."""
    if value is _Missing.VALUE:
        return DocumentValue(present=False, value=None)
    return DocumentValue(present=True, value=deepcopy(value))


class LockTimeoutError(TimeoutError):
    """Lock acquisition failed: lock_path is the lock file, timeout is seconds."""

    def __init__(self, lock_path: Path, timeout: float) -> None:
        """Record the attempted lock_path and wait limit; no document was changed."""
        self.lock_path = lock_path
        self.timeout = timeout
        super().__init__(f"{lock_path}: lock acquisition timed out after {timeout}s")


def _same_value(original: object, current: object) -> bool:
    if isinstance(original, dict) and isinstance(current, dict):
        return original.keys() == current.keys() and all(
            _same_value(value, current[key]) for key, value in original.items()
        )
    if isinstance(original, list) and isinstance(current, list):
        return len(original) == len(current) and all(
            _same_value(left, right)
            for left, right in zip(original, current, strict=True)
        )
    if isinstance(original, bool) != isinstance(current, bool):
        return False
    if (
        isinstance(original, float)
        and isinstance(current, float)
        and isnan(original)
        and isnan(current)
    ):
        return True
    return original == current


def _projection(value: object) -> YamlValue:
    """Serialize model output, then validate the complete YAML tree once."""
    return yaml_value_adapter().validate_python(_serialized_tree(value))


def _serialized_tree(value: object) -> object:
    """Keep presence, subclass fields and future extras without subtree validation."""
    if isinstance(value, _Missing):
        raise TypeError("Missing values cannot be serialized to YAML")
    if isinstance(value, BaseModel):
        serialized = _serialized_tree(
            value.model_dump(exclude_unset=True, serialize_as_any=True)
        )
        return _preserve_future_extras(serialized, value)
    if isinstance(value, Mapping):
        return {key: _serialized_tree(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialized_tree(child) for child in value]
    return value


def _supplement_model_extras(serialized: object, model: BaseModel) -> None:
    """Add only temporary extras; reject non-mapping output and occupied keys."""
    extras = model.model_extra or {}
    if model.model_config.get("extra") == "allow" or not extras:
        return
    if not isinstance(serialized, dict):
        raise ValueError(
            f"{type(model).__name__}: temporary extras require a mapping serialization"
        )
    collisions = extras.keys() & serialized.keys()
    if collisions:
        raise ValueError(
            f"{type(model).__name__}: temporary extras collide with serialized keys: "
            f"{sorted(collisions)}"
        )
    for name, child in extras.items():
        serialized[name] = _serialized_tree(child)


def _preserve_future_extras(serialized: object, validated: object) -> object:
    """Walk original positions, supplementing only remaining temporary extras.

    Forbid/ignore model_dump omits validation-override extras. Declared values
    always come from actual serialization. Do not guess alias relocation.
    """
    if isinstance(validated, BaseModel):
        _supplement_model_extras(serialized, validated)
        children: dict[str, object] = {
            name: getattr(validated, name) for name in type(validated).model_fields
        }
        if validated.model_config.get("extra") == "allow":
            children.update(validated.model_extra or {})
        validated = children
    if isinstance(validated, Mapping):
        for name, original in validated.items():
            child = serialized.get(name) if isinstance(serialized, dict) else None
            _preserve_future_extras(child, original)
    elif isinstance(validated, (list, tuple)):
        for index, original in enumerate(validated):
            child = (
                serialized[index]
                if isinstance(serialized, list) and index < len(serialized)
                else None
            )
            _preserve_future_extras(child, original)
    return serialized


def _prepare_draft_presence(base: object, draft: object) -> None:
    """Mark in-place default mutations on an independent draft before serialization."""
    if isinstance(draft, BaseModel):
        _prepare_model_presence(base, draft)
    elif isinstance(draft, Mapping):
        original = base if isinstance(base, Mapping) else {}
        for key, child in draft.items():
            _prepare_draft_presence(original.get(key, _Missing.VALUE), child)
    elif isinstance(draft, (list, tuple)):
        original_items = base if isinstance(base, (list, tuple)) else ()
        for index, child in enumerate(draft):
            _prepare_draft_presence(
                original_items[index]
                if index < len(original_items)
                else _Missing.VALUE,
                child,
            )


def _prepare_model_presence(base: object, draft: BaseModel) -> None:
    """Compare model fields against their original or default values before dumping."""
    same_model = isinstance(base, BaseModel) and type(base) is type(draft)
    base_fields = (
        base.model_fields_set if isinstance(base, BaseModel) and same_model else set()
    )
    values = {name: getattr(draft, name) for name in type(draft).model_fields}
    for name, field in type(draft).model_fields.items():
        if same_model:
            before = getattr(base, name)
        elif field.is_required():
            before = _Missing.VALUE
        else:
            before = field.get_default(call_default_factory=True, validated_data=values)
        after = values[name]
        # Model fields can contain containers or models, so re-enter the tree dispatcher.
        _prepare_draft_presence(before, after)
        if (
            name not in draft.model_fields_set
            and name not in base_fields
            and (
                isinstance(before, _Missing)
                or not _same_value(_projection(before), _projection(after))
            )
        ):
            draft.model_fields_set.add(name)
    base_extras = (
        base.model_extra or {} if isinstance(base, BaseModel) and same_model else {}
    )
    for name, child in (draft.model_extra or {}).items():
        _prepare_draft_presence(base_extras.get(name, _Missing.VALUE), child)


def _draft_projection(base: object, draft: BaseModel) -> YamlValue:
    """Serialize a detached draft, including mutations of unset native defaults."""
    prepared = draft.model_copy(deep=True)
    _prepare_draft_presence(base, prepared)
    return _projection(prepared)


def _public_snapshot[T: BaseModel](validated: T) -> T:
    """Copy and hide temporary future extras without re-running model validation."""
    snapshot = validated.model_copy(deep=True)

    def strip(node: object) -> None:
        if isinstance(node, BaseModel):
            extras = node.model_extra
            if node.model_config.get("extra") != "allow" and extras is not None:
                node.model_fields_set.difference_update(extras)
                extras.clear()
            for name in type(node).model_fields:
                strip(getattr(node, name))
            for child in (node.model_extra or {}).values():
                strip(child)
        elif isinstance(node, Mapping):
            for child in node.values():
                strip(child)
        elif isinstance(node, (list, tuple)):
            for child in node:
                strip(child)

    strip(snapshot)
    return snapshot


def _string_mapping(value: object) -> TypeIs[dict[str, object]]:
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def _changed_paths(
    base: object, draft: object, path: FieldPath = ()
) -> Iterator[FieldPath]:
    """Yield changed addressable leaves; lists and invalid raw mappings are atomic."""
    if _string_mapping(base) and _string_mapping(draft):
        for key in dict.fromkeys((*base, *draft)):
            yield from _changed_paths(
                base.get(key, _Missing.VALUE),
                draft.get(key, _Missing.VALUE),
                (*path, key),
            )
    elif not _same_value(base, draft):
        yield path


def _patch_node[NodeT](
    current_node: NodeT | _Missing,
    base: object,
    draft: YamlValue | _Missing,
) -> NodeT | YamlValue | _Missing:
    """Merge typed differences, preserving untouched normalized/raw nodes.

    Equal-length lists retain untouched fields by position. Resized lists keep
    only the equal typed prefix, replacing the suffix without guessing identity.
    The caller conflict-checks the entire sequence before merging.
    """
    if _same_value(base, draft):
        return current_node
    if (
        isinstance(current_node, dict)
        and isinstance(base, dict)
        and isinstance(draft, dict)
    ):
        for key in dict.fromkeys((*base, *draft)):
            value = _patch_node(
                current_node.get(key, _Missing.VALUE),
                base.get(key, _Missing.VALUE),
                draft.get(key, _Missing.VALUE),
            )
            if isinstance(value, _Missing):
                current_node.pop(key, None)
            else:
                current_node[key] = value
        return current_node
    if (
        isinstance(current_node, list)
        and isinstance(base, list)
        and isinstance(draft, list)
    ):
        _merge_sequence(current_node, base, draft)
        return current_node
    return draft


def _merge_sequence(
    current: list[object], base: list[object], draft: list[YamlValue]
) -> None:
    """Preserve positions for equal lengths, or only the equal prefix on resize."""
    if len(base) != len(draft):
        prefix = 0
        for before, after in zip(base, draft, strict=False):
            if not _same_value(before, after):
                break
            prefix += 1
        current[prefix:] = draft[prefix:]
        return
    for index, value in enumerate(draft):
        if index < len(current):
            merged = _patch_node(current[index], base[index], value)
            if not isinstance(merged, _Missing):
                current[index] = merged
        else:
            current.append(value)
    del current[len(draft) :]


@overload
def _lookup(document: YamlValue, path: FieldPath) -> YamlValue | _Missing: ...


@overload
def _lookup(document: object, path: FieldPath) -> object: ...


def _lookup(document: object, path: FieldPath) -> object:
    value = document
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return _Missing.VALUE
        value = value[key]
    return value


def _apply(document: Mapping[str, object], path: FieldPath, value: object) -> None:
    parent = _lookup(document, path[:-1])
    if not isinstance(parent, dict):
        raise ValueError(f"Patch has no mapping parent: {path!r}")
    if isinstance(value, _Missing):
        parent.pop(path[-1], None)
    else:
        parent[path[-1]] = value


@dataclass
class _InstalledDocument[T: BaseModel]:
    document: dict[str, object]
    normalized: YamlMap | None
    snapshot: T | None
    revision: str | None


@dataclass(frozen=True)
class StagedDocument[T: BaseModel]:
    """Change the isolated working-unit value, then pass this draft to its store's save()."""

    value: T
    _owner: DocumentStore[T]
    _normalized: YamlMap
    _base: T
    _revision: str | None

    def baseline(self, owner: DocumentStore[T]) -> tuple[YamlMap, T, str | None]:
        """Copy normalized values, model and revision (None if missing). Wrong owner raises ValueError."""
        if self._owner is not owner:
            raise ValueError("Draft belongs to a different document store")
        return (
            deepcopy(self._normalized),
            self._base.model_copy(deep=True),
            self._revision,
        )


class DocumentStore[T: BaseModel]:
    """An independent typed snapshot and optimistic transactions for one YAML file.

    model T owns the document shape; format identifies its persisted artifact.
    This store owns normalization, raw-node preservation and single-file
    replacement. Missing documents require an explicit absent snapshot.
    It never watches files.
    A snapshot is memory-only; edit/refresh reload disk. Observers see published
    state after unlock and cannot roll back a completed write.
    """

    # tolerated: Public kwargs/defaults independently select schema/version,
    # validation/read-normalization and lock policies.
    def __init__(  # noqa: PLR0913
        self,
        path: Path,
        model: type[T],
        *,
        format: str,
        supported_version: FormatVersion = _SUPPORTED_VERSION,
        validate: Callable[[T], None] | None = None,
        read_normalize: Callable[[dict[str, object], FormatVersion], dict[str, object]]
        | None = None,
        read_validate: Callable[[YamlMap], None] | None = None,
        absent_document: T | None = None,
        lock_path: Path | None = None,
        lock_timeout: float = 10.0,
    ) -> None:
        """Open a UTF-8 YAML mapping and validate its initial snapshot.

        path names the document, not its directory. model is the BaseModel class
        for its full shape, including format and format_version fields. format
        is the exact artifact identifier in the YAML header, e.g.
        "zcu.parameter-container" for global/point, not a kind name or "yaml".
        supported_version sets the accepted major/current minor. Future minor
        fields survive round-trip; only extra=allow models expose them in snapshots.

        Values use the same units in the document and typed model. Unit metadata
        belongs to the caller's schema and is not interpreted here. validate
        receives each typed model after schema validation and may raise to reject it.
        Disk reads hash the complete bytes. Unchanged content reuses a
        detached validated snapshot without rerunning schema or validation.
        read_normalize optionally receives detached raw YAML after header validation.
        It must return a YAML value tree for model validation. It can reject or
        isolate invalid decoded values before the store checks the whole tree.
        It never changes disk bytes or runs on authored drafts. Strict refresh
        bypasses this transformation and neither uses nor updates the read cache.
        read_validate opts into detached content reads: initialization and ordinary
        refresh validate the header and this structural callback, not model T.
        content() exposes that content; snapshot() explicitly requests full T.
        Edits and strict refresh always retain full model/validate checks.
        absent_document optionally supplies the full empty document when path is
        missing, with revision None and no disk writes. It requires typed reads
        (no read_validate). Nonempty edits create the file; its parent must exist.

        lock_path overrides the per-user runtime lock returned by lock_path_for(path).
        The default creates the runtime lock directory on demand.
        lock_timeout is FileLock's wait in seconds (negative waits indefinitely).
        Stores sharing a document must use the same lock path. This lock does not
        synchronize threads that share a store; each handle owns its state.

        Missing/unreadable files, YAML/header/version/schema errors, invalid
        physical values and validate exceptions propagate without publication.
        By default initialization reads without acquiring the lock, allowing
        creation under a caller-held lock. Writers must replace atomically.

        """
        if absent_document is not None and read_validate is not None:
            raise ValueError("absent_document requires typed reads")
        self._absent_document = (
            absent_document.model_copy(deep=True)
            if absent_document is not None
            else None
        )
        self._path = path.resolve()
        self._model = model
        self._format = format
        self._supported_version = supported_version
        self._validate = validate
        self._read_normalize = read_normalize
        self._read_validate = read_validate
        self._lock_path = (
            lock_path if lock_path is not None else lock_path_for(self._path)
        )
        self._lock_timeout = lock_timeout
        self._lock = FileLock(str(self._lock_path))
        self._editing = False
        self._observers: dict[int, Callable[[DocumentChange], None]] = {}
        self._next_subscription_id = 0
        self._deferred_until_unlock: list[DocumentChange] = []
        self._validated_key: tuple[int, bytes] | None = None
        self._validated_read: tuple[dict[str, object], YamlMap, T] | None = None
        if self._read_validate is None:
            self._installed = _InstalledDocument(*self._read())
        else:
            content, revision = self._read_content()
            self._installed = _InstalledDocument[T](dict(content), None, None, revision)

    @property
    def source_path(self) -> Path:
        """Return the absolute bound YAML path without reading disk."""
        return self._path

    @property
    def document_revision(self) -> DocumentRevision:
        """Return the installed raw-byte version; failed edits/refreshes retain it."""
        return DocumentRevision(self.source_path, self._installed.revision)

    def _installed_model(self, installed: _InstalledDocument[T]) -> tuple[YamlMap, T]:
        normalized, snapshot = installed.normalized, installed.snapshot
        if normalized is None or snapshot is None:
            normalized, snapshot = self._model_snapshot(installed.document)
            installed.normalized, installed.snapshot = normalized, snapshot
        return normalized, snapshot

    def snapshot(self) -> T:
        """Return a deep independent copy in working units, without I/O or notice."""
        _, snapshot = self._installed_model(self._installed)
        return snapshot.model_copy(deep=True)

    def stage(self) -> StagedDocument[T]:
        """Create an independent draft from the installed snapshot without I/O.

        The draft keeps the installed values as its conflict baseline. Lazy
        documents are validated as in snapshot(). No lock spans the draft.
        """
        if self._editing:
            raise RuntimeError(f"{self._path}: nested edits are not allowed")
        installed = self._installed
        normalized, base = self._installed_model(installed)
        return StagedDocument(
            base.model_copy(deep=True), self, normalized, base, installed.revision
        )

    def save(self, staged: StagedDocument[T]) -> None:
        """Commit a draft from this store using the same validation and merge as edit().

        A draft from a different store raises ValueError. Saving inside edit()
        raises RuntimeError. Validation, conflicts and I/O failures leave the
        installed snapshot and draft intact. Observers see the committed values.
        """
        if self._editing:
            raise RuntimeError(f"{self._path}: nested edits are not allowed")
        base_normalized, base, base_revision = staged.baseline(self)
        paths = self._publish_edit(base_normalized, base, staged.value, base_revision)
        if paths:
            self._dispatch_change(DocumentChange(self._path, paths, "commit"))

    def content(self) -> YamlMap:
        """Copy installed working-unit content without I/O.

        With read_validate configured, this preserves unconsumed fields without
        constructing T. Otherwise it projects the validated snapshot, including
        defaults and normalization. Edits still validate the complete model T.
        """
        if self._read_validate is not None:
            return yaml_map_adapter().validate_python(
                self._installed.document, strict=True
            )
        return yaml_map_adapter().validate_python(
            self.snapshot().model_dump(mode="python", serialize_as_any=True)
        )

    def _read_content(self) -> tuple[YamlMap, str]:
        original = self._path.read_bytes()
        yaml = YAML(typ="rt")
        yaml.preserve_quotes = True
        raw = yaml.load(original.decode("utf-8"))
        document = yaml_map_adapter().validate_python(raw, strict=True)
        validate_header(
            document,
            expected_format=self._format,
            supported_version=self._supported_version,
            source=self._path,
        )
        if self._read_validate is not None:
            self._read_validate(deepcopy(document))
        return document, sha256(original).hexdigest()

    @contextmanager
    def edit(self) -> Generator[T]:
        """Yield an independent working-unit draft, then commit one atomic edit.

        Entry and commit each briefly lock/reload; the body runs unlocked unless
        the caller holds locked(). Changed paths compare against entry-time
        document values. A conflict rejects all changes; body/schema/validate/I/O errors
        do not publish a draft. Nested edits on this store raise RuntimeError.
        Missing, null, deleted and in-place default changes remain distinct.
        An absent installed document rejects external creation before entry or
        commit with ConflictError; refresh explicitly adopts an external file.

        A successful empty edit adopts the latest disk snapshot without rewriting
        or notifying. Nonempty edits notify after publication and outermost unlock;
        observer exceptions are logged, not raised as commit failures.
        """
        if self._editing:
            raise RuntimeError(f"{self._path}: nested edits are not allowed")
        self._editing = True
        try:
            with self.locked():
                self._check_absent_revision(self._installed.revision)
                _, base_normalized, base, base_revision = self._read()
            draft = base.model_copy(deep=True)
            yield draft
            paths = self._publish_edit(base_normalized, base, draft, base_revision)
        finally:
            self._editing = False
        if paths:
            self._dispatch_change(DocumentChange(self._path, paths, "commit"))

    def _publish_edit(
        self, base_normalized: YamlMap, base: T, draft: T, base_revision: str | None
    ) -> tuple[FieldPath, ...]:
        # ADR-0081: publish the committed values and revision as one installed state.
        with self.locked():
            installed, paths = self._commit(base_normalized, base, draft, base_revision)
            self._installed = installed
        return paths

    def _check_absent_revision(
        self, revision: str | None, *, proposed: YamlValue = None
    ) -> None:
        """Reject external creation before parsing or merging its content."""
        if revision is not None:
            return
        try:
            content = self._path.read_bytes()
        except FileNotFoundError:
            return
        raise ConflictError(
            self._path,
            (),
            _Missing.VALUE,
            sha256(content).hexdigest(),
            proposed=(
                _projection(self._absent_document) if proposed is None else proposed
            ),
        )

    def _commit(
        self, base_normalized: YamlMap, base: T, draft: T, base_revision: str | None
    ) -> tuple[_InstalledDocument[T], tuple[FieldPath, ...]]:
        """Merge canonical-path edits, validate, then patch raw nodes atomically."""
        base_values = _projection(base)
        draft_values = _draft_projection(base, draft)
        patches = tuple(
            (path, _lookup(draft_values, path))
            for path in _changed_paths(base_values, draft_values)
        )
        self._check_absent_revision(base_revision, proposed=draft_values)
        document, normalized, snapshot, revision = self._read()
        if not patches:
            return _InstalledDocument(document, normalized, snapshot, revision), ()
        self._merge_patches(
            normalized, base_normalized, base_values, draft_values, patches
        )
        final_normalized, snapshot = self._model_snapshot(normalized)
        disk_paths = tuple(_changed_paths(document, final_normalized))
        # Use the same positional merge for raw nodes so unchanged comments survive.
        for path in disk_paths:
            raw_node = _lookup(document, path)
            value = _lookup(final_normalized, path)
            _apply(document, path, _patch_node(raw_node, raw_node, value))
        content = self._replace_document(document)
        self._cache_read(content, (document, final_normalized, snapshot))
        return (
            _InstalledDocument(
                document, final_normalized, snapshot, sha256(content).hexdigest()
            ),
            tuple(path for path, _ in patches),
        )

    def _replace_document(self, document: dict[str, object]) -> bytes:
        """Atomically replace via a sibling temporary and return the written bytes."""
        stream_text = StringIO()
        YAML(typ="rt").dump(document, stream_text)
        content = stream_text.getvalue().encode("utf-8")
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="wb",
                dir=self._path.parent,
                prefix=f".{self._path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(content)
            atomic_replace(temporary, self._path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return content

    def _merge_patches(
        self,
        document: YamlMap,
        base_document: YamlMap,
        base_values: YamlValue,
        draft_values: YamlValue,
        patches: tuple[tuple[FieldPath, YamlValue | _Missing], ...],
    ) -> None:
        """Conflict-check baselines, then merge typed patches in place.

        All conflicts are checked before mutation. The result retains untouched
        raw YAML nodes; both patches and document values use the caller's units.
        """
        for path, _ in patches:
            self._check_conflict(base_document, document, draft_values, path)
        for path, value in patches:
            merged = _patch_node(
                _lookup(document, path), _lookup(base_values, path), value
            )
            _apply(document, path, merged)

    def _check_conflict(
        self, base: YamlMap, current: YamlMap, draft: YamlValue, path: FieldPath
    ) -> None:
        for length in range(1, len(path) + 1):
            prefix = path[:length]
            original = _lookup(base, prefix)
            latest = _lookup(current, prefix)
            # Sibling edits may coexist; ancestors must remain mappings.
            if (
                length < len(path)
                and isinstance(original, dict)
                and isinstance(latest, dict)
            ):
                continue
            if not _same_value(original, latest):
                raise ConflictError(
                    self._path,
                    prefix,
                    original,
                    latest,
                    proposed=_lookup(draft, prefix),
                )

    def _read(
        self, *, strict: bool = False
    ) -> tuple[dict[str, object], YamlMap, T, str | None]:
        """Read raw nodes, normalized YAML values and a public typed snapshot.

        No lock is acquired here. Edit/refresh callers own their lock scope;
        initial construction may run while a different owner already holds it.
        """
        try:
            original = self._path.read_bytes()
        except FileNotFoundError:
            if self._absent_document is None:
                raise
            absent = yaml_map_adapter().validate_python(
                _projection(self._absent_document)
            )
            normalized, snapshot = self._model_snapshot(absent)
            return dict(absent), normalized, snapshot, None
        key = (len(original), sha256(original).digest())
        if (
            not strict
            and key == self._validated_key
            and self._validated_read is not None
        ):
            document, normalized, snapshot = deepcopy(self._validated_read)
            return document, normalized, snapshot, key[1].hex()
        yaml = YAML(typ="rt")
        yaml.preserve_quotes = True
        raw: object = yaml.load(original.decode("utf-8"))
        # Retain round-trip nodes on the valid path and the schema error on bad roots.
        document: dict[str, object] = (
            raw
            if _string_mapping(raw)
            else dict(yaml_map_adapter().validate_python(raw, strict=True))
        )
        candidate: Mapping[str, object] = document
        if not strict and self._read_normalize is not None:
            version = validate_header(
                document,
                expected_format=self._format,
                supported_version=self._supported_version,
                source=self._path,
            )
            candidate = self._read_normalize(deepcopy(document), version)
        # Validate admitted values without discarding ruamel's raw round-trip nodes.
        yaml_map_adapter().validate_python(candidate, strict=True)
        normalized, snapshot = self._model_snapshot(candidate)
        if not strict:
            self._cache_read(original, (document, normalized, snapshot))
        return document, normalized, snapshot, sha256(original).hexdigest()

    def _cache_read(
        self, content: bytes, values: tuple[dict[str, object], YamlMap, T]
    ) -> None:
        """Retain isolated read results only after validation and any write succeed."""
        self._validated_read = deepcopy(values)
        self._validated_key = (len(content), sha256(content).digest())

    def _model_snapshot(self, document: Mapping[str, object]) -> tuple[YamlMap, T]:
        """Check the header, validate T and custom rules without converting values.

        Future-minor leftovers are preserved in normalization and hidden from
        forbid/ignore public models without revalidation. Validation
        failures propagate before callers can publish it or replace the file.
        """
        version = validate_header(
            document,
            expected_format=self._format,
            supported_version=self._supported_version,
            source=self._path,
        )
        # Preserve only extras left after validators; legacy keys they remove stay removed.
        extra = "allow" if version.minor > self._supported_version.minor else None
        snapshot = self._model.model_validate(
            yaml_map_adapter().validate_python(document), extra=extra
        )
        normalized = yaml_map_adapter().validate_python(_projection(snapshot))
        public = _public_snapshot(snapshot)
        if self._validate is not None:
            self._validate(public)
        return normalized, public

    def refresh(self, *, strict: bool = False) -> bool:
        """Reload/validate disk and publish its working-unit snapshot.

        strict=True bypasses disk normalization and its cache: validate the complete
        external candidate without backup, repair or any document writes.

        Return True and notify if raw YAML differs, otherwise return False.
        Header/version/schema/validate/I/O and lock failures propagate and leave
        the prior snapshot intact. Notifications wait for outermost unlock;
        observer failures are logged separately from successful publication.
        """
        with self.locked():
            snapshot: T | None = None
            normalized: YamlMap | None = None
            if self._read_validate is not None and not strict:
                content, revision = self._read_content()
                document: dict[str, object] = dict(content)
            else:
                document, normalized, snapshot, revision = self._read(strict=strict)
            paths = tuple(_changed_paths(self._installed.document, document))
            self._installed = _InstalledDocument(
                document, normalized, snapshot, revision
            )
        if paths:
            self._dispatch_change(DocumentChange(self._path, paths, "refresh"))
        return bool(paths)

    @contextmanager
    def locked(self) -> Generator[None]:
        """Hold this store's real reentrant file lock until context exit.

        Raise LockTimeoutError when acquisition exceeds lock_timeout. An outer
        locked() also holds through edit bodies and defers commit/refresh notices.
        The outermost exit releases the lock before delivering queued observers,
        including on exceptional exit; nested exits do not deliver them.
        """
        try:
            self._lock.acquire(timeout=self._lock_timeout)
        except Timeout as exc:
            raise LockTimeoutError(self._lock_path, self._lock_timeout) from exc
        try:
            yield
        finally:
            self._lock.release()
            if not self._lock.is_locked:
                deferred, self._deferred_until_unlock = self._deferred_until_unlock, []
                for change in deferred:
                    self._notify(change)

    def subscribe(
        self, callback: Callable[[DocumentChange], None]
    ) -> Callable[[], None]:
        """Register callback(change) and return an idempotent unsubscribe function.

        Every registration is independent, including duplicate callbacks.
        Delivery uses a registration-order snapshot after publication/unlock;
        callback exceptions are logged with traceback and do not undo a commit.
        """
        subscription_id = self._next_subscription_id
        self._next_subscription_id += 1
        self._observers[subscription_id] = callback

        def unsubscribe() -> None:
            self._observers.pop(subscription_id, None)

        return unsubscribe

    def _dispatch_change(self, change: DocumentChange) -> None:
        """Notify now, or queue until locked() releases the outermost reentrant lock."""
        if self._lock.is_locked:
            self._deferred_until_unlock.append(change)
        else:
            self._notify(change)

    def _notify(self, change: DocumentChange) -> None:
        for callback in tuple(self._observers.values()):
            try:
                callback(change)
            except Exception:
                # Notification failure cannot roll back a published transaction.
                logging.getLogger(__name__).exception(
                    "%s: observer failed after %s publication",
                    self._path,
                    change.reason,
                )
