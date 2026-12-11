"""Global and point views over one complete parameter document."""

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from zcu_tools.format_version import YamlMap, YamlValue
from zcu_tools.resources.document_store import DocumentStore, StagedDocument

from . import _parameter_origin
from .roles import RoleSpec, RoleView, resolve_names
from .schema import (
    ComponentSchema,
    ParameterContent,
    ParameterDocument,
    ParameterGeneral,
)
from .views import (
    ComponentView,
    EditView,
    GeneralView,
    add_component_to_draft,
    cached_parameter_content,
    document_meta,
    parameter_origin,
    register_view_read,
    stage_component,
    stage_general,
)


class ParameterView:
    """Cached working-unit values bound to one global or point parameter document.

    Obtain a view from ResultEntry.parameters or new_point. Component and general
    reads do no I/O. Complex tags read as native complex scalars; manual
    scalar writes encode through the core codec before schema validation.
    Package snapshot/document reads retain raw YAML tags. Malformed tag reads
    propagate the core codec error. Unknown components or unset fields raise AttributeError.
    Assignments and edit() commit only this bound document. Value writes
    keep opaque metadata; edit().set_meta replaces it explicitly. Call refresh()
    to observe disk edits; another view does not change this view's binding.
    """

    def __init__(
        self,
        store: DocumentStore[ParameterDocument],
        source: Path,
        *,
        result_root: Path,
        database_root: Path,
    ) -> None:
        """Bind one validated working-unit store without I/O.

        source is store's parameters.yaml path at global or point scope.
        The store owns single-file validation, conflict checks and persistence.
        ResultEntry supplies these dependencies; construction does not reload or
        revalidate field values. Binding rejects components shadowing any public
        ParameterView/EditView member with ValueError naming the member.
        result_root and database_root are resolved once.
        Clone identity binds source and result_root,
        including for directly constructed views. database_root only configures
        Save output, not clone identity. Cloning requires a matching Result root
        and reloads the published source, not this cached snapshot. No later
        identity registration is required. There are no multi-file callbacks.
        ResultEntry's store callback rejects shadowing on refresh/mutation before
        publication. With a caller-provided store, the caller supplies validate
        for that subsequent lifecycle. Without it, refresh/mutation can publish
        shadowing names; those components cannot be read as view attributes and
        must be read through snapshot/document_value instead.
        """
        self._store = store
        self._source = source
        origin = _parameter_origin.ParameterOrigin(
            source=source,
            result_root=result_root.resolve(),
            database_root=database_root.resolve(),
        )
        register_view_read(self, store, source, origin=origin)

    @property
    def general(self) -> GeneralView:
        """Return cached general fields; tagged ext leaves read as native complex."""
        return GeneralView(
            lambda: self._snapshot().general,
            self._edit_general,
            content=self._content,
        )

    @contextmanager
    def _edit_general(self, _field: str) -> Generator[ParameterGeneral]:
        with self._edit_document() as draft, stage_general(draft) as candidate:
            yield candidate

    @property
    def description(self) -> str | None:
        """Return the cached description, or None when it is unset."""
        return self.general.description

    @description.setter
    def description(self, value: str | None) -> None:
        self.general.description = value

    def __getattr__(self, name: str) -> ComponentView:
        if name not in self._content().component_names():
            raise AttributeError(f"Unknown component {name!r}")
        return self._component(name)

    def _component(self, name: str) -> ComponentView:
        return ComponentView(
            lambda: self._snapshot().components[name],
            lambda field: self._edit_component(name, field),
            name,
            content=self._content,
        )

    def _snapshot(self) -> ParameterDocument:
        return self._store.snapshot()

    def _content(self) -> ParameterContent:
        return cached_parameter_content(self)

    @contextmanager
    def _edit_document(self) -> Generator[ParameterDocument]:
        with self._store.edit() as draft:
            yield draft

    @contextmanager
    def _edit_component(self, name: str, _field: str) -> Generator[ComponentSchema]:
        with (
            self._edit_document() as draft,
            stage_component(draft, name) as candidate,
        ):
            yield candidate

    @contextmanager
    def edit(self) -> Generator[EditView]:
        """Yield a working-unit draft and commit one document on normal exit.

        Reload only parameters.yaml on entry. Values and opaque metadata in the
        draft commit together. Required fields, original field validators and
        model hooks must validate. Body, schema, metadata representation, custom
        validation, conflict or I/O failures keep the previous file and snapshot.
        Independent handles merge disjoint leaves or reject the entire edit on
        a same-leaf conflict. No other global or point file is read or written.
        """
        with self._store.edit() as draft:
            yield EditView(draft, source=self._source)

    def resolve(
        self,
        roles: Mapping[str, RoleSpec] | Sequence[str] | None = None,
        *,
        focus: str | None = None,
        **explicit: str | None,
    ) -> RoleView:
        """Resolve only declared roles from this document's cached components.

        Explicit choices precede one matching focus, then RoleSpec.via or a
        role-name string field on already resolved components. An explicit None
        means deliberately unbound, not inference; reading that declared role
        raises RoleResolutionError.
        None uses the caller-registered notebook shorthand. Automatic inference
        with zero/multiple choices omits the role; its use then raises
        RoleResolutionError. Explicit invalid choices and dangling/wrong-kind
        targets fail here. Errors identify role, focus, kind and reason. The returned name mapping stays fixed while
        values follow this bound document's working-unit snapshot and edits. Its
        constructor origin binds the returned roles to this global or point source.
        """
        names = resolve_names(self._snapshot().components, roles, focus, explicit)
        return RoleView(
            names,
            self.__getattr__,
            origin=parameter_origin(self),
            roles=roles,
            focus=focus,
        )

    def meta(self, path: str) -> YamlMap | None:
        """Return isolated cached opaque metadata for a dotted path, or None.

        No value lookup, key interpretation or I/O occurs; {} means cleared.
        """
        return document_meta(self._content(), path)

    def refresh(self, *, strict: bool = False) -> bool:
        """Reload parameters.yaml and return whether document content changed.

        strict=True validates the full candidate before installation.

        Ordinary refresh leaves unused fields unvalidated until projected.
        Watcher/reload installation must pass strict=True. Missing files,
        invalid YAML, incompatible headers and validation failures raise before
        publication, preserving the prior content and revision. No files are written.
        """
        return self._store.refresh(strict=strict)

    def add_component(self, name: str, *, kind: str, **fields: YamlValue) -> None:
        """Add a complete registered component to this bound document.

        name is a public identifier, not a keyword or a public member of
        ParameterView or EditView. Shadowing raises ValueError naming the
        member. kind is a registered kind.
        fields are working-unit YAML values, including all required model fields.
        Original field validators and defaults run; references resolve only in
        this document, when resolve is called. Invalid names, schema values or
        duplicate components raise without publishing a value. No metadata is added.
        Failure keeps the file and cached snapshot. ParameterView commits on
        success. A Notebook ParameterFile stages the component until save().
        """
        with self._edit_document() as draft:
            add_component_to_draft(draft, name, kind, fields, self._source)


class ParameterFile(ParameterView):
    """Notebook parameter view with local assignments and an explicit save boundary.

    Reads through the view see its pending changes. Resource snapshots use
    the last committed document. Use file[name] for
    component names that coincide with an editing method, such as "save".
    edit() commits on normal exit and requires no pending manual edit.
    """

    def __init__(self, view: ParameterView) -> None:
        """Bind to the same file, store and roots as the supplied resource view."""
        origin = parameter_origin(view)
        super().__init__(
            view._store,
            origin.source,
            result_root=origin.result_root,
            database_root=origin.database_root,
        )
        self._pending: StagedDocument[ParameterDocument] | None = None
        self._pending_content: ParameterContent | None = None
        self._editing = False

    def __getitem__(self, name: str) -> ComponentView:
        """Return a component by exact name. An unknown name raises KeyError."""
        if name not in self._content().component_names():
            raise KeyError(name)
        return self._component(name)

    def _snapshot(self) -> ParameterDocument:
        if self._pending is not None:
            return self._pending.value
        return super()._snapshot()

    def _content(self) -> ParameterContent:
        if self._pending_content is not None:
            return self._pending_content
        return super()._content()

    @contextmanager
    def _edit_document(self) -> Generator[ParameterDocument]:
        staged = self._pending if self._pending is not None else self._store.stage()
        content = self._content()
        yield staged.value
        # ADR-0063: keep the default cache and preserve unset fields while staging.
        self._pending_content = content.with_draft_values(
            staged.value.model_dump(
                mode="python", serialize_as_any=True, exclude_unset=True
            )
        )
        self._pending = staged

    def save(self) -> None:
        """Commit pending assignments. A failed commit retains the manual draft."""
        if self._editing:
            raise RuntimeError("parameters.edit() commits on successful exit")
        if self._pending is not None:
            self._store.save(self._pending)
            self._pending = None
            self._pending_content = None

    @property
    def has_open_edit(self) -> bool:
        """Return whether a manual draft or an edit() block is open."""
        return self._pending is not None or self._editing

    @contextmanager
    def edit(self) -> Generator[EditView]:
        """Commit on normal exit. Save pending manual assignments first."""
        if self._pending is not None:
            raise RuntimeError("Save pending parameter changes before opening edit()")
        with super().edit() as draft:
            self._editing = True
            try:
                yield draft
            finally:
                self._editing = False

    def refresh(self, *, strict: bool = False) -> bool:
        """Reload committed parameters once no staged or context edit is active."""
        if self.has_open_edit:
            raise RuntimeError("Finish the parameter edit before refresh()")
        return super().refresh(strict=strict)
