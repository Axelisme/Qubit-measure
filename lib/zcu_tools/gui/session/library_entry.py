"""Headless editing of one persistent library entry through the shared Form.

The shared Form generator builds the form from the entry's concrete Spec
class, so the family tag is fixed and child library keys stay keys. A form
captures its FormEnv once; text expressions evaluate against that capture
when the Spec is produced, so the library stores numbers. Submission yields a
LibraryChange for the session library write contract; this module writes
nothing itself and does not depend on any app.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass
from types import UnionType, new_class
from typing import (
    Annotated,
    ClassVar,
    Literal,
    Self,
    TypeAliasType,
    TypeIs,
    Union,
    get_args,
    get_origin,
)

from pydantic import BaseModel, JsonValue, TypeAdapter

from zcu_tools.cfg_model import (
    ArbWaveformCfg,
    ConfigBase,
    ModuleMetadata,
    ModuleSpec,
    Template,
    TemplateDef,
    WaveformSpec,
    is_module_spec_type,
    is_waveform_spec_type,
)
from zcu_tools.format_version import YamlMap
from zcu_tools.gui.expected_error import ExpectedError, InvalidInputError
from zcu_tools.gui.form import (
    FormEnv,
    FormErrors,
    FormInput,
    FormModel,
    FormPath,
    FormState,
)
from zcu_tools.gui.form_adapter import module_form
from zcu_tools.gui.session.context_types import LibraryChange
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.resources.context.library import LibraryKind, library_spec_content

_MODULE_METADATA = TypeAdapter(ModuleMetadata)


@dataclass(frozen=True)
class LibraryRoleRender:
    """YAML-shaped template output; this is not an installed library entry.

    kind is module or waveform.
    default_name is the suggested key, or empty for no suggestion.
    content is the detached entry mapping to insert at that key.
    errors maps entry-relative field paths to messages; an empty mapping means
    that content is a valid Spec.
    """

    kind: LibraryKind
    default_name: str
    content: YamlMap
    errors: Mapping[FormPath, str]


# What a rejected create/replace/delete raises through apply_library_change and
# create/replace: ExpectedError for the target, selection or invalid form input,
# KeyError/ValueError for a missing, taken or malformed root, OSError for
# storage. A dialog that reports a rejected write catches exactly these.
LIBRARY_WRITE_ERRORS = (ExpectedError, KeyError, ValueError, OSError)


class LibraryEntryInvalid(InvalidInputError):
    """A library entry form was submitted while its input is invalid.

    errors holds every message by form field path, as FormState.result reports
    them; an empty path is a model-wide error. spec_errors holds the same
    failures addressed by saved Spec paths. The exception text lists the Form
    errors as "dotted.path: message". Nothing was written.
    """

    def __init__(
        self,
        kind: LibraryKind,
        errors: FormErrors,
        *,
        spec_errors: FormErrors | None = None,
    ) -> None:
        self.errors = errors
        self.spec_errors = errors if spec_errors is None else spec_errors
        details = "; ".join(
            f"{'.'.join(str(part) for part in path) or kind}: {message}"
            for path, message in errors.messages.items()
        )
        super().__init__(f"Invalid {kind} entry: {details}")


@dataclass(frozen=True)
class _EntryTemplate[S: ConfigBase]:
    spec_type: type[S]
    template: Template
    catalog: Mapping[str, TemplateDef]


class LibraryEntryForm[S: ModuleSpec | WaveformSpec](ABC):
    """Form editing state for one persistent module or waveform Spec.

    Use ModuleEntryForm or WaveformEntryForm for a Spec in hand, such as a
    writeback proposal, or open_library_entry for a library key. kind is
    "module" or "waveform", the library family that create/replace write.
    parameters is the fixed capture given at construction; env is the FormEnv
    built from it once (its parameters and library). state is the FormState
    whose base and input start as the Spec's projection or template input. Callers write
    state with env, for example state.write(batch, env) or a FormEditor
    built on (state, env); Revert is state.reset(state.base). Discarding the
    form is dropping it: it holds no session or resource. Single-threaded.
    """

    kind: ClassVar[LibraryKind]

    def __init__(
        self,
        spec: S | _EntryTemplate[S],
        parameters: DocumentSetCapture,
        *,
        arb_names: Sequence[str],
    ) -> None:
        """Build a form that evaluates against parameters.

        An existing Spec must belong to this form's family. It is not modified,
        and child library keys stay keys. from_template supplies template input
        instead when no Spec exists yet. Arb waveform data fields, at the root
        or inline, share a fixed choice list: arb_names plus the string keys
        already in the projected input's arb data fields. A new form takes a new
        snapshot. Submission writes the chosen key without looking up the asset.
        """
        spec_type = spec.spec_type if isinstance(spec, _EntryTemplate) else type(spec)
        self._form = module_form(spec_type)
        self._parameters = parameters
        self._env = FormEnv(parameters=parameters, library=parameters.library)
        # None marks a form opened from an existing Spec.
        self._default_name: str | None = None
        if isinstance(spec, _EntryTemplate):
            projected = self._form.template_input(
                spec.template, spec.catalog, self._env
            )
            self._default_name = spec.catalog[spec.template.id].suggested_key(
                bindings=spec.template.bindings
            )
        else:
            projected = self._form.input_from_spec(spec, self._env)
        data = projected.data
        model = _with_arb_choices(projected.model, data, arb_names)
        self._state: FormState[FormModel] = FormState(FormInput(model, data))

    @classmethod
    def from_template(
        cls,
        spec_type: type[S],
        template: Template,
        catalog: Mapping[str, TemplateDef],
        parameters: DocumentSetCapture,
        *,
        arb_names: Sequence[str],
    ) -> Self:
        """Build a fresh entry state from a template for this family's spec_type.

        template names a catalog definition matching spec_type. The public
        generator resolves Expr and Slot seeds against parameters. Its returned
        specialized input model owns the new state; no existing state is reset.
        arb_names supplies the captured keys to combine with the template input's
        arb data keys, as in the Spec constructor.
        Only Template.bindings supplies placeholder replacements.
        Missing bindings raise ValueError.
        Bad templates raise the generator's errors; incomplete inputs remain
        editable and spec()/create() reject them with LibraryEntryInvalid.
        """
        return cls(
            _EntryTemplate(spec_type, template, catalog),
            parameters,
            arb_names=arb_names,
        )

    @property
    def parameters(self) -> DocumentSetCapture:
        """Return the capture that fixes expression values and the write target."""
        return self._parameters

    @property
    def default_name(self) -> str:
        """Return the library key the template suggests, or empty for none.

        It is also empty when the Template has no binding for a placeholder in
        the name, and for a form opened from an existing Spec.
        """
        return self._default_name or ""

    @property
    def env(self) -> FormEnv:
        """Return the FormEnv captured at construction; use it for every state call."""
        return self._env

    @property
    def state(self) -> FormState[FormModel]:
        """Return the editing state; its base is the projection of the opened Spec."""
        return self._state

    def detached_copy(self) -> Self:
        """Return an independent draft with the same declaration and capture.

        The copy starts at this form's current input and module metadata. It
        subscribes to nothing and writes nothing.
        """
        entry = copy(self)
        entry._state = FormState(self.state.input)
        return entry

    def result(self) -> S | FormErrors:
        """Evaluate the current input with env into the Spec, or field errors.

        Text expressions become numbers from the captured parameters. Nothing
        is written and input is unchanged.
        """
        value = self._state.result(self._env)
        if isinstance(value, FormErrors):
            return value
        return self._lower_value(value)

    def _lower_value(self, value: FormModel) -> S | FormErrors:
        return self._form.to_cfg(value, self._env)

    def render(self) -> LibraryRoleRender:
        """Project this draft using the name and family of its own template.

        Evaluate current input against the fixed capture without writing.
        Return saved Spec content or partial content with saved-path errors.
        Drafts opened from existing Specs raise ValueError.
        """
        if self._default_name is None:
            raise ValueError("Only drafts created from a library template can render")
        value = self.result()
        if isinstance(value, FormErrors):
            input = self._state.input
            preview = self._state.preview(self._env)
            content = self._form.spec_preview_content(input, preview)
            # Failures from lowering an otherwise valid preview are already in Spec paths.
            errors = (
                self._form.logical_errors(input, preview.errors, self._env)
                if preview.errors is not None
                else value
            )
        else:
            content = library_spec_content(value)
            errors = None
        return LibraryRoleRender(
            kind=self.kind,
            default_name=self._default_name,
            content=content,
            errors=errors.messages if errors else {},
        )

    def spec(self) -> S:
        """Return the valid Spec; invalid input raises LibraryEntryInvalid."""
        input = self._state.input
        value = self._state.result(self._env)
        if isinstance(value, FormErrors):
            spec_errors = self._form.logical_errors(input, value, self._env)
            raise LibraryEntryInvalid(self.kind, value, spec_errors=spec_errors)
        spec = self._lower_value(value)
        if isinstance(spec, FormErrors):
            raise LibraryEntryInvalid(self.kind, spec)
        return spec

    def create(self, name: str) -> LibraryChange:
        """Return a create change that adds the current Spec at library key name.

        Apply it with parameters through the session library write contract
        (apply_library_change), which rejects a name that already exists by
        then. Invalid input raises LibraryEntryInvalid; nothing is written here.
        """
        return self._change("create", name, None)

    def replace(self, source: str, new_name: str) -> LibraryChange:
        """Return a replace change that moves root source to new_name with this Spec.

        source must exist; new_name may equal source. The library owner
        rejects a missing source or an occupied different destination when the
        change is applied, in one transaction. Invalid input raises
        LibraryEntryInvalid; nothing is written here.
        """
        return self._change("replace", source, new_name)

    @abstractmethod
    def _change(
        self, action: Literal["create", "replace"], path: str, new_path: str | None
    ) -> LibraryChange:
        """Build the family's create/replace change from spec()."""


class ModuleEntryForm(LibraryEntryForm[ModuleSpec]):
    """Edit a pulse, readout, reset or gate Spec and its separate metadata draft."""

    kind = "module"

    def __init__(
        self,
        spec: ModuleSpec | _EntryTemplate[ModuleSpec],
        parameters: DocumentSetCapture,
        *,
        arb_names: Sequence[str],
    ) -> None:
        """Build the form, retaining metadata only when opening an existing Spec."""
        super().__init__(spec, parameters, arb_names=arb_names)
        self._opened_spec = (
            None if isinstance(spec, _EntryTemplate) else spec.model_copy(deep=True)
        )
        self._metadata: ModuleMetadata | None = None
        self._metadata_callbacks: list[Callable[[], None]] = []

    def detached_copy(self) -> Self:
        """Copy current fields and metadata without carrying any subscribers."""
        entry = super().detached_copy()
        entry._metadata_callbacks = []
        return entry

    def subscribe_metadata(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Call callback after a metadata change; return its unsubscribe operation.

        Callbacks run synchronously on this draft's owner thread. Validation
        failures and unchanged replacements do not notify.
        """
        self._metadata_callbacks.append(callback)

        def unsubscribe() -> None:
            self._metadata_callbacks.remove(callback)

        return unsubscribe

    def metadata(self) -> ModuleMetadata:
        """Return a detached copy of the root metadata draft, empty when absent."""
        if self._metadata is not None:
            return deepcopy(self._metadata)
        if self._opened_spec is not None:
            return deepcopy(self._opened_spec.metadata)
        return {}

    def replace_metadata(self, metadata: ModuleMetadata) -> None:
        """Replace root metadata in the draft; an empty mapping clears it.

        Invalid keys or non-JSON values raise ValueError without changing the
        draft. A changed mapping notifies metadata subscribers. Use replace()
        to include the validated draft in a library write.
        """
        candidate = _MODULE_METADATA.validate_python(metadata)
        # Python equality conflates bools with numbers and ignores mapping order.
        if _MODULE_METADATA.dump_json(candidate) == _MODULE_METADATA.dump_json(
            self.metadata()
        ):
            return
        self._metadata = candidate
        for callback in tuple(self._metadata_callbacks):
            callback()

    def set_metadata_key(self, key: str, value: JsonValue) -> None:
        """Set one literal root metadata key, keeping other keys in the draft.

        Invalid keys or values raise ValueError without changing the draft.
        Use replace() to include the change in a library write.
        """
        self.replace_metadata(self.metadata() | {key: value})

    def _lower_value(self, value: FormModel) -> ModuleSpec | FormErrors:
        spec = super()._lower_value(value)
        if isinstance(spec, FormErrors):
            return spec
        spec.metadata = self.metadata()
        if self._opened_spec is not None:
            _retain_inline_metadata(spec, self._opened_spec)
        return spec

    def _change(
        self, action: Literal["create", "replace"], path: str, new_path: str | None
    ) -> LibraryChange:
        return LibraryChange("module", action, path, new_path, module=self.spec())


def _is_module_spec(value: object) -> TypeIs[ModuleSpec]:
    return isinstance(value, ConfigBase) and is_module_spec_type(type(value))


def _retain_inline_metadata(edited: ModuleSpec, opened: ModuleSpec) -> None:
    """Keep metadata on existing inline module children, not refs or new families."""
    for name, child in edited:
        if not _is_module_spec(child):
            continue
        previous: object = getattr(opened, name, None)
        if _is_module_spec(previous) and type(child) is type(previous):
            child.metadata = deepcopy(previous.metadata)
            _retain_inline_metadata(child, previous)


class WaveformEntryForm(LibraryEntryForm[WaveformSpec]):
    """Library entry form for a waveform Spec."""

    kind = "waveform"

    def _change(
        self, action: Literal["create", "replace"], path: str, new_path: str | None
    ) -> LibraryChange:
        return LibraryChange("waveform", action, path, new_path, waveform=self.spec())


def library_entry_kind(spec_type: type[ConfigBase]) -> LibraryKind:
    """Return the library family that stores entries of spec_type.

    spec_type is a concrete persistent module Spec (pulse, readout, reset or gate)
    or waveform Spec, such as a TemplateDef's module. Any other class raises
    TypeError.
    """
    if is_module_spec_type(spec_type):
        return "module"
    if is_waveform_spec_type(spec_type):
        return "waveform"
    raise TypeError(
        "Template must define a concrete persistent module or waveform Spec"
    )


def new_library_entry(
    parameters: DocumentSetCapture,
    template: Template,
    catalog: Mapping[str, TemplateDef],
    *,
    arb_names: Sequence[str],
) -> ModuleEntryForm | WaveformEntryForm:
    """Build an editable library entry from the injected persistent template.

    Capture, input lifecycle and arb choices follow from_template.
    Only Template.bindings supplies replacements. Missing bindings raise
    ValueError. Unknown IDs raise KeyError; a definition outside both families
    raises TypeError (see
    library_entry_kind); invalid definitions propagate without writing any
    library. The returned entry produces the same Spec create/replace contract
    as an opened entry. The caller owns its state and commits explicitly.
    """
    spec_type = catalog[template.id].module
    if is_module_spec_type(spec_type):
        return ModuleEntryForm.from_template(
            spec_type,
            template,
            catalog,
            parameters,
            arb_names=arb_names,
        )
    if is_waveform_spec_type(spec_type):
        return WaveformEntryForm.from_template(
            spec_type,
            template,
            catalog,
            parameters,
            arb_names=arb_names,
        )
    raise TypeError(
        "Template must define a concrete persistent module or waveform Spec"
    )


def open_library_entry(
    parameters: DocumentSetCapture,
    kind: LibraryKind,
    name: str,
    *,
    arb_names: Sequence[str],
) -> ModuleEntryForm | WaveformEntryForm:
    """Open library entry name of kind from the captured library as a form.

    parameters is the fixed capture whose library supplies the stored Spec;
    the form keeps it for evaluation and as the write target. arb_names
    follows LibraryEntryForm. An unknown kind, or a name that is missing or
    not a root of that kind, raises InvalidInputError. No I/O occurs.
    """
    library = parameters.library
    if kind == "module":
        spec = _read_entry(library.module_spec, kind, name)
        return ModuleEntryForm(spec, parameters, arb_names=arb_names)
    if kind == "waveform":
        spec = _read_entry(library.waveform_spec, kind, name)
        return WaveformEntryForm(spec, parameters, arb_names=arb_names)
    raise InvalidInputError(f"Unknown library kind: {kind!r}")


def _read_entry[T](read: Callable[[str], T], kind: LibraryKind, name: str) -> T:
    # The library raises KeyError for a missing root, ValueError for a bad path.
    try:
        return read(name)
    except (KeyError, ValueError) as exc:
        raise InvalidInputError(f"Unknown {kind} entry {name!r}: {exc}") from exc


def _with_arb_choices(
    model: type[FormModel],
    data: dict[str, JsonValue],
    arb_names: Sequence[str],
) -> type[FormModel]:
    """Snapshot the choices for arb data fields without changing other options."""
    paths = _arb_data_paths(model, ())
    names = dict.fromkeys(arb_names)
    # ADR-0008: Keep loaded references selectable even if they cannot resolve yet.
    for path in paths:
        value: JsonValue = data
        for part in path:
            value = value.get(part) if isinstance(value, dict) else None
        if isinstance(value, str):
            names[value] = None
    arb_choices = dict.fromkeys(paths, tuple(names))

    def choices(
        cls: type[FormModel], env: FormEnv
    ) -> Mapping[FormPath, tuple[JsonValue, ...]]:
        del cls
        return {**model.choices(env), **arb_choices}

    derived = new_class(
        f"{model.__name__}WithArbData",
        (model,),
        exec_body=lambda ns: ns.update(
            {"__module__": __name__, "choices": classmethod(choices)}
        ),
    )
    if not issubclass(derived, FormModel):
        raise TypeError("Derived library entry model must implement FormModel")
    return derived


def _arb_data_paths(
    model: type[BaseModel], prefix: tuple[str, ...]
) -> list[tuple[str, ...]]:
    """Find arb data leaves in the generated Form, including any actual wrappers."""
    if issubclass(model, ArbWaveformCfg):
        return [(*prefix, "data")]
    paths: list[tuple[str, ...]] = []
    for name, info in model.model_fields.items():
        for child in _model_members(info.annotation):
            paths.extend(_arb_data_paths(child, (*prefix, name)))
    return paths


def _model_members(annotation: object) -> tuple[type[BaseModel], ...]:
    """Return the Pydantic models an annotation can hold, through aliases and unions."""
    if isinstance(annotation, TypeAliasType):
        return _model_members(annotation.__value__)
    origin = get_origin(annotation)
    if origin is Annotated:
        return _model_members(get_args(annotation)[0])
    if origin in (Union, UnionType):
        return tuple(
            model for member in get_args(annotation) for model in _model_members(member)
        )
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return (annotation,)
    return ()
