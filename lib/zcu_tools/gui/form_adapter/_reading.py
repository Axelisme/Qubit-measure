"""Read a draft: one field through its references, or the whole visible draft."""

from collections.abc import Container, Mapping
from dataclasses import replace

from zcu_tools.gui.form import (
    FormDescription,
    FormEnv,
    FormErrors,
    FormFieldDescription,
    FormInput,
    FormModel,
    FormPath,
    FormPathError,
    FormPreview,
    FormState,
    FormValue,
    FormWritePath,
)
from zcu_tools.gui.form._describe import describe_field
from zcu_tools.gui.form._evaluate import value_at
from zcu_tools.gui.form._selection import Field, Level, root_level, validate_path
from zcu_tools.gui.form._structure import selected

from ._seeds import (
    persistent_input,
    reference_paths,
    spec_model,
    supported_input,
)
from .fixed_elements import FixedElementsForm
from .input_types import LibraryRef, ref_type
from .logical import (
    DraftView,
    LogicalEditError,
    LogicalFieldObservation,
    LogicalSelector,
    LogicalSource,
    LogicalSourceError,
)


def view(input: FormInput[FormModel], preview: FormPreview) -> DraftView:
    """Return a whole draft as a user sees it: input, values and errors by path.

    preview supplies the evaluated values and the errors to show; its errors
    may come from a later step, such as cfg conversion. A library reference
    reads as its key string in input and values. Nothing is evaluated or
    dereferenced.
    """
    refs = set(reference_paths(input.model, input.data))
    return DraftView(
        persistent_input(input.model, input.data),
        {
            _at_reference(path, refs): value
            for path, value in preview.values.items()
            if path[:-1] not in refs or path[-1] == "name"
        },
        shown_errors(input, preview.errors) if preview.errors else None,
    )


def shown_errors(input: FormInput[FormModel], errors: FormErrors) -> FormErrors:
    """Report an error about a reference's key at the field holding the reference.

    Other errors keep their paths. input is the draft that produced them.
    """
    refs = set(reference_paths(input.model, input.data))
    return FormErrors(
        {_at_reference(path, refs): text for path, text in errors.messages.items()}
    )


def _at_reference(path: FormPath, refs: Container[FormPath]) -> FormPath:
    return path[:-1] if path[:-1] in refs and path[-1] == "name" else path


def reference(field: Field) -> tuple[type[LibraryRef], str | None] | None:
    """Return the reference field holds now and its literal key, or None for contents."""
    raw = field.level.value(field.name)
    child = selected(field.info, raw)
    if child is None or not issubclass(child, LibraryRef) or not isinstance(raw, dict):
        return None
    key = raw.get("name")
    return child, key if isinstance(key, str) else None


def _enter(
    field: Field, source: LogicalSource | None, path: FormWritePath, env: FormEnv
) -> tuple[Level | None, LogicalSource | None]:
    """Return the fields below field; below a reference they come from its Spec."""
    held = reference(field)
    if held is None:
        return field.children(env), source
    ref, key = held
    try:
        if key is None:
            raise ValueError("Missing literal library key")
        spec = ref.read(key, env)
        model = spec_model(field.info.annotation, spec)
        if model is None or not isinstance(spec, ref.specs):
            raise ValueError(f"Incompatible captured family for {key!r}")
    except (KeyError, ValueError) as exc:
        raise LogicalSourceError(
            str(exc),
            path=path,
            selector_path=field.path,
            key=key,
            source_kind=ref.source_kind,
        ) from exc
    data = supported_input(model, spec.model_dump(mode="json"))
    level = root_level(model, data, env, prefix=field.path)
    return level, LogicalSource(field.path, key, ref.source_kind, ())


def resolve_field(
    input: FormInput[FormModel],
    path: FormWritePath,
    env: FormEnv,
    *,
    writing: bool = False,
) -> tuple[Field, LogicalSource | None]:
    """Find an active field, and the reference that supplies it if one was crossed.

    List segments are original indexes, not labels. Unknown, inactive and
    out-of-range paths raise FormPathError. An unreadable reference on the way
    raises LogicalSourceError; writing below a reference raises LogicalEditError.
    """
    validate_path(path)
    if not path:
        raise FormPathError(path, "Root is not an editable field")
    level: Level | None = root_level(input.model, input.data, env, input.selections)
    source: LogicalSource | None = None
    for index, name in enumerate(path[:-1]):
        field = _field(level, path, index, name)
        if writing and reference(field) is not None:
            raise LogicalEditError(
                "Convert the referenced ancestor to inline first",
                reason_code="ref_ancestor",
                path=path,
                selector_path=field.path,
            )
        level, source = _enter(field, source, path, env)
    return _field(level, path, len(path) - 1, path[-1]), source


def _field(
    level: Level | None, path: FormWritePath, index: int, name: str | int
) -> Field:
    if level is None:
        raise FormPathError(path, f"Inactive or whole-leaf logical field: {path!r}")
    if not level.has(name):
        raise FormPathError(
            path,
            f"Unknown logical field: {path!r}; available fields at "
            f"{path[:index]!r}: {level.names!r}",
        )
    return level.field(name)


def read_field(
    input: FormInput[FormModel], path: FormWritePath, env: FormEnv
) -> LogicalFieldObservation:
    """Describe and read one active field of any FormInput in its fixed env.

    path is the field's draft path; () reads the root. Below a library
    reference the fields and values come from its captured Spec, read-only and
    without materializing assets, while the authored input stays missing.
    Unknown or inactive paths raise FormPathError; crossing an unreadable
    reference raises LogicalSourceError, but the reference itself stays
    readable with that error. A field inside a named fixed list includes the
    deepest declaring element's identity. Nothing is installed or recaptured.
    """
    validate_path(path)
    root = input.model
    whole = view(input, FormState(input).preview(env))
    if not path:
        level = root_level(root, input.data, env, input.selections)
        value, errors = _values(level, env)
        return LogicalFieldObservation(
            FormDescription((), None, _children(level, root)),
            input_present=True,
            input=whole.input,
            value_status="available",
            value=value,
            selector=None,
            source=None,
            readonly=False,
            errors=_relevant(errors, whole.errors, path),
        )
    field, source = resolve_field(input, path, env)
    target = _describe(field, root)
    authored = source is None
    present, value, errors, level = field.input_present, None, {}, None
    try:
        level, source = _enter(field, source, path, env)
    except LogicalSourceError as exc:
        present, errors, source = False, {path: str(exc)}, None
        target = replace(target, can_expand=False)
    else:
        if level is None:
            present, value, errors = _alone(field, env)
        else:
            value, errors = _values(level, env)
            present = bool(value) or (authored and field.input_present)
            target = replace(
                target, can_expand=target.can_expand or reference(field) is not None
            )
    if source is not None:
        source = replace(source, spec_path=path[len(source.selector_path) :])
    unavailable = errors and field.input_present
    observed = LogicalFieldObservation(
        FormDescription(path, target, _children(level, root)),
        input_present=authored and field.input_present,
        input=whole.input_at(path) if authored else None,
        value_status="available"
        if present
        else "unavailable"
        if unavailable
        else "missing",
        value=value if present else None,
        selector=_selector(field, env),
        source=source,
        readonly=not authored,
        errors=_relevant(errors, whole.errors, path),
    )
    if issubclass(root, FixedElementsForm):
        # The deepest matching declaration owns a nested fixed-list field.
        for item in sorted(root.fixed_elements, key=lambda item: -len(item.list_path)):
            if (element := item.identify(input.data, path)) is not None:
                return replace(observed, element=element)
    return observed


def _relevant(
    errors: Mapping[FormPath, str], whole: FormErrors | None, path: FormWritePath
) -> FormErrors | None:
    """Add the whole draft's errors at path, above it and below it."""
    near = {
        key: message
        for key, message in (whole.messages.items() if whole else ())
        if key[: len(path)] == path or path[: len(key)] == key
    }
    return FormErrors({**errors, **near}) if errors or near else None


def _describe(field: Field, root: type[FormModel]) -> FormFieldDescription:
    """Describe a field under its path name; a list element keeps its index."""
    description = describe_field(field, roots=(root, field.level.model))
    return replace(description, name=str(field.name))


def _children(
    level: Level | None, root: type[FormModel]
) -> tuple[FormFieldDescription, ...]:
    if level is None:
        return ()
    fields = [level.field(name) for name in level.names]
    rows = [_describe(field, root) for field in fields if not field.pinned]
    return tuple(row for row in rows if not row.hidden)


def _selector(field: Field, env: FormEnv) -> LogicalSelector | None:
    ref = ref_type(field.info.annotation)
    if ref is None:
        return None
    keys = ref.keys(env)
    raw, held = field.level.value(field.name), reference(field)
    if not field.input_present:
        return LogicalSelector("missing", None, keys)
    if raw is None:
        return LogicalSelector("disabled", None, keys)
    if held is not None:
        return LogicalSelector("key", held[1], keys)
    inline = selected(field.info, raw) is not None
    return LogicalSelector("inline" if inline else "unresolved", None, keys)


def _alone(field: Field, env: FormEnv) -> tuple[bool, FormValue, dict[FormPath, str]]:
    """Evaluate one field without its siblings: whether it has a value, and errors."""
    model, data = field.alone()
    evaluated = FormState(FormInput(model, data)).result(env)
    if isinstance(evaluated, FormErrors):
        messages = evaluated.messages.items()
        return False, None, {(*field.path, *path[1:]): text for path, text in messages}
    return True, value_at(evaluated, ("value",)), {}


def _values(level: Level, env: FormEnv) -> tuple[FormValue, dict[FormPath, str]]:
    """Evaluate each field below level; child references stay literal keys."""
    result: dict[str | int, FormValue] = {}
    messages: dict[FormPath, str] = {}
    for name in level.names:
        field = level.field(name)
        if (held := reference(field)) is not None:
            result[name] = held[1]
            continue
        child = field.children(env)
        if child is None:
            present, value, errors = _alone(field, env)
        else:
            present, (value, errors) = True, _values(child, env)
        if present:
            result[name] = value
        messages.update(errors)
    if level.items is not None:
        return list(result.values()), messages
    return {str(name): value for name, value in result.items()}, messages
