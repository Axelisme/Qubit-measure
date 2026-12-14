"""Active logical traversal, field-local evaluation and pure candidate preparation."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Annotated, get_args, get_origin

from pydantic import BaseModel, JsonValue, create_model
from pydantic.fields import FieldInfo
from pydantic_core import PydanticCustomError

from zcu_tools.cfg_model import ConfigBase
from zcu_tools.gui.form import (
    FormDescription,
    FormEnv,
    FormErrors,
    FormFieldDescription,
    FormInput,
    FormModel,
    FormPath,
    FormPathError,
    FormState,
    FormValue,
    FormWritePath,
    Option,
)
from zcu_tools.gui.form._describe import describe_field
from zcu_tools.gui.form._selection import (
    Field,
    Level,
    resolve,
    root_level,
    validate_path,
)
from zcu_tools.gui.form._sources import error_path
from zcu_tools.gui.form._structure import StructureError, alternatives, discriminator

from ._seeds import (
    selected_model,
    spec_annotation,
    supported_input,
)
from .fixed_elements import FixedElementsForm
from .logical import (
    LogicalEdit,
    LogicalEditCandidate,
    LogicalEditError,
    LogicalFieldObservation,
    LogicalSelector,
    LogicalSource,
    LogicalSourceError,
    ModuleSelector,
)


def _marker(info: FieldInfo) -> ModuleSelector | None:
    for item in reversed(info.metadata):
        if isinstance(item, ModuleSelector):
            return item
    annotation = info.annotation
    if annotation is not None and get_origin(annotation) is Annotated:
        return _marker(FieldInfo.from_annotation(annotation))
    for member in get_args(annotation):
        if get_origin(member) is Annotated:
            found = _marker(FieldInfo.from_annotation(member))
            if found is not None:
                return found
    return None


def _contains_selector(info: FieldInfo) -> bool:
    """Whether replacing this declaration could replace a generated selector.

    Inspect metadata across all declared branches, including inactive/nullable
    models and container items. Do not parse payloads or select/evaluate branches;
    selector-bearing containers must be edited through their logical children.
    """
    pending = [info]
    seen: set[type[BaseModel]] = set()
    while pending:
        field = pending.pop()
        if _marker(field) is not None:
            return True
        for member in alternatives(field.annotation):
            if isinstance(member, type) and issubclass(member, BaseModel):
                if member not in seen:
                    seen.add(member)
                    pending.extend(member.model_fields.values())
            else:
                pending.extend(
                    FieldInfo.from_annotation(item) for item in get_args(member)
                )
    return False


def _selector(target: Field, marker: ModuleSelector, env: FormEnv) -> LogicalSelector:
    keys: tuple[str, ...] = ()
    if env.library is not None:
        library = env.library
        available = (
            library.waveform_keys()
            if marker.source_kind == "waveform"
            else library.module_keys()
        )
        read = (
            library.waveform_spec
            if marker.source_kind == "waveform"
            else library.module_spec
        )
        keys = tuple(
            key for key in available if isinstance(read(key), marker.ref_specs)
        )
    if target.name not in target.level.data:
        return LogicalSelector("missing", None, keys)
    raw = target.level.value(target.name)
    if raw is None:
        return LogicalSelector("disabled", None, keys)
    if isinstance(raw, dict):
        if raw.get("kind") == "ref":
            key = raw.get("name")
            return LogicalSelector("key", key if isinstance(key, str) else None, keys)
        if raw.get("kind") == "inline":
            return LogicalSelector("inline", None, keys)
    return LogicalSelector("unresolved", None, keys)


def _source(
    marker: ModuleSelector,
    key: str | None,
    path: FormWritePath,
    selector_path: FormWritePath,
    env: FormEnv,
) -> ConfigBase:
    try:
        if env.library is None:
            raise ValueError("Missing captured library")
        if key is None:
            raise ValueError("Missing literal library key")
        spec = (
            env.library.waveform_spec(key)
            if marker.source_kind == "waveform"
            else env.library.module_spec(key)
        )
        if not isinstance(spec, marker.ref_specs):
            raise ValueError(f"Incompatible captured family for {key!r}")
    except (KeyError, ValueError) as exc:
        raise LogicalSourceError(
            str(exc),
            path=path,
            selector_path=selector_path,
            key=key,
            source_kind=marker.source_kind,
        ) from exc
    return spec


def _shallow(
    model: type[BaseModel], data: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Project only direct supported fields, deferring all child content."""
    result: dict[str, JsonValue] = {}
    for name, info in model.model_fields.items():
        if name not in data:
            continue
        value: JsonValue = data[name]
        if _marker(info) is not None:
            if isinstance(value, str):
                value = {"kind": "ref", "name": value}
            elif isinstance(value, dict):
                value = {"kind": "inline", "module": value}
        result[name] = value
    return result


@dataclass(frozen=True)
class _Position:
    target: Field
    path: FormWritePath
    source: LogicalSource | None = None

    @property
    def marker(self) -> ModuleSelector | None:
        return _marker(self.target.info)


def _inline_content(
    target: Field, marker: ModuleSelector, env: FormEnv
) -> Level | None:
    wrapper = target.children(env)
    if wrapper is None or marker.inline_field not in wrapper.model.model_fields:
        return None
    return wrapper.field(marker.inline_field).children(env)


def _content(
    position: _Position, env: FormEnv, request: FormWritePath, *, writing: bool
) -> tuple[Level | None, LogicalSource | None]:
    target, marker, source = position.target, position.marker, position.source
    if marker is None:
        level = target.children(env)
    else:
        selector = _selector(target, marker, env)
        if selector.mode == "key":
            if writing:
                raise LogicalEditError(
                    "Convert the referenced ancestor to inline first",
                    reason_code="ref_ancestor",
                    path=request,
                    selector_path=position.path,
                )
            spec = _source(marker, selector.key, request, position.path, env)
            model = selected_model(
                spec_annotation(target.info.annotation), spec.model_dump(mode="json")
            )
            if not issubclass(model, FormModel):
                raise TypeError("Generated Spec projection requires FormModel")
            level = root_level(
                model, _shallow(model, spec.model_dump(mode="json")), env
            )
            source = LogicalSource(
                position.path, selector.key or "", marker.source_kind, ()
            )
            return level, source
        if selector.mode != "inline":
            return None, source
        level = _inline_content(target, marker, env)
    if level is not None and source is not None:
        level = replace(level, data=_shallow(level.model, level.data))
    return level, source


def _resolve(
    input: FormInput[FormModel],
    path: FormWritePath,
    env: FormEnv,
    *,
    writing: bool = False,
) -> _Position:
    validate_path(path)
    if not path:
        raise FormPathError(path, "Root is not an editable field")
    level = root_level(input.model, input.data, env, input.selections)
    source: LogicalSource | None = None
    for index, name in enumerate(path):
        if not level.has(name):
            raise FormPathError(
                path,
                f"Unknown logical field: {path!r}; available fields at "
                f"{path[:index]!r}: {level.names!r}",
            )
        if source is not None:
            source = replace(source, spec_path=(*source.spec_path, name))
        position = _Position(level.field(name), path[: index + 1], source)
        if index == len(path) - 1:
            return position
        level, source = _content(position, env, path, writing=writing)
        if level is None:
            raise FormPathError(path, f"Inactive or whole-leaf logical field: {path!r}")
    raise FormPathError(path, f"Unknown logical field: {path!r}")


def _shell(target: Field) -> tuple[type[FormModel], dict[str, JsonValue]]:
    """Preserve field metadata and effective declarations for local core evaluation."""
    choices: dict[FormPath, tuple[JsonValue, ...]] = (
        {("value",): target.choices} if target.choices is not None else {}
    )
    options: dict[FormPath, tuple[Option, ...]] = (
        {("value",): target.options} if target.options is not None else {}
    )

    class LocalField(FormModel):
        @classmethod
        def choices(cls, _env: FormEnv, /) -> Mapping[FormPath, tuple[JsonValue, ...]]:
            return choices

        @classmethod
        def options(cls, _env: FormEnv, /) -> Mapping[FormPath, tuple[Option, ...]]:
            return options

    model = create_model(
        "LogicalField",
        __base__=LocalField,
        value=(target.info.annotation, deepcopy(target.info)),
    )
    data = (
        {"value": target.level.value(target.name)}
        if target.name in target.level.data
        else {}
    )
    return model, data


def _metadata(
    position: _Position, root: type[FormModel], env: FormEnv
) -> FormFieldDescription:
    level = position.target.level
    description = describe_field(position.target, roots=(root, level.model))
    path = position.path
    return replace(
        description,
        path=path,
        name=str(path[-1]),
        elements=None
        if description.elements is None
        else tuple(
            replace(item, path=(*path, item.index)) for item in description.elements
        ),
        commands=tuple(
            replace(
                command,
                target=path,
                inputs=tuple(
                    (*path[:-1], *_logical_path(level, entry[len(level.prefix) :], env))
                    for entry in command.inputs
                ),
            )
            for command in description.commands
        ),
    )


def _children(
    level: Level | None, prefix: FormWritePath, root: type[FormModel], env: FormEnv
) -> tuple[FormFieldDescription, ...]:
    if level is None:
        return ()
    result: list[FormFieldDescription] = []
    for name in level.names:
        target = level.field(name)
        if target.pinned:
            continue
        metadata = _metadata(_Position(target, (*prefix, name)), root, env)
        if not metadata.hidden:
            result.append(metadata)
    return tuple(result)


def errors_for_path(
    errors: FormErrors | None, path: FormWritePath
) -> FormErrors | None:
    """Project existing errors onto a full target path in the same coordinates.

    errors is FormErrors with canonical paths, or None. path is the complete
    canonical target path in the same coordinate system as the error keys.
    Keep messages for the target itself, its ancestors and its descendants,
    preserving absolute keys, message text and original order without rebasing.
    Return None for None or no matching messages; the root path () matches all
    paths. Do not mutate inputs, evaluate values or add diagnostics.
    """
    if errors is None:
        return None
    messages = {
        key: value
        for key, value in errors.messages.items()
        if key[: len(path)] == path or path[: len(key)] == key
    }
    return FormErrors(messages) if messages else None


def _local_value(
    position: _Position, env: FormEnv
) -> tuple[bool, FormValue, FormErrors | None]:
    model, data = _shell(position.target)
    preview = FormState(FormInput(model, data)).preview(env)
    values = dict(preview.values)
    errors = (
        FormErrors(
            {
                (*position.path, *key[1:]): text
                for key, text in preview.errors.messages.items()
            }
        )
        if preview.errors
        else None
    )
    if ("value",) in values:
        return errors is None, values[("value",)] if errors is None else None, errors
    subtree: dict[str, FormValue] = {}
    for key, value in values.items():
        current = subtree
        for part in key[1:-1]:
            if not isinstance(part, str):
                raise FormPathError(
                    position.path, "Logical subtree requires model-field names"
                )
            child = current.get(part)
            if not isinstance(child, dict):
                child = {}
                current[part] = child
            current = child
        if len(key) > 1:
            name = key[-1]
            if not isinstance(name, str):
                raise FormPathError(
                    position.path, "Logical subtree requires model-field names"
                )
            current[name] = value
    return bool(subtree), subtree or None, errors


def _ordinary_level(
    level: Level,
    env: FormEnv,
    source: LogicalSource | None = None,
) -> tuple[FormValue, FormErrors | None]:
    """Ordinary supported subtree; child references stay literal keys, not cfgs."""
    if level.items is not None:
        items: list[FormValue] = []
        messages: dict[FormPath, str] = {}
        for index in level.names:
            child = level.field(index).children(env)
            if child is None:
                raise RuntimeError("Model-list element has no model structure")
            value, errors = _ordinary_level(child, env, source)
            items.append(value)
            if errors:
                messages.update(
                    {(index, *key): text for key, text in errors.messages.items()}
                )
        return items, FormErrors(messages) if messages else None
    result: dict[str, FormValue] = {}
    messages: dict[FormPath, str] = {}
    for name in level.model.model_fields:
        target = level.field(name)
        position = _Position(target, (name,), source)
        marker = position.marker
        if marker is not None:
            selector = _selector(target, marker, env)
            if selector.mode == "key":
                result[name] = selector.key
                continue
        nested, nested_source = _content(position, env, (name,), writing=False)
        if nested is not None:
            value, errors = _ordinary_level(nested, env, nested_source)
            result[name] = value
            if errors:
                messages.update(
                    {(name, *key): text for key, text in errors.messages.items()}
                )
            continue
        present, value, errors = _local_value(position, env)
        if present:
            result[name] = value
        if errors:
            messages.update(errors.messages)
    return result, FormErrors(messages) if messages else None


def _read_reference(
    position: _Position,
    selector: LogicalSelector,
    metadata: FormFieldDescription,
    env: FormEnv,
    root: type[FormModel],
) -> LogicalFieldObservation:
    path = position.path
    target = position.target
    readonly = position.source is not None
    input_present = not readonly and target.name in target.level.data
    raw = target.level.value(target.name) if input_present else None
    try:
        level, source = _content(position, env, path, writing=False)
    except LogicalSourceError as exc:
        return LogicalFieldObservation(
            FormDescription(path, replace(metadata, can_expand=False), ()),
            input_present,
            raw,
            "unavailable",
            None,
            selector,
            None,
            readonly,
            FormErrors({path: str(exc)}),
        )
    if level is None:
        raise RuntimeError("Captured Spec has no generated content model")
    value, errors = _ordinary_level(level, env, source)
    errors = (
        FormErrors({(*path, *key): text for key, text in errors.messages.items()})
        if errors
        else None
    )
    return LogicalFieldObservation(
        FormDescription(
            path, replace(metadata, can_expand=True), _children(level, path, root, env)
        ),
        input_present,
        raw,
        "available",
        value,
        selector,
        source,
        readonly,
        errors,
    )


def read_logical_field(
    input: FormInput[FormModel], path: FormWritePath, env: FormEnv
) -> LogicalFieldObservation:
    """Describe and read one active field of any FormInput in its fixed env.

    path omits generated module wrappers; () reads the root. Authored input
    stays canonical and separate from the ordinary value. Named fixed-list
    descendants include the deepest declaring element's identity. Unknown or
    inactive paths raise FormPathError. Ref descendants read captured Specs
    without materializing assets; unresolved traversal raises LogicalSourceError.
    No defaults, recapture, installation or publication occurs.
    """
    observation = _read(input, path, env)
    if issubclass(input.model, FixedElementsForm):
        # The deepest matching declaration owns a nested fixed-list field.
        for declaration in sorted(
            input.model.fixed_elements,
            key=lambda item: len(item.list_path),
            reverse=True,
        ):
            element = declaration.identify(input.data, path)
            if element is not None:
                return replace(observation, element=element)
    return observation


def _read(
    input: FormInput[FormModel], path: FormWritePath, env: FormEnv
) -> LogicalFieldObservation:
    validate_path(path)
    root = input.model
    if not path:
        level = root_level(input.model, input.data, env, input.selections)
        value, errors = _ordinary_level(level, env)
        observed = LogicalFieldObservation(
            FormDescription((), None, _children(level, (), root, env)),
            True,
            input.data,
            "available",
            value,
            None,
            None,
            False,
            errors,
        )
        return _with_input_errors(input, observed, env)
    position = _resolve(input, path, env)
    target, marker = position.target, position.marker
    metadata = _metadata(position, input.model, env)
    selector = _selector(target, marker, env) if marker is not None else None
    authored = position.source is None
    input_present = authored and target.name in target.level.data
    raw = target.level.value(target.name) if input_present else None
    source = position.source
    if selector is not None and selector.mode == "key":
        observed = _read_reference(position, selector, metadata, env, root)
        return _with_input_errors(input, observed, env)
    level, _ = _content(position, env, path, writing=False)
    if level is not None:
        value, errors = _ordinary_level(level, env, source)
        errors = (
            FormErrors({(*path, *key): text for key, text in errors.messages.items()})
            if errors
            else None
        )
        present = bool(value) or input_present
    else:
        present, value, errors = _local_value(position, env)
    status = (
        "missing"
        if not present and target.name not in target.level.data
        else "unavailable"
        if errors and not present
        else "available"
        if present
        else "missing"
    )
    observed = LogicalFieldObservation(
        FormDescription(path, metadata, _children(level, path, root, env)),
        input_present,
        raw,
        status,
        value if present else None,
        selector,
        source,
        not authored,
        errors,
    )

    return _with_input_errors(input, observed, env)


def _with_input_errors(
    input: FormInput[FormModel],
    observed: LogicalFieldObservation,
    env: FormEnv,
) -> LogicalFieldObservation:
    validation = logical_errors(input, FormState(input).preview(env).errors, env)
    relevant = errors_for_path(validation, observed.description.path)
    if relevant is None:
        return observed
    return replace(
        observed,
        errors=FormErrors(
            {
                **(observed.errors.messages if observed.errors else {}),
                **relevant.messages,
            }
        ),
    )


def _candidate[F: FormModel](
    input: FormInput[F],
    batch: Mapping[FormWritePath, JsonValue],
    env: FormEnv,
    path: FormWritePath,
    index: int | None = None,
    origins: Mapping[FormWritePath, tuple[FormWritePath, int]] | None = None,
) -> LogicalEditCandidate[F]:
    try:
        candidate = FormState(input).prepare_write(batch, env)
    except PydanticCustomError as exc:
        consuming = error_path(exc)
        for canonical, origin in (origins or {}).items():
            if consuming[: len(canonical)] == canonical:
                path, index = origin
                break
        raise LogicalEditError(
            str(exc), reason_code="form_source", path=path, edit_index=index
        ) from exc
    return LogicalEditCandidate(candidate, not candidate.same_as(input))


def prepare_logical_edits[F: FormModel](
    input: FormInput[F], changes: Sequence[LogicalEdit], env: FormEnv
) -> LogicalEditCandidate[F]:
    """Prepare simultaneous authored replacements against the initial structure.

    Uses logical paths and the fixed env of any FormInput. Overlap, invalid
    paths, ref ancestors, selector-bearing targets and write admission failures
    raise LogicalEditError with the failing index. Ordinary invalid values
    remain in the detached candidate. No installation or recapture occurs.
    """
    return _prepare_edits(input, changes, env, explicit_selection=False)


def prepare_draft_value[F: FormModel](
    input: FormInput[F], change: LogicalEdit, env: FormEnv
) -> LogicalEditCandidate[F]:
    """Prepare one replacement for draft ops, with branch selection forbidden."""
    return _prepare_edits(input, (change,), env, explicit_selection=True)


def _prepare_edits[F: FormModel](
    input: FormInput[F],
    changes: Sequence[LogicalEdit],
    env: FormEnv,
    *,
    explicit_selection: bool,
) -> LogicalEditCandidate[F]:
    batch: dict[FormWritePath, JsonValue] = {}
    previous: list[FormWritePath] = []
    origins: dict[FormWritePath, tuple[FormWritePath, int]] = {}
    for index, change in enumerate(changes):
        for path in previous:
            if (
                change.path[: len(path)] == path
                or path[: len(change.path)] == change.path
            ):
                raise LogicalEditError(
                    "Overlapping logical edits",
                    reason_code="form_structure",
                    path=change.path,
                    edit_index=index,
                )
        previous.append(change.path)
        try:
            position = _resolve(input, change.path, env, writing=True)
        except FormPathError as exc:
            raise LogicalEditError(
                str(exc), reason_code="form_path", path=change.path, edit_index=index
            ) from exc
        except LogicalEditError as exc:
            exc.edit_index = index
            raise
        if _contains_selector(position.target.info):
            hint = (
                "use select or command for module selection"
                if explicit_selection
                else "use dedicated operations for module selection"
            )
            raise LogicalEditError(
                f"Edit selector-bearing containers through logical children; {hint}",
                reason_code="module_selector",
                path=change.path,
                edit_index=index,
                selector_path=change.path if position.marker is not None else None,
            )
        if explicit_selection and (
            discriminator(position.target.info) is not None or position.target.pinned
        ):
            raise LogicalEditError(
                "Use select or command to change a branch selection",
                reason_code="form_option",
                path=change.path,
                edit_index=index,
            )
        batch[position.target.path] = change.value
        origins[position.target.path] = (change.path, index)
    try:
        return _candidate(
            input,
            batch,
            env,
            changes[-1].path if changes else (),
            len(changes) - 1 if changes else None,
            origins,
        )
    except StructureError as exc:
        path, index = origins[exc.path]
        raise LogicalEditError(
            str(exc),
            reason_code="form_structure",
            path=path,
            edit_index=index,
        ) from exc


def select[F: FormModel](
    input: FormInput[F],
    path: FormWritePath,
    env: FormEnv,
    *,
    action: str,
    key: str | None = None,
) -> LogicalEditCandidate[F]:
    try:
        position = _resolve(input, path, env, writing=True)
    except FormPathError as exc:
        raise LogicalEditError(str(exc), reason_code="form_path", path=path) from exc
    marker = position.marker
    if marker is None:
        raise LogicalEditError(
            "Not a generated module selector", reason_code="module_selector", path=path
        )
    target = position.target
    description = describe_field(target, roots=(input.model, target.level.model))
    selector = _selector(target, marker, env)
    if action == "copy" and selector.mode == "inline":
        return LogicalEditCandidate(
            FormInput(input.model, input.data, selections=input.selections), False
        )
    if description.fixed or (action == "library" and description.selection_fixed):
        raise LogicalEditError(
            "Declaration forbids this selection",
            reason_code="module_selector",
            path=path,
            selector_path=path,
        )
    value: JsonValue
    if action == "library":
        if key not in selector.available_keys:
            raise LogicalEditError(
                "Key is not available for this family",
                reason_code="library_key",
                path=path,
                selector_path=path,
                available_keys=selector.available_keys,
            )
        value = {"kind": "ref", "name": key}
    elif action == "disable":
        if not description.nullable:
            raise LogicalEditError(
                "Selector is not nullable",
                reason_code="module_selector",
                path=path,
                selector_path=path,
            )
        value = None
    else:
        if selector.mode != "key":
            raise LogicalEditError(
                "Copy requires a resolved reference",
                reason_code="module_state",
                path=path,
                selector_path=path,
            )
        spec = _source(marker, selector.key, path, path, env)
        model = selected_model(
            spec_annotation(position.target.info.annotation),
            spec.model_dump(mode="json"),
        )
        value = {
            "kind": "inline",
            marker.inline_field: supported_input(
                model, spec.model_dump(mode="json", exclude_none=True)
            ),
        }
    return _candidate(input, {position.target.path: value}, env, path)


def prepare_logical_selection[F: FormModel](
    input: FormInput[F],
    path: FormWritePath,
    option: str | None,
    env: FormEnv,
) -> LogicalEditCandidate[F]:
    """Prepare one selection at an active logical field, using its fixed env.

    option is an exact GUI label or captured key. None disables a nullable
    module or selects a listed null option. Uses the declared conversion and
    inheritance rules. Path, ancestry, option, guard or source errors raise
    without changing input. Ordinary invalid values remain in the candidate.
    """
    position = _resolve(input, path, env, writing=True)
    target = position.target
    if option is None and position.marker is not None:
        return select(input, path, env, action="disable")
    matches = [
        item
        for item in target.options or ()
        if (item.value is None if option is None else item.label == option)
    ]
    if len(matches) != 1:
        raise LogicalEditError(
            "Unknown or ambiguous Form option",
            reason_code="form_option",
            path=path,
            selector_path=path,
        )
    if position.marker is not None:
        selector = _selector(target, position.marker, env)
        if option in selector.available_keys:
            return select(input, path, env, action="library", key=option)
    candidate = FormState(input).prepare_selection(target.path, matches[0].value, env)
    return LogicalEditCandidate(candidate, not candidate.same_as(input))


def prepare_logical_command[F: FormModel](
    input: FormInput[F], path: FormWritePath, name: str, env: FormEnv
) -> LogicalEditCandidate[F]:
    """Prepare one active command by name at a logical path in the fixed env.

    For example, to_inline copies a captured Spec without materializing it and
    is a no-op on an already-inline selector. Path, ancestry, command, guard
    or source errors raise without changing input. Nothing is installed.
    """
    return command(input, path, name, env)


def command[F: FormModel](
    input: FormInput[F],
    path: FormWritePath,
    name: str,
    env: FormEnv,
    *,
    canonical: bool = False,
) -> LogicalEditCandidate[F]:
    """Run an owner command; inline selectors accept to_inline without a menu action."""
    position = (
        _Position(resolve(input.model, input.data, path, env, input.selections), path)
        if canonical
        else _resolve(input, path, env, writing=True)
    )
    raw = position.target.level.value(position.target.name)
    if (
        name == "to_inline"
        and position.marker is not None
        and isinstance(raw, dict)
        and raw.get("kind") == "inline"
    ):
        return LogicalEditCandidate(input, False)
    state = FormState(input)
    state.run_command(position.target.path, name, env)
    return LogicalEditCandidate(state.input, not state.input.same_as(input))


def authored_element_path(
    input: FormInput[FormModel], path: FormWritePath, env: FormEnv
) -> FormWritePath:
    position = _resolve(input, path, env)
    if position.source is not None:
        raise FormPathError(path, "Aggregate requires an authored model-list field")
    return position.target.path


def authored_view(input: FormInput[FormModel], env: FormEnv) -> JsonValue:
    """Project a detached FormInput using logical paths in its fixed env.

    A generated ref becomes its literal library key; inline becomes the authored
    Spec content, including any authored type/style tag. Preserve other data,
    including expressions, complex literals, nulls and missing keys. Do not
    evaluate, fill defaults, dereference, or install input.

    Logical values and errors do not traverse generated wrappers. A path with
    authored input reaches that value in this view. At a missing key/index or
    an untraversable container the authored path stops. Ref descendants stop
    at the library key, not at captured values. Errors keep their original
    logical paths even when there is no authored value there.
    """
    raw = input.data
    return _project_authored(
        raw, root_level(input.model, raw, env, input.selections), env
    )


def _project_authored(raw: JsonValue, level: Level | None, env: FormEnv) -> JsonValue:
    if level is None:
        return raw
    if isinstance(raw, list) and level.items is not None:
        return [
            _project_authored(item, level.field(index).children(env), env)
            for index, item in enumerate(raw)
        ]
    if not isinstance(raw, dict) or level.items is not None:
        return raw
    result: dict[str, JsonValue] = {}
    for name, value in raw.items():
        if not level.has(name):
            result[name] = value
            continue
        content, child = _projected_field(level.field(name), value, env)
        result[name] = _project_authored(content, child, env)
    return result


def _projected_field(
    field: Field, raw: JsonValue, env: FormEnv
) -> tuple[JsonValue, Level | None]:
    marker = _marker(field.info)
    if marker is None:
        return raw, field.children(env) if isinstance(raw, (dict, list)) else None
    if isinstance(raw, dict):
        key = raw.get("name")
        if raw.get("kind") == "ref" and isinstance(key, str):
            return key, None
        if raw.get("kind") == "inline" and marker.inline_field in raw:
            return raw[marker.inline_field], _inline_content(field, marker, env)
    return raw, None


def _logical_path(root: Level, canonical: FormPath, env: FormEnv) -> FormPath:
    level = root
    logical: list[str | int] = []
    index = 0
    while index < len(canonical):
        name = canonical[index]
        if not level.has(name):
            break
        logical.append(name)
        target = level.field(name)
        marker = _marker(target.info)
        index += 1
        if marker is not None:
            if index < len(canonical) and canonical[index] in ("kind", "name"):
                return tuple(logical)
            if index < len(canonical) and canonical[index] == marker.inline_field:
                index += 1
            position = _Position(target, tuple(logical))
            raw = level.value(name)
            child, _ = (
                _content(position, env, position.path, writing=False)
                if isinstance(raw, dict) and raw.get("kind") == "inline"
                else (None, None)
            )
        else:
            child = target.children(env)
        if child is None:
            break
        level = child
    return (*logical, *canonical[index:])


def logical_paths[V](
    input: FormInput[FormModel], entries: Mapping[FormPath, V], env: FormEnv
) -> dict[FormPath, V]:
    """Rekey canonical entries for the active input structure in its fixed env.

    Remove generated module wrappers and ref internals. Keep real field names,
    original indexes and unknown suffixes; values are not changed or evaluated.
    """
    if not entries:
        return {}
    root = root_level(input.model, input.data, env, input.selections)
    return {_logical_path(root, path, env): value for path, value in entries.items()}


def logical_errors(
    input: FormInput[FormModel], errors: FormErrors | None, env: FormEnv
) -> FormErrors | None:
    """Translate supplied canonical errors with logical_paths in the fixed env.

    Preserve missing-field paths and unknown suffixes. None stays None. No
    errors are added, and neither input nor supplied errors are changed.
    """
    messages = logical_paths(input, errors.messages, env) if errors else {}
    return FormErrors(messages) if messages else None
