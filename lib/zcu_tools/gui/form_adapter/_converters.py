"""Shared name-and-editable-type raw inheritance for generated selectors."""

from collections.abc import Mapping
from functools import partial
from typing import get_args, get_origin

from pydantic import BaseModel, JsonValue

from zcu_tools.gui.form import (
    FormCommandContext,
    FormCommandSnapshot,
    FormConversionError,
    FormConversionResult,
    FormEnv,
    FormModel,
    FormPath,
    InputConverter,
    static_defaults,
)
from zcu_tools.gui.form.commands import ReadonlyFormInput

from ._seeds import selected_model, spec_input, spec_model
from ._types import branch_metadata, branch_tag, members, model_members
from .input_types import LibraryRef


def _captured_source(
    ref: type[LibraryRef],
    annotation: object,
    raw: Mapping[str, JsonValue],
    env: FormEnv,
) -> tuple[type[BaseModel], dict[str, JsonValue]]:
    """Read the contents a reference names, so that a switch can inherit them."""
    key = raw.get("name")
    if env.library is None or not isinstance(key, str):
        raise FormConversionError("Missing captured library/key for inline conversion")
    try:
        spec = ref.read(key, env)
    except KeyError as exc:
        raise FormConversionError(f"Missing captured source {key!r}") from exc
    model = spec_model(annotation, spec)
    if model is None:
        # A ref family can be narrower than inline families, but never outside them.
        raise FormConversionError(f"Incompatible library family for {key!r}")
    return model, spec_input(model, spec)


def _editable_type(annotation: object) -> object:
    """Compare generated declarations without their per-occurrence class identity."""
    alternatives = members(annotation)
    if alternatives != (annotation,):
        if len(alternatives) == 1:
            return _editable_type(alternatives[0])
        return frozenset(_editable_type(item) for item in alternatives)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        # Generated Spec subclasses share a nominal persistent base. References
        # have no such base, so their declared fields define their type.
        persistent = next(
            (
                base
                for base in annotation.__mro__
                if issubclass(base, BaseModel) and not issubclass(base, FormModel)
            ),
            BaseModel,
        )
        if persistent is not BaseModel:
            return persistent
        return tuple(
            (name, _editable_type(info.annotation))
            for name, info in annotation.model_fields.items()
        )
    origin = get_origin(annotation)
    if origin is not None:
        return origin, tuple(_editable_type(arg) for arg in get_args(annotation))
    return annotation


def _initial(model: type[BaseModel], env: FormEnv) -> dict[str, JsonValue]:
    return (
        model.defaults(env) if issubclass(model, FormModel) else static_defaults(model)
    )


# Traverse the input tree through annotations so nested defaults never fill
# authored missing leaves, while newly declared fields still get initial input.
def _inherit_value(
    source: object, target: object, raw: JsonValue, env: FormEnv
) -> JsonValue:
    if isinstance(raw, list) and get_origin(target) is list:
        return [
            _inherit_value(get_args(source)[0], get_args(target)[0], item, env)
            for item in raw
        ]
    if not isinstance(raw, dict) or "expr" in raw:
        return raw
    if not model_members(target, BaseModel):
        return raw
    try:
        old_model = selected_model(source, raw)
        new_model = selected_model(target, raw)
    except ValueError:
        # Invalid discriminators are authored input, not permission to repair it.
        return raw
    return _inherit(old_model, new_model, raw, env)


def _inherit(
    source: type[BaseModel],
    target: type[BaseModel],
    raw: Mapping[str, JsonValue],
    env: FormEnv,
) -> dict[str, JsonValue]:
    """Overlay same-name, same-editable-type raw fields on target initial input.

    Missing matching fields remain missing, including when target has an initial
    value. Expressions and invalid values survive without evaluation.
    """
    result = _initial(target, env)
    for name, info in target.model_fields.items():
        old_info = source.model_fields.get(name)
        if old_info is None or _editable_type(old_info.annotation) != _editable_type(
            info.annotation
        ):
            continue
        if name not in raw:
            result.pop(name, None)
        else:
            result[name] = _inherit_value(
                old_info.annotation, info.annotation, raw[name], env
            )
    return result


def _switch(
    old: FormCommandSnapshot,
    selection: ReadonlyFormInput,
    _context: FormCommandContext,
    *,
    annotation: object,
    env: FormEnv,
) -> FormConversionResult:
    if selection is None:
        return FormConversionResult(None, None)
    models = model_members(annotation, BaseModel)
    tag = branch_tag(models)
    if tag is None or not isinstance(selection, Mapping):
        raise FormConversionError("Model selection needs a declared literal tag")
    target = next(
        (
            model
            for model in models
            if selection.get(tag) in get_args(model.model_fields[tag].annotation)
        ),
        None,
    )
    if target is None:
        raise FormConversionError("Model selection must identify one declared branch")
    source, raw = old.structure, old.copy_input()
    if (
        source is not None
        and issubclass(source, LibraryRef)
        and not issubclass(target, LibraryRef)
        and isinstance(raw, dict)
    ):
        source, raw = _captured_source(source, annotation, raw, env)
    if source is None or not isinstance(raw, dict):
        data = _initial(target, env)
    elif source is target:
        data = raw
    else:
        data = _inherit(source, target, raw, env)
    # The selected values identify the target; the rest follows raw inheritance.
    for key, value in selection.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            data[key] = value
    return FormConversionResult(target, data)


def model_converters(
    model: type[BaseModel], env: FormEnv
) -> dict[FormPath, InputConverter]:
    """Declare raw-inheriting switching for generated unions of tagged models.

    Only fields with two or more model alternatives sharing a Literal tag are
    selected, including a library reference beside its contents. Scalar unions
    are excluded. None disables the field. Branches inherit identically named, same-editable-
    type raw fields; other fields use target defaults. Target validation reports
    inherited values outside its constraints. Selecting the active branch keeps
    its raw draft. Required values are not invented. Leaving a reference inherits
    from its captured Spec instead. Construction reads no source; execution uses
    target defaults in the same fixed env.
    """
    result: dict[FormPath, InputConverter] = {}
    for name, info in model.model_fields.items():
        alternatives = [m for m in members(info.annotation) if m is not type(None)]
        models = model_members(info.annotation, BaseModel)
        if (
            len(models) < 2
            or len(models) != len(alternatives)
            or any(isinstance(item, InputConverter) for item in info.metadata)
            or any(
                isinstance(item, InputConverter)
                for branch in models
                for item in branch_metadata(info.annotation, branch)
            )
        ):
            continue
        if branch_tag(models) is not None:
            result[(name,)] = branch_converter(info.annotation, env)
    return result


def branch_converter(annotation: object, env: FormEnv) -> InputConverter:
    """Bind one tagged-union field's switching to the caller's fixed capture.

    annotation is the field type. No library is read here; the returned
    converter reads it only during a guarded selection write.
    Each target field inherits raw input (including missing or invalid drafts)
    only from an identically named field with the same editable Form type.
    Generated Spec classes compare by their persistent base, not per-occurrence
    identity; nested content follows the same rule at each level. Other fields
    use target initial input. No expression is evaluated or asset read.
    """
    return InputConverter(partial(_switch, annotation=annotation, env=env))
